use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

use pallavi_domain::{
    DomainError, SUPPORTED_PERSONALITY_SCHEMA_VERSION, ValidatedCharacterProfile, sha256_hex,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::PersonalityConfig;

/// Machine-readable personality manifest stored alongside versioned character profiles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersonalityManifest {
    pub schema_version: u32,
    pub active_profile_id: String,
    pub active_version: String,
    pub profiles: HashMap<String, ManifestProfileEntry>,
}

/// Individual version entry inside [`PersonalityManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestProfileEntry {
    pub profile_id: String,
    pub profile_version: String,
    pub schema_version: u32,
    pub file: String,
    pub sha256: String,
    pub description: String,
}

/// Strict startup loading failures for PALLAVI's character profile.
#[derive(Debug, Error)]
pub enum PersonalityLoadError {
    #[error("failed reading personality manifest '{path}': {source}")]
    ManifestRead {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid personality manifest json: {0}")]
    ManifestParse(String),

    #[error("personality manifest validation failed: {0}")]
    ManifestValidation(String),

    #[error(
        "requested personality profile version '{requested_version}' not found in manifest (available: {available})"
    )]
    VersionNotFound {
        requested_version: String,
        available: String,
    },

    #[error("unsafe personality profile file path '{file}' in manifest")]
    UnsafeProfilePath { file: String },

    #[error("failed reading personality profile '{path}': {source}")]
    ProfileRead {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error(
        "personality profile sha256 mismatch for '{file}': expected {expected}, actual {actual}"
    )]
    HashMismatch {
        file: String,
        expected: String,
        actual: String,
    },

    #[error(transparent)]
    ProfileDomain(#[from] DomainError),

    #[error(
        "personality profile metadata mismatch for '{field}': manifest expects '{manifest_value}', profile has '{profile_value}'"
    )]
    MetadataMismatch {
        field: &'static str,
        manifest_value: String,
        profile_value: String,
    },
}

/// Loads and validates a character profile if `config.enabled` is true.
///
/// Returns `Ok(None)` when `PALLAVI_PERSONALITY_ENABLED=false` so M07.1 behavior stays untouched.
/// Fails fast on any missing, tampered, or invalid file when enabled.
pub fn load_startup_personality_profile(
    config: &PersonalityConfig,
) -> Result<Option<ValidatedCharacterProfile>, PersonalityLoadError> {
    if !config.enabled {
        return Ok(None);
    }
    let validated =
        load_character_profile(&config.manifest_path, Some(config.profile_version.as_str()))?;
    Ok(Some(validated))
}

/// Loads, SHA-256 verifies, and domain-validates a character profile from a manifest file.
pub fn load_character_profile(
    manifest_path: &Path,
    requested_version: Option<&str>,
) -> Result<ValidatedCharacterProfile, PersonalityLoadError> {
    let manifest_bytes =
        fs::read(manifest_path).map_err(|source| PersonalityLoadError::ManifestRead {
            path: manifest_path.to_path_buf(),
            source,
        })?;
    let manifest: PersonalityManifest = serde_json::from_slice(&manifest_bytes)
        .map_err(|error| PersonalityLoadError::ManifestParse(error.to_string()))?;
    validate_manifest(&manifest)?;

    let target_version = requested_version
        .map(str::trim)
        .filter(|version| !version.is_empty())
        .unwrap_or(manifest.active_version.as_str());

    let entry = manifest.profiles.get(target_version).ok_or_else(|| {
        let mut available: Vec<&str> = manifest.profiles.keys().map(String::as_str).collect();
        available.sort_unstable();
        PersonalityLoadError::VersionNotFound {
            requested_version: target_version.to_owned(),
            available: available.join(", "),
        }
    })?;
    validate_manifest_entry(&manifest, target_version, entry)?;

    let profile_path = resolve_safe_profile_path(manifest_path, &entry.file)?;
    let profile_bytes =
        fs::read(&profile_path).map_err(|source| PersonalityLoadError::ProfileRead {
            path: profile_path.clone(),
            source,
        })?;

    let actual_sha256 = sha256_hex(&profile_bytes);
    if actual_sha256 != entry.sha256 {
        return Err(PersonalityLoadError::HashMismatch {
            file: entry.file.clone(),
            expected: entry.sha256.clone(),
            actual: actual_sha256,
        });
    }

    let validated = ValidatedCharacterProfile::from_raw_bytes(&profile_bytes)?;
    verify_manifest_profile_alignment(entry, &validated)?;
    Ok(validated)
}

fn validate_manifest(manifest: &PersonalityManifest) -> Result<(), PersonalityLoadError> {
    if manifest.schema_version != SUPPORTED_PERSONALITY_SCHEMA_VERSION {
        return Err(PersonalityLoadError::ManifestValidation(format!(
            "unsupported manifest schema_version {}; expected {}",
            manifest.schema_version, SUPPORTED_PERSONALITY_SCHEMA_VERSION
        )));
    }
    if manifest.active_profile_id.trim().is_empty() {
        return Err(PersonalityLoadError::ManifestValidation(
            "active_profile_id must not be empty".to_owned(),
        ));
    }
    if manifest.active_version.trim().is_empty() {
        return Err(PersonalityLoadError::ManifestValidation(
            "active_version must not be empty".to_owned(),
        ));
    }
    if !manifest.profiles.contains_key(&manifest.active_version) {
        return Err(PersonalityLoadError::ManifestValidation(format!(
            "active_version '{}' missing from manifest.profiles",
            manifest.active_version
        )));
    }
    Ok(())
}

fn validate_manifest_entry(
    manifest: &PersonalityManifest,
    target_version: &str,
    entry: &ManifestProfileEntry,
) -> Result<(), PersonalityLoadError> {
    if entry.schema_version != SUPPORTED_PERSONALITY_SCHEMA_VERSION {
        return Err(PersonalityLoadError::ManifestValidation(format!(
            "unsupported entry schema_version {} for version '{}'",
            entry.schema_version, target_version
        )));
    }
    if entry.profile_id != manifest.active_profile_id {
        return Err(PersonalityLoadError::ManifestValidation(format!(
            "entry profile_id '{}' does not match manifest active_profile_id '{}'",
            entry.profile_id, manifest.active_profile_id
        )));
    }
    if entry.profile_version != target_version {
        return Err(PersonalityLoadError::ManifestValidation(format!(
            "entry profile_version '{}' does not match map key '{}'",
            entry.profile_version, target_version
        )));
    }
    if entry.description.trim().is_empty() {
        return Err(PersonalityLoadError::ManifestValidation(
            "entry description must not be empty".to_owned(),
        ));
    }
    if entry.sha256.len() != 64
        || !entry
            .sha256
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(PersonalityLoadError::ManifestValidation(format!(
            "entry sha256 for '{target_version}' must be 64 lowercase hex characters"
        )));
    }
    Ok(())
}

fn resolve_safe_profile_path(
    manifest_path: &Path,
    file: &str,
) -> Result<PathBuf, PersonalityLoadError> {
    if file.trim().is_empty() {
        return Err(PersonalityLoadError::UnsafeProfilePath {
            file: file.to_owned(),
        });
    }
    let rel = Path::new(file);
    if rel.is_absolute() {
        return Err(PersonalityLoadError::UnsafeProfilePath {
            file: file.to_owned(),
        });
    }
    for component in rel.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(PersonalityLoadError::UnsafeProfilePath {
                    file: file.to_owned(),
                });
            }
        }
    }

    let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let candidate = base_dir.join(rel);
    let canon_base =
        fs::canonicalize(base_dir).map_err(|source| PersonalityLoadError::ManifestRead {
            path: base_dir.to_path_buf(),
            source,
        })?;
    let canon_profile =
        fs::canonicalize(&candidate).map_err(|source| PersonalityLoadError::ProfileRead {
            path: candidate.clone(),
            source,
        })?;
    if !canon_profile.starts_with(&canon_base) {
        return Err(PersonalityLoadError::UnsafeProfilePath {
            file: file.to_owned(),
        });
    }
    Ok(canon_profile)
}

fn verify_manifest_profile_alignment(
    entry: &ManifestProfileEntry,
    validated: &ValidatedCharacterProfile,
) -> Result<(), PersonalityLoadError> {
    if validated.profile.profile_id != entry.profile_id {
        return Err(PersonalityLoadError::MetadataMismatch {
            field: "profile_id",
            manifest_value: entry.profile_id.clone(),
            profile_value: validated.profile.profile_id.clone(),
        });
    }
    if validated.profile.profile_version != entry.profile_version {
        return Err(PersonalityLoadError::MetadataMismatch {
            field: "profile_version",
            manifest_value: entry.profile_version.clone(),
            profile_value: validated.profile.profile_version.clone(),
        });
    }
    if validated.profile.schema_version != entry.schema_version {
        return Err(PersonalityLoadError::MetadataMismatch {
            field: "schema_version",
            manifest_value: entry.schema_version.to_string(),
            profile_value: validated.profile.schema_version.to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "pallavi_personality_test_{label}_{}",
                uuid::Uuid::new_v4()
            ));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn repo_manifest_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../llm/personalities/manifest.json")
    }

    fn repo_profile_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../llm/personalities/pallavi_profile_v1.json")
    }

    fn copy_valid_fixture_to(dir: &Path) -> (PathBuf, Vec<u8>, String) {
        let profile_bytes = fs::read(repo_profile_path()).expect("read canonical profile fixture");
        let digest = sha256_hex(&profile_bytes);
        fs::write(dir.join("pallavi_profile_v1.json"), &profile_bytes).expect("write profile copy");
        let manifest_path = dir.join("manifest.json");
        let manifest = PersonalityManifest {
            schema_version: 1,
            active_profile_id: "pallavi".to_owned(),
            active_version: "1.0.0".to_owned(),
            profiles: HashMap::from([(
                "1.0.0".to_owned(),
                ManifestProfileEntry {
                    profile_id: "pallavi".to_owned(),
                    profile_version: "1.0.0".to_owned(),
                    schema_version: 1,
                    file: "pallavi_profile_v1.json".to_owned(),
                    sha256: digest.clone(),
                    description: "test fixture".to_owned(),
                },
            )]),
        };
        fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&manifest).expect("serialize manifest"),
        )
        .expect("write manifest copy");
        (manifest_path, profile_bytes, digest)
    }

    #[test]
    fn loads_canonical_repository_personality_profile() {
        let validated = load_character_profile(&repo_manifest_path(), Some("1.0.0"))
            .expect("repository manifest + profile must load cleanly");
        assert_eq!(validated.profile.profile_id, "pallavi");
        assert_eq!(validated.profile.profile_version, "1.0.0");
        assert!(!validated.profile.identity.is_real_sai_pallavi);
        assert_eq!(validated.sha256.len(), 64);
    }

    #[test]
    fn startup_loader_respects_feature_flag() {
        let disabled = PersonalityConfig {
            enabled: false,
            manifest_path: PathBuf::from("nonexistent/manifest.json"),
            profile_version: "1.0.0".to_owned(),
        };
        assert!(
            load_startup_personality_profile(&disabled)
                .expect("disabled feature skips loading")
                .is_none()
        );

        let enabled_missing = PersonalityConfig {
            enabled: true,
            manifest_path: PathBuf::from("nonexistent/manifest.json"),
            profile_version: "1.0.0".to_owned(),
        };
        let err = load_startup_personality_profile(&enabled_missing)
            .expect_err("enabled with missing manifest must fail startup");
        assert!(matches!(err, PersonalityLoadError::ManifestRead { .. }));
    }

    #[test]
    fn rejects_sha256_mismatch() {
        let tmp = TempDirGuard::new("hash_mismatch");
        let (manifest_path, mut profile_bytes, _) = copy_valid_fixture_to(tmp.path());
        profile_bytes.extend_from_slice(b"\n ");
        fs::write(tmp.path().join("pallavi_profile_v1.json"), profile_bytes)
            .expect("tamper profile");

        let err = load_character_profile(&manifest_path, Some("1.0.0"))
            .expect_err("sha256 mismatch must fail");
        assert!(matches!(err, PersonalityLoadError::HashMismatch { .. }));
    }

    #[test]
    fn rejects_profile_version_and_id_mismatch() {
        let tmp = TempDirGuard::new("version_mismatch");
        let (manifest_path, _, _) = copy_valid_fixture_to(tmp.path());

        let missing_ver = load_character_profile(&manifest_path, Some("9.9.9"))
            .expect_err("missing version must fail");
        assert!(matches!(
            missing_ver,
            PersonalityLoadError::VersionNotFound { .. }
        ));

        let mut profile_json: serde_json::Value =
            serde_json::from_slice(&fs::read(tmp.path().join("pallavi_profile_v1.json")).unwrap())
                .unwrap();
        profile_json["profile_version"] = serde_json::json!("2.0.0");
        profile_json["metadata"]["profile_version"] = serde_json::json!("2.0.0");
        let edited_bytes = serde_json::to_vec(&profile_json).unwrap();
        let new_hash = sha256_hex(&edited_bytes);
        fs::write(tmp.path().join("pallavi_profile_v1.json"), &edited_bytes).unwrap();

        let mut manifest: PersonalityManifest =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        manifest.profiles.get_mut("1.0.0").unwrap().sha256 = new_hash;
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

        let mismatch_err = load_character_profile(&manifest_path, Some("1.0.0"))
            .expect_err("profile_version vs manifest mismatch must fail");
        assert!(matches!(
            mismatch_err,
            PersonalityLoadError::MetadataMismatch {
                field: "profile_version",
                ..
            }
        ));
    }

    #[test]
    fn rejects_manifest_profile_id_mismatch_and_path_traversal() {
        let tmp = TempDirGuard::new("id_and_traversal");
        let (manifest_path, _, _) = copy_valid_fixture_to(tmp.path());

        let mut manifest: PersonalityManifest =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        manifest.profiles.get_mut("1.0.0").unwrap().profile_id = "other".to_owned();
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let id_err = load_character_profile(&manifest_path, Some("1.0.0"))
            .expect_err("id mismatch must fail");
        assert!(matches!(
            id_err,
            PersonalityLoadError::ManifestValidation(_)
        ));

        manifest.profiles.get_mut("1.0.0").unwrap().profile_id = "pallavi".to_owned();
        manifest.profiles.get_mut("1.0.0").unwrap().file = "../pallavi_profile_v1.json".to_owned();
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let traversal_err = load_character_profile(&manifest_path, Some("1.0.0"))
            .expect_err("path traversal must fail");
        assert!(matches!(
            traversal_err,
            PersonalityLoadError::UnsafeProfilePath { .. }
        ));
    }

    #[test]
    fn rejects_missing_profile_file() {
        let tmp = TempDirGuard::new("missing_profile");
        let (manifest_path, _, _) = copy_valid_fixture_to(tmp.path());
        fs::remove_file(tmp.path().join("pallavi_profile_v1.json")).unwrap();

        let err = load_character_profile(&manifest_path, Some("1.0.0"))
            .expect_err("missing profile file must fail");
        assert!(matches!(err, PersonalityLoadError::ProfileRead { .. }));
    }
}
