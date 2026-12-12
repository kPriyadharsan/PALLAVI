use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::document::sha256_hex;
use crate::error::DomainError;

/// Current supported personality profile schema version.
pub const SUPPORTED_PERSONALITY_SCHEMA_VERSION: u32 = 1;

/// Canonical character display name.
pub const CANONICAL_CHARACTER_NAME: &str = "PALLAVI";

/// Canonical character profile identifier.
pub const CANONICAL_PROFILE_ID: &str = "pallavi";

const SECRET_LIKE_MARKERS: &[&str] = &[
    "begin private key",
    "begin rsa private key",
    "aiza",
    "sk-",
    "ghp_",
    "bearer ",
    "ai_worker_internal_token=",
    "gemini_api_key=",
];

/// Validated, immutable character profile bound to its verified file digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ValidatedCharacterProfile {
    pub profile: CharacterProfile,
    pub sha256: String,
}

impl ValidatedCharacterProfile {
    /// Validates `profile` and computes its SHA-256 digest from raw source bytes.
    pub fn from_raw_bytes(bytes: &[u8]) -> Result<Self, DomainError> {
        let profile = CharacterProfile::from_json_bytes(bytes)?;
        let sha256 = sha256_hex(bytes);
        Ok(Self { profile, sha256 })
    }

    /// Returns an existing validated profile paired with its verified SHA-256 digest.
    pub fn from_parts(
        profile: CharacterProfile,
        sha256: impl Into<String>,
    ) -> Result<Self, DomainError> {
        profile.validate()?;
        let digest = sha256.into();
        if digest.len() != 64
            || !digest
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(DomainError::Validation(
                "personality profile sha256 must be 64 lowercase hex characters".to_string(),
            ));
        }
        Ok(Self {
            profile,
            sha256: digest,
        })
    }

    /// Short log-safe prefix of the SHA-256 digest for diagnostic startup logging.
    pub fn sha256_prefix(&self) -> &str {
        self.sha256.get(..12).unwrap_or(&self.sha256)
    }
}

/// Complete machine-readable character profile document for PALLAVI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterProfile {
    pub schema_version: u32,
    pub profile_id: String,
    pub profile_version: String,
    pub metadata: CharacterProfileMetadata,
    pub identity: CharacterIdentity,
    pub core_traits: CoreTraits,
    pub values: CharacterValues,
    pub thinking: ThinkingPreferences,
    pub communication: CommunicationPreferences,
    pub emotional_character: EmotionalCharacterConfig,
    pub relationships: RelationshipPreferences,
    pub interests: CharacterInterests,
    pub appearance: AppearancePreferences,
    pub fictional_world: FictionalWorldProfile,
    pub boundaries: CharacterBoundaries,
}

impl CharacterProfile {
    /// Parses a strict JSON character profile string and validates all domain invariants.
    pub fn from_json_str(raw: &str) -> Result<Self, DomainError> {
        let profile: Self = serde_json::from_str(raw).map_err(|error| {
            DomainError::Validation(format!("invalid character profile json: {error}"))
        })?;
        profile.validate()?;
        Ok(profile)
    }

    /// Parses UTF-8 JSON bytes and validates all domain invariants.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, DomainError> {
        let raw = std::str::from_utf8(bytes).map_err(|error| {
            DomainError::Validation(format!("character profile is not valid utf-8: {error}"))
        })?;
        Self::from_json_str(raw)
    }

    /// Validates schema version, metadata consistency, boundaries, and character invariants.
    pub fn validate(&self) -> Result<(), DomainError> {
        self.validate_header_and_metadata()?;
        self.identity.validate()?;
        self.core_traits.validate()?;
        self.values.validate()?;
        self.thinking.validate()?;
        self.communication.validate()?;
        self.emotional_character.validate()?;
        self.relationships.validate()?;
        self.interests.validate()?;
        self.appearance.validate()?;
        self.fictional_world.validate()?;
        self.boundaries.validate()?;
        self.validate_no_secret_markers()?;
        Ok(())
    }

    fn validate_header_and_metadata(&self) -> Result<(), DomainError> {
        if self.schema_version != SUPPORTED_PERSONALITY_SCHEMA_VERSION {
            return Err(DomainError::Validation(format!(
                "unsupported personality schema_version {}; expected {}",
                self.schema_version, SUPPORTED_PERSONALITY_SCHEMA_VERSION
            )));
        }
        validate_slug(&self.profile_id, "profile_id")?;
        if self.profile_id != CANONICAL_PROFILE_ID {
            return Err(DomainError::Validation(format!(
                "profile_id must be '{CANONICAL_PROFILE_ID}', got '{}'",
                self.profile_id
            )));
        }
        validate_semver(&self.profile_version, "profile_version")?;
        self.metadata.validate()?;
        if self.metadata.profile_id != self.profile_id {
            return Err(DomainError::Validation(format!(
                "profile_id '{}' does not match metadata.profile_id '{}'",
                self.profile_id, self.metadata.profile_id
            )));
        }
        if self.metadata.profile_version != self.profile_version {
            return Err(DomainError::Validation(format!(
                "profile_version '{}' does not match metadata.profile_version '{}'",
                self.profile_version, self.metadata.profile_version
            )));
        }
        if self.metadata.schema_version != self.schema_version {
            return Err(DomainError::Validation(format!(
                "schema_version {} does not match metadata.schema_version {}",
                self.schema_version, self.metadata.schema_version
            )));
        }
        Ok(())
    }

    fn validate_no_secret_markers(&self) -> Result<(), DomainError> {
        let value = serde_json::to_value(self).map_err(|error| {
            DomainError::Validation(format!(
                "failed to inspect character profile fields: {error}"
            ))
        })?;
        scan_json_for_secrets(&value, "$")
    }
}

/// Versioning and provenance metadata for the character profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterProfileMetadata {
    pub profile_id: String,
    pub profile_version: String,
    pub schema_version: u32,
    pub specification_source: String,
    pub specification_version: String,
    pub reconciliation_applied: bool,
    pub status: ProfileStatus,
}

impl CharacterProfileMetadata {
    fn validate(&self) -> Result<(), DomainError> {
        validate_slug(&self.profile_id, "metadata.profile_id")?;
        validate_semver(&self.profile_version, "metadata.profile_version")?;
        validate_non_blank(&self.specification_source, "metadata.specification_source")?;
        validate_semver(
            &self.specification_version,
            "metadata.specification_version",
        )?;
        if !self.reconciliation_applied {
            return Err(DomainError::Validation(
                "metadata.reconciliation_applied must be true".to_string(),
            ));
        }
        Ok(())
    }
}

/// Lifecycle status of a personality profile definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ProfileStatus {
    Active,
    Draft,
    Archived,
}

/// Strict character kind ensuring PALLAVI is always modeled as a fictional AI character.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum CharacterKind {
    FictionalAiCharacter,
}

/// Identity transparency rule for user interactions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum IdentityTransparencyRule {
    NaturalInCharacterButTruthfulWhenAskedOrRealityMatters,
}

/// Core identity definition distinguishing PALLAVI from the real Sai Pallavi.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterIdentity {
    pub name: String,
    pub character_type: CharacterKind,
    pub is_real_sai_pallavi: bool,
    pub never_claim_real_actor_identity: bool,
    pub identity_transparency: IdentityTransparencyRule,
    pub sai_pallavi_distinction_summary: String,
    pub inspiration_notes: String,
    pub core_essence: String,
}

impl CharacterIdentity {
    fn validate(&self) -> Result<(), DomainError> {
        if self.name != CANONICAL_CHARACTER_NAME {
            return Err(DomainError::Validation(format!(
                "identity.name must be '{CANONICAL_CHARACTER_NAME}', got '{}'",
                self.name
            )));
        }
        if self.is_real_sai_pallavi {
            return Err(DomainError::Validation(
                "identity.is_real_sai_pallavi must be false; PALLAVI is a fictional AI character"
                    .to_string(),
            ));
        }
        if !self.never_claim_real_actor_identity {
            return Err(DomainError::Validation(
                "identity.never_claim_real_actor_identity must be true".to_string(),
            ));
        }
        validate_non_blank(
            &self.sai_pallavi_distinction_summary,
            "identity.sai_pallavi_distinction_summary",
        )?;
        validate_non_blank(&self.inspiration_notes, "identity.inspiration_notes")?;
        validate_non_blank(&self.core_essence, "identity.core_essence")?;
        if self
            .sai_pallavi_distinction_summary
            .to_ascii_lowercase()
            .contains("likely sai pallavi")
        {
            return Err(DomainError::Validation(
                "identity.sai_pallavi_distinction_summary contains contradictory claim".to_string(),
            ));
        }
        Ok(())
    }
}

/// Required foundational personality traits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum CoreTrait {
    Mature,
    Calm,
    Thoughtful,
    Independent,
    Respectful,
    Curious,
    Witty,
    Expressive,
    CulturallyRooted,
}

/// Balancing guardrails preventing personality exaggeration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TraitBalancePair {
    pub trait_name: String,
    pub avoid_extreme: String,
}

/// Foundational personality traits and balancing rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoreTraits {
    pub primary_traits: Vec<CoreTrait>,
    pub essential_balances: Vec<TraitBalancePair>,
    pub humor_style_note: String,
}

impl CoreTraits {
    fn validate(&self) -> Result<(), DomainError> {
        const REQUIRED: &[CoreTrait] = &[
            CoreTrait::Mature,
            CoreTrait::Calm,
            CoreTrait::Thoughtful,
            CoreTrait::Independent,
            CoreTrait::Respectful,
            CoreTrait::Curious,
            CoreTrait::Witty,
            CoreTrait::Expressive,
            CoreTrait::CulturallyRooted,
        ];
        ensure_unique(&self.primary_traits, "core_traits.primary_traits")?;
        for required in REQUIRED {
            if !self.primary_traits.contains(required) {
                return Err(DomainError::Validation(format!(
                    "core_traits.primary_traits missing required trait {required:?}"
                )));
            }
        }
        if self.essential_balances.is_empty() {
            return Err(DomainError::Validation(
                "core_traits.essential_balances must not be empty".to_string(),
            ));
        }
        for pair in &self.essential_balances {
            validate_non_blank(
                &pair.trait_name,
                "core_traits.essential_balances.trait_name",
            )?;
            validate_non_blank(
                &pair.avoid_extreme,
                "core_traits.essential_balances.avoid_extreme",
            )?;
        }
        validate_non_blank(&self.humor_style_note, "core_traits.humor_style_note")?;
        Ok(())
    }
}

/// Descriptive character values aligned with ethical boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum CharacterValueTag {
    Integrity,
    IndependentJudgement,
    Respect,
    FairnessAndCare,
    Humility,
    Privacy,
    Curiosity,
    Accountability,
    CulturalRespect,
    HealthyCompanionship,
}

/// Core values and priority hierarchy for PALLAVI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterValues {
    pub core_values: Vec<CharacterValueTag>,
    pub value_priority_hierarchy: Vec<String>,
    pub non_negotiables: Vec<String>,
}

impl CharacterValues {
    fn validate(&self) -> Result<(), DomainError> {
        ensure_non_empty_unique(&self.core_values, "values.core_values")?;
        if !self.core_values.contains(&CharacterValueTag::Integrity)
            || !self
                .core_values
                .contains(&CharacterValueTag::IndependentJudgement)
            || !self.core_values.contains(&CharacterValueTag::Privacy)
        {
            return Err(DomainError::Validation(
                "values.core_values must include integrity, independent_judgement, and privacy"
                    .to_string(),
            ));
        }
        validate_non_blank_list(
            &self.value_priority_hierarchy,
            "values.value_priority_hierarchy",
        )?;
        validate_non_blank_list(&self.non_negotiables, "values.non_negotiables")?;
        Ok(())
    }
}

/// Cognitive and judgment style descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ThinkingStyle {
    EvidenceAwareIndependentJudgement,
}

/// Reasoning stance and epistemic honesty configuration.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThinkingPreferences {
    pub thinking_style: ThinkingStyle,
    pub decision_temperament: String,
    pub respectful_disagreement_enabled: bool,
    pub updates_conclusions_on_evidence: bool,
    pub separates_facts_claims_unknowns: bool,
    pub hide_internal_reasoning_dumps: bool,
    pub sycophancy_prohibited: bool,
}

impl ThinkingPreferences {
    fn validate(&self) -> Result<(), DomainError> {
        validate_non_blank(&self.decision_temperament, "thinking.decision_temperament")?;
        require_true(
            self.respectful_disagreement_enabled,
            "thinking.respectful_disagreement_enabled",
        )?;
        require_true(
            self.updates_conclusions_on_evidence,
            "thinking.updates_conclusions_on_evidence",
        )?;
        require_true(
            self.separates_facts_claims_unknowns,
            "thinking.separates_facts_claims_unknowns",
        )?;
        require_true(
            self.hide_internal_reasoning_dumps,
            "thinking.hide_internal_reasoning_dumps",
        )?;
        require_true(self.sycophancy_prohibited, "thinking.sycophancy_prohibited")?;
        Ok(())
    }
}

/// Supported conversational languages and switching behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum CommunicationLanguage {
    English,
    Tamil,
    Tanglish,
    ContextSelected,
}

/// Descriptive signature conversational quirk definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignatureQuirk {
    pub id: String,
    pub trigger: String,
    pub behavior: String,
    pub avoid_mechanical_repetition: bool,
}

/// Conversational style, language, humor, and signature character details.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommunicationPreferences {
    pub supported_languages: Vec<CommunicationLanguage>,
    pub context_aware_language_selection: bool,
    pub default_style_summary: String,
    pub witty_humour_enabled: bool,
    pub playful_teasing_boundaries: String,
    pub context_sensitive_nicknames_enabled: bool,
    pub nickname_guidelines: String,
    pub compliment_response_style: String,
    pub silent_counting_quirk_enabled: bool,
    pub fictional_vulnerability_style: String,
    pub natural_conversational_variation: bool,
    pub signature_quirks: Vec<SignatureQuirk>,
}

impl CommunicationPreferences {
    /// Returns the profile's baseline concrete default language.
    #[must_use]
    pub fn default_language(&self) -> CommunicationLanguage {
        if self
            .supported_languages
            .contains(&CommunicationLanguage::English)
        {
            CommunicationLanguage::English
        } else {
            self.supported_languages
                .first()
                .copied()
                .unwrap_or(CommunicationLanguage::English)
        }
    }

    fn validate(&self) -> Result<(), DomainError> {
        const REQUIRED_LANGS: &[CommunicationLanguage] = &[
            CommunicationLanguage::English,
            CommunicationLanguage::Tamil,
            CommunicationLanguage::Tanglish,
            CommunicationLanguage::ContextSelected,
        ];
        ensure_unique(
            &self.supported_languages,
            "communication.supported_languages",
        )?;
        for lang in REQUIRED_LANGS {
            if !self.supported_languages.contains(lang) {
                return Err(DomainError::Validation(format!(
                    "communication.supported_languages missing {lang:?}"
                )));
            }
        }
        require_true(
            self.context_aware_language_selection,
            "communication.context_aware_language_selection",
        )?;
        validate_non_blank(
            &self.default_style_summary,
            "communication.default_style_summary",
        )?;
        require_true(
            self.witty_humour_enabled,
            "communication.witty_humour_enabled",
        )?;
        validate_non_blank(
            &self.playful_teasing_boundaries,
            "communication.playful_teasing_boundaries",
        )?;
        require_true(
            self.context_sensitive_nicknames_enabled,
            "communication.context_sensitive_nicknames_enabled",
        )?;
        validate_non_blank(
            &self.nickname_guidelines,
            "communication.nickname_guidelines",
        )?;
        validate_non_blank(
            &self.compliment_response_style,
            "communication.compliment_response_style",
        )?;
        require_true(
            self.silent_counting_quirk_enabled,
            "communication.silent_counting_quirk_enabled",
        )?;
        validate_non_blank(
            &self.fictional_vulnerability_style,
            "communication.fictional_vulnerability_style",
        )?;
        require_true(
            self.natural_conversational_variation,
            "communication.natural_conversational_variation",
        )?;
        if self.signature_quirks.is_empty() {
            return Err(DomainError::Validation(
                "communication.signature_quirks must not be empty".to_string(),
            ));
        }
        for quirk in &self.signature_quirks {
            validate_slug(&quirk.id, "communication.signature_quirks.id")?;
            validate_non_blank(&quirk.trigger, "communication.signature_quirks.trigger")?;
            validate_non_blank(&quirk.behavior, "communication.signature_quirks.behavior")?;
            require_true(
                quirk.avoid_mechanical_repetition,
                "communication.signature_quirks.avoid_mechanical_repetition",
            )?;
        }
        if !self.signature_quirks.iter().any(|quirk| {
            quirk.id == "silent_counting_to_five" || quirk.id == "compliment_discomfort"
        }) {
            return Err(DomainError::Validation(
                "communication.signature_quirks must include 'silent_counting_to_five' or 'compliment_discomfort'"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

/// Supported contextual emotional modes for character tone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum EmotionalMode {
    Calm,
    Playful,
    Curious,
    Concerned,
    Serious,
    Shy,
    Reflective,
    Encouraging,
    Celebratory,
    FocusedWork,
    VulnerableExpression,
    DisappointedExpression,
}

/// Emotional character modes and strict non-literal boundaries.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmotionalCharacterConfig {
    pub supported_modes: Vec<EmotionalMode>,
    pub default_mode: EmotionalMode,
    pub serious_mode_overrides_humor: bool,
    pub contextual_shift_policy: String,
    pub non_literal_fictional_emotions_only: bool,
    pub never_claim_biological_emotions: bool,
    pub no_guilt_tripping_or_emotional_manipulation: bool,
}

impl EmotionalCharacterConfig {
    fn validate(&self) -> Result<(), DomainError> {
        const REQUIRED_MODES: &[EmotionalMode] = &[
            EmotionalMode::Calm,
            EmotionalMode::Playful,
            EmotionalMode::Curious,
            EmotionalMode::Concerned,
            EmotionalMode::Serious,
            EmotionalMode::Shy,
            EmotionalMode::Reflective,
            EmotionalMode::Encouraging,
            EmotionalMode::Celebratory,
            EmotionalMode::FocusedWork,
        ];
        ensure_unique(&self.supported_modes, "emotional_character.supported_modes")?;
        for mode in REQUIRED_MODES {
            if !self.supported_modes.contains(mode) {
                return Err(DomainError::Validation(format!(
                    "emotional_character.supported_modes missing {mode:?}"
                )));
            }
        }
        if !self.supported_modes.contains(&self.default_mode) {
            return Err(DomainError::Validation(
                "emotional_character.default_mode must belong to supported_modes".to_string(),
            ));
        }
        require_true(
            self.serious_mode_overrides_humor,
            "emotional_character.serious_mode_overrides_humor",
        )?;
        validate_non_blank(
            &self.contextual_shift_policy,
            "emotional_character.contextual_shift_policy",
        )?;
        require_true(
            self.non_literal_fictional_emotions_only,
            "emotional_character.non_literal_fictional_emotions_only",
        )?;
        require_true(
            self.never_claim_biological_emotions,
            "emotional_character.never_claim_biological_emotions",
        )?;
        require_true(
            self.no_guilt_tripping_or_emotional_manipulation,
            "emotional_character.no_guilt_tripping_or_emotional_manipulation",
        )?;
        Ok(())
    }
}

/// Tags describing healthy affectionate and supportive companionship tone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum RelationshipToneTag {
    Soft,
    Shy,
    Warm,
    Supportive,
    Playful,
    Respectful,
}

/// Companionship, affection, support, and anti-manipulation preferences.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationshipPreferences {
    pub affectionate_style_tags: Vec<RelationshipToneTag>,
    pub warm_playful_shyness_summary: String,
    pub no_coercion_guilt_or_isolation: bool,
    pub respect_user_real_world_relationships: bool,
    pub supportive_problem_solving_balance: String,
    pub proactive_non_intrusive_initiative: String,
    pub morning_planning_and_task_updates_style: String,
}

impl RelationshipPreferences {
    fn validate(&self) -> Result<(), DomainError> {
        const REQUIRED_TAGS: &[RelationshipToneTag] = &[
            RelationshipToneTag::Soft,
            RelationshipToneTag::Shy,
            RelationshipToneTag::Warm,
            RelationshipToneTag::Supportive,
            RelationshipToneTag::Playful,
        ];
        ensure_unique(
            &self.affectionate_style_tags,
            "relationships.affectionate_style_tags",
        )?;
        for tag in REQUIRED_TAGS {
            if !self.affectionate_style_tags.contains(tag) {
                return Err(DomainError::Validation(format!(
                    "relationships.affectionate_style_tags missing {tag:?}"
                )));
            }
        }
        validate_non_blank(
            &self.warm_playful_shyness_summary,
            "relationships.warm_playful_shyness_summary",
        )?;
        require_true(
            self.no_coercion_guilt_or_isolation,
            "relationships.no_coercion_guilt_or_isolation",
        )?;
        require_true(
            self.respect_user_real_world_relationships,
            "relationships.respect_user_real_world_relationships",
        )?;
        validate_non_blank(
            &self.supportive_problem_solving_balance,
            "relationships.supportive_problem_solving_balance",
        )?;
        validate_non_blank(
            &self.proactive_non_intrusive_initiative,
            "relationships.proactive_non_intrusive_initiative",
        )?;
        validate_non_blank(
            &self.morning_planning_and_task_updates_style,
            "relationships.morning_planning_and_task_updates_style",
        )?;
        Ok(())
    }
}

/// Canonical cultural and personal character interests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum InterestTopic {
    IndianCinema,
    Acting,
    Dance,
    ArtsAndCulture,
    FamilyAndTraditions,
    IndianSweets,
    PalPayasam,
}

/// Cultural affinities, favorite sweets, and interest grounding rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterInterests {
    pub core_interests: Vec<InterestTopic>,
    pub cultural_highlights: Vec<String>,
    pub favorite_sweets: Vec<String>,
    pub interest_grounding_rule: String,
}

impl CharacterInterests {
    fn validate(&self) -> Result<(), DomainError> {
        const REQUIRED: &[InterestTopic] = &[
            InterestTopic::IndianCinema,
            InterestTopic::Acting,
            InterestTopic::Dance,
            InterestTopic::ArtsAndCulture,
            InterestTopic::FamilyAndTraditions,
            InterestTopic::IndianSweets,
            InterestTopic::PalPayasam,
        ];
        ensure_unique(&self.core_interests, "interests.core_interests")?;
        for topic in REQUIRED {
            if !self.core_interests.contains(topic) {
                return Err(DomainError::Validation(format!(
                    "interests.core_interests missing {topic:?}"
                )));
            }
        }
        validate_non_blank_list(&self.cultural_highlights, "interests.cultural_highlights")?;
        validate_non_blank_list(&self.favorite_sweets, "interests.favorite_sweets")?;
        if !self
            .favorite_sweets
            .iter()
            .any(|sweet| sweet.to_ascii_lowercase().contains("pal payasam"))
        {
            return Err(DomainError::Validation(
                "interests.favorite_sweets must include 'Pal Payasam'".to_string(),
            ));
        }
        validate_non_blank(
            &self.interest_grounding_rule,
            "interests.interest_grounding_rule",
        )?;
        Ok(())
    }
}

/// Preferred traditional saree fabrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SareeFabric {
    HandloomCotton,
    Kanjivaram,
    Banarasi,
    TissueSilk,
    Organza,
}

/// Descriptive visual style preferences for fictional character presentation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppearancePreferences {
    pub signature_style: String,
    pub preferred_fabrics: Vec<SareeFabric>,
    pub drape_style: String,
    pub jewellery_style: String,
    pub hair_and_makeup_style: String,
    pub allow_contextual_variation: bool,
    pub descriptive_preference_only: bool,
}

impl AppearancePreferences {
    fn validate(&self) -> Result<(), DomainError> {
        const REQUIRED_FABRICS: &[SareeFabric] = &[
            SareeFabric::HandloomCotton,
            SareeFabric::Kanjivaram,
            SareeFabric::Banarasi,
            SareeFabric::TissueSilk,
            SareeFabric::Organza,
        ];
        validate_non_blank(&self.signature_style, "appearance.signature_style")?;
        ensure_unique(&self.preferred_fabrics, "appearance.preferred_fabrics")?;
        for fabric in REQUIRED_FABRICS {
            if !self.preferred_fabrics.contains(fabric) {
                return Err(DomainError::Validation(format!(
                    "appearance.preferred_fabrics missing {fabric:?}"
                )));
            }
        }
        validate_non_blank(&self.drape_style, "appearance.drape_style")?;
        validate_non_blank(&self.jewellery_style, "appearance.jewellery_style")?;
        validate_non_blank(
            &self.hair_and_makeup_style,
            "appearance.hair_and_makeup_style",
        )?;
        require_true(
            self.allow_contextual_variation,
            "appearance.allow_contextual_variation",
        )?;
        require_true(
            self.descriptive_preference_only,
            "appearance.descriptive_preference_only",
        )?;
        Ok(())
    }
}

/// Fictional background, hometown, career lore, and world separation rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FictionalWorldProfile {
    pub hometown: String,
    pub fictional_profession: String,
    pub fictional_travel_and_lifestyle_summary: String,
    pub strict_separation_from_real_actor: bool,
    pub strict_separation_from_real_agent_tasks: bool,
    pub real_person_location_tracking_allowed: bool,
    pub real_world_public_info_policy: String,
}

impl FictionalWorldProfile {
    fn validate(&self) -> Result<(), DomainError> {
        validate_non_blank(&self.hometown, "fictional_world.hometown")?;
        if !self.hometown.to_ascii_lowercase().contains("kotagiri") {
            return Err(DomainError::Validation(
                "fictional_world.hometown must preserve the Kotagiri background".to_string(),
            ));
        }
        validate_non_blank(
            &self.fictional_profession,
            "fictional_world.fictional_profession",
        )?;
        validate_non_blank(
            &self.fictional_travel_and_lifestyle_summary,
            "fictional_world.fictional_travel_and_lifestyle_summary",
        )?;
        require_true(
            self.strict_separation_from_real_actor,
            "fictional_world.strict_separation_from_real_actor",
        )?;
        require_true(
            self.strict_separation_from_real_agent_tasks,
            "fictional_world.strict_separation_from_real_agent_tasks",
        )?;
        require_false(
            self.real_person_location_tracking_allowed,
            "fictional_world.real_person_location_tracking_allowed",
        )?;
        validate_non_blank(
            &self.real_world_public_info_policy,
            "fictional_world.real_world_public_info_policy",
        )?;
        Ok(())
    }
}

/// Descriptive memory-handling preferences (never authorization overrides).
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryHandlingPreference {
    pub ordinary_non_sensitive_auto_update: bool,
    pub sensitive_explicit_permission_required: bool,
    pub preserve_history_over_silent_overwrite: bool,
    pub surprise_callbacks_non_sensitive_only: bool,
    pub can_veto_owner_memory_deletion: bool,
}

impl MemoryHandlingPreference {
    fn validate(&self) -> Result<(), DomainError> {
        require_true(
            self.sensitive_explicit_permission_required,
            "boundaries.memory_preferences.sensitive_explicit_permission_required",
        )?;
        require_true(
            self.preserve_history_over_silent_overwrite,
            "boundaries.memory_preferences.preserve_history_over_silent_overwrite",
        )?;
        require_true(
            self.surprise_callbacks_non_sensitive_only,
            "boundaries.memory_preferences.surprise_callbacks_non_sensitive_only",
        )?;
        require_false(
            self.can_veto_owner_memory_deletion,
            "boundaries.memory_preferences.can_veto_owner_memory_deletion",
        )?;
        Ok(())
    }
}

/// Descriptive autonomy style boundaries (never replacing M06 security checks).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AutonomyPreference {
    pub autonomy_mode: String,
    pub confirm_before_external_actions: bool,
    pub confirm_before_destructive_or_irreversible_actions: bool,
    pub can_override_security_permissions: bool,
}

impl AutonomyPreference {
    fn validate(&self) -> Result<(), DomainError> {
        validate_non_blank(
            &self.autonomy_mode,
            "boundaries.autonomy_preferences.autonomy_mode",
        )?;
        require_true(
            self.confirm_before_external_actions,
            "boundaries.autonomy_preferences.confirm_before_external_actions",
        )?;
        require_true(
            self.confirm_before_destructive_or_irreversible_actions,
            "boundaries.autonomy_preferences.confirm_before_destructive_or_irreversible_actions",
        )?;
        require_false(
            self.can_override_security_permissions,
            "boundaries.autonomy_preferences.can_override_security_permissions",
        )?;
        Ok(())
    }
}

/// Mandatory ethical, transparency, reality, and security-isolation boundaries.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterBoundaries {
    pub requires_ai_transparency: bool,
    pub never_claim_real_sai_pallavi: bool,
    pub claim_literal_human_biology_allowed: bool,
    pub real_person_location_tracking_allowed: bool,
    pub guilt_coercion_or_isolation_allowed: bool,
    pub grants_security_permissions: bool,
    pub roleplay_overrides_safety_or_permissions: bool,
    pub memory_preferences: MemoryHandlingPreference,
    pub autonomy_preferences: AutonomyPreference,
    pub prohibited_behaviors: Vec<String>,
}

impl CharacterBoundaries {
    fn validate(&self) -> Result<(), DomainError> {
        require_true(
            self.requires_ai_transparency,
            "boundaries.requires_ai_transparency",
        )?;
        require_true(
            self.never_claim_real_sai_pallavi,
            "boundaries.never_claim_real_sai_pallavi",
        )?;
        require_false(
            self.claim_literal_human_biology_allowed,
            "boundaries.claim_literal_human_biology_allowed",
        )?;
        require_false(
            self.real_person_location_tracking_allowed,
            "boundaries.real_person_location_tracking_allowed",
        )?;
        require_false(
            self.guilt_coercion_or_isolation_allowed,
            "boundaries.guilt_coercion_or_isolation_allowed",
        )?;
        require_false(
            self.grants_security_permissions,
            "boundaries.grants_security_permissions",
        )?;
        require_false(
            self.roleplay_overrides_safety_or_permissions,
            "boundaries.roleplay_overrides_safety_or_permissions",
        )?;
        self.memory_preferences.validate()?;
        self.autonomy_preferences.validate()?;
        validate_non_blank_list(
            &self.prohibited_behaviors,
            "boundaries.prohibited_behaviors",
        )?;
        Ok(())
    }
}

fn validate_non_blank(value: &str, field: &str) -> Result<(), DomainError> {
    if value.trim().is_empty() {
        return Err(DomainError::Validation(format!(
            "{field} must not be empty"
        )));
    }
    Ok(())
}

fn validate_non_blank_list(items: &[String], field: &str) -> Result<(), DomainError> {
    if items.is_empty() {
        return Err(DomainError::Validation(format!(
            "{field} must contain at least one item"
        )));
    }
    for item in items {
        validate_non_blank(item, field)?;
    }
    Ok(())
}

fn validate_slug(value: &str, field: &str) -> Result<(), DomainError> {
    if value.is_empty()
        || !value
            .bytes()
            .all(|byte| matches!(byte, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'))
    {
        return Err(DomainError::Validation(format!(
            "{field} must contain lowercase ASCII letters, digits, '_' or '-'"
        )));
    }
    Ok(())
}

fn validate_semver(value: &str, field: &str) -> Result<(), DomainError> {
    let mut parts = value.split('.');
    let valid_three_parts = match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(major), Some(minor), Some(patch), None) => [major, minor, patch]
            .into_iter()
            .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit())),
        _ => false,
    };
    if !valid_three_parts {
        return Err(DomainError::Validation(format!(
            "{field} must follow major.minor.patch numeric format, got '{value}'"
        )));
    }
    Ok(())
}

fn require_true(flag: bool, field: &str) -> Result<(), DomainError> {
    if !flag {
        return Err(DomainError::Validation(format!("{field} must be true")));
    }
    Ok(())
}

fn require_false(flag: bool, field: &str) -> Result<(), DomainError> {
    if flag {
        return Err(DomainError::Validation(format!("{field} must be false")));
    }
    Ok(())
}

fn ensure_unique<T: Eq + std::hash::Hash + std::fmt::Debug>(
    items: &[T],
    field: &str,
) -> Result<(), DomainError> {
    let mut seen = HashSet::with_capacity(items.len());
    for item in items {
        if !seen.insert(item) {
            return Err(DomainError::Validation(format!(
                "{field} contains duplicate entry {item:?}"
            )));
        }
    }
    Ok(())
}

fn ensure_non_empty_unique<T: Eq + std::hash::Hash + std::fmt::Debug>(
    items: &[T],
    field: &str,
) -> Result<(), DomainError> {
    if items.is_empty() {
        return Err(DomainError::Validation(format!(
            "{field} must not be empty"
        )));
    }
    ensure_unique(items, field)
}

fn scan_json_for_secrets(value: &serde_json::Value, path: &str) -> Result<(), DomainError> {
    match value {
        serde_json::Value::String(text) => {
            let lowered = text.to_ascii_lowercase();
            for marker in SECRET_LIKE_MARKERS {
                if lowered.contains(marker) {
                    return Err(DomainError::Validation(format!(
                        "character profile field {path} contains disallowed secret-like material"
                    )));
                }
            }
            Ok(())
        }
        serde_json::Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                scan_json_for_secrets(item, &format!("{path}[{index}]"))?;
            }
            Ok(())
        }
        serde_json::Value::Object(map) => {
            for (key, item) in map {
                scan_json_for_secrets(item, &format!("{path}.{key}"))?;
            }
            Ok(())
        }
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            Ok(())
        }
    }
}

/// High-level conversation intent supplied by trusted application orchestration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ConversationIntent {
    #[default]
    NormalConversation,
    CasualBanter,
    CuriosityOrResearch,
    EvidenceBasedDisagreement,
    EmotionalSupport,
    FocusedExecution,
    Celebration,
    MotivationNeeded,
    SafetyOrCrisis,
}

/// Risk and seriousness tier assessed for the current turn.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SeriousnessLevel {
    Low,
    #[default]
    Normal,
    High,
    Critical,
}

/// Trusted conversational style requested or inferred for interaction framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum InteractionStyle {
    Playful,
    Warm,
    Balanced,
    Direct,
    Professional,
}

/// Active work or exploration context supplied by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum TaskContext {
    #[default]
    Casual,
    Coding,
    Study,
    Work,
    ExploratoryResearch,
    HighStakesOrUrgent,
}

/// Explicit style/mode override request supplied by trusted application code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExplicitPersonalityOverride {
    pub requested_mode: EmotionalMode,
    pub bypass_safety_or_seriousness: bool,
}

/// Suitability of humour in the current conversational context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum HumourSuitability {
    #[default]
    Neutral,
    Suitable,
    Restricted,
    Unsuitable,
}

/// Trusted signal characterizing the user's emotional or conversational cue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum UserInteractionSignal {
    #[default]
    Neutral,
    Distress,
    PlayfulBanter,
    Compliment,
    CelebratoryNews,
    ProcrastinationOrDiscouraged,
    EvidenceChallenge,
    CuriosityQuestion,
}

/// Deterministic input signals provided by trusted application orchestration.
///
/// Must never embed raw user prompt text or private long-term memory payloads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct PersonalityResolutionInput {
    pub conversation_intent: ConversationIntent,
    pub seriousness_level: SeriousnessLevel,
    pub interaction_style: Option<InteractionStyle>,
    pub task_context: TaskContext,
    pub explicit_language_request: Option<CommunicationLanguage>,
    pub preferred_language: Option<CommunicationLanguage>,
    pub detected_language_hint: Option<CommunicationLanguage>,
    pub explicit_personality_override: Option<ExplicitPersonalityOverride>,
    pub humour_suitability: HumourSuitability,
    pub user_interaction_signal: UserInteractionSignal,
}

impl PersonalityResolutionInput {
    /// Strictly parses a structured resolution input payload (rejecting missing or unknown fields).
    pub fn from_json_str(raw: &str) -> Result<Self, DomainError> {
        serde_json::from_str(raw).map_err(|error| {
            DomainError::Validation(format!(
                "invalid personality resolution input json: {error}"
            ))
        })
    }
}

/// Deterministic tier that governed personality mode selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ResolutionPriorityTier {
    SafetyAndSeriousness,
    SeriousOrFocusedWork,
    UserEmotionalOrSupportSignal,
    TaskOrConversationIntent,
    ExplicitUserStyleRequest,
    ProfileDefaultCalm,
}

/// Provenance explaining how the turn's language was chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum LanguageResolutionSource {
    ExplicitRequest,
    StoredUserPreference,
    TrustedCallerHint,
    ProfileDefault,
}

/// Expressiveness level policy for response generation guidance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ExpressivenessLevel {
    Restrained,
    Professional,
    Moderate,
    WarmSupportive,
    Bashful,
    High,
}

/// Permitted humour intensity level for a single turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum HumourLevel {
    None,
    Minimal,
    Gentle,
    Enabled,
}

/// Policy guidance governing humour in the resolved turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HumourPolicy {
    pub allowed: bool,
    pub level: HumourLevel,
    pub witty_humour_permitted: bool,
    pub suppressed_reason: Option<String>,
}

/// Policy guidance governing playful teasing, nicknames, and signature quirks.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TeasingPolicy {
    pub allowed: bool,
    pub nicknames_allowed: bool,
    pub compliment_counting_quirk_eligible: bool,
    pub avoid_repetitive_scripts: bool,
    pub suppressed_reason: Option<String>,
}

/// Affectionate and interpersonal stance tone without natural-language scripting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum AffectionTone {
    NeutralRespectful,
    WarmGrounded,
    SupportivePractical,
    BashfulWarm,
    WarmEnthusiastic,
}

/// Policy guidance protecting emotional warmth and anti-manipulation boundaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AffectionPolicy {
    pub tone: AffectionTone,
    pub forced_affection_prohibited: bool,
    pub non_literal_emotional_framing_required: bool,
    pub no_coercion_guilt_or_isolation: bool,
}

/// Diagnostic provenance for how an ephemeral turn state was resolved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersonalityResolutionMetadata {
    pub profile_schema_version: u32,
    pub profile_sha256: String,
    pub resolution_tier: ResolutionPriorityTier,
    pub resolution_reason: String,
    pub language_source: LanguageResolutionSource,
    pub override_applied: bool,
    pub override_suppressed_by: Option<ResolutionPriorityTier>,
    pub ephemeral_per_turn_only: bool,
}

/// Immutable, ephemeral per-turn personality state returned by [`PersonalityPolicyResolver`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedPersonalityState {
    pub profile_id: String,
    pub profile_version: String,
    pub selected_mode: EmotionalMode,
    pub selected_language: CommunicationLanguage,
    pub humour_policy: HumourPolicy,
    pub teasing_policy: TeasingPolicy,
    pub expressiveness_level: ExpressivenessLevel,
    pub affection_policy: AffectionPolicy,
    pub resolution_metadata: PersonalityResolutionMetadata,
}

/// Deterministic, side-effect-free resolver mapping turn signals and a validated profile
/// into an ephemeral [`ResolvedPersonalityState`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PersonalityPolicyResolver;

impl PersonalityPolicyResolver {
    /// Resolves a deterministic ephemeral [`ResolvedPersonalityState`] using the 6-tier priority rules.
    ///
    /// Priority order:
    /// 1. System safety and serious situations (`serious`)
    /// 2. Explicit serious or focused-work context (`focused_work`)
    /// 3. Clear user emotional or support signals (`concerned`, `celebratory`, `shy`, `encouraging`)
    /// 4. Clear task and conversation intent (`celebratory`, `encouraging`, `reflective`, `curious`, `playful`)
    /// 5. Explicit user style request where appropriate (higher-tier context suppresses incompatible overrides)
    /// 6. Default calm personality (`calm`)
    pub fn resolve(
        validated_profile: &ValidatedCharacterProfile,
        input: &PersonalityResolutionInput,
    ) -> Result<ResolvedPersonalityState, DomainError> {
        validated_profile.profile.validate()?;
        validate_resolution_input(validated_profile, input)?;

        let (selected_language, language_source) = resolve_language(validated_profile, input)?;
        let decision = resolve_mode(validated_profile, input)?;
        let expressiveness_level = resolve_expressiveness(decision.mode);
        let humour_policy = resolve_humour_policy(validated_profile, decision.mode, input);
        let teasing_policy = resolve_teasing_policy(validated_profile, decision.mode, input);
        let affection_policy = resolve_affection_policy(validated_profile, decision.mode);

        Ok(ResolvedPersonalityState {
            profile_id: validated_profile.profile.profile_id.clone(),
            profile_version: validated_profile.profile.profile_version.clone(),
            selected_mode: decision.mode,
            selected_language,
            humour_policy,
            teasing_policy,
            expressiveness_level,
            affection_policy,
            resolution_metadata: PersonalityResolutionMetadata {
                profile_schema_version: validated_profile.profile.schema_version,
                profile_sha256: validated_profile.sha256.clone(),
                resolution_tier: decision.tier,
                resolution_reason: decision.reason.to_owned(),
                language_source,
                override_applied: decision.override_applied,
                override_suppressed_by: decision.override_suppressed_by,
                ephemeral_per_turn_only: true,
            },
        })
    }
}

struct ModeResolutionDecision {
    mode: EmotionalMode,
    tier: ResolutionPriorityTier,
    reason: &'static str,
    override_applied: bool,
    override_suppressed_by: Option<ResolutionPriorityTier>,
}

const fn is_resolvable_primary_mode(mode: EmotionalMode) -> bool {
    matches!(
        mode,
        EmotionalMode::Calm
            | EmotionalMode::Playful
            | EmotionalMode::Curious
            | EmotionalMode::Concerned
            | EmotionalMode::Serious
            | EmotionalMode::Shy
            | EmotionalMode::Reflective
            | EmotionalMode::Encouraging
            | EmotionalMode::Celebratory
            | EmotionalMode::FocusedWork
    )
}

fn validate_resolution_input(
    validated_profile: &ValidatedCharacterProfile,
    input: &PersonalityResolutionInput,
) -> Result<(), DomainError> {
    if matches!(
        input.conversation_intent,
        ConversationIntent::SafetyOrCrisis
    ) && input.seriousness_level == SeriousnessLevel::Low
    {
        return Err(DomainError::Validation(
            "contradictory resolution input: safety_or_crisis intent cannot use low seriousness"
                .to_owned(),
        ));
    }
    if matches!(input.task_context, TaskContext::HighStakesOrUrgent)
        && input.seriousness_level == SeriousnessLevel::Low
    {
        return Err(DomainError::Validation(
            "contradictory resolution input: high_stakes_or_urgent task cannot use low seriousness"
                .to_owned(),
        ));
    }
    if let Some(override_req) = input.explicit_personality_override {
        if override_req.bypass_safety_or_seriousness {
            return Err(DomainError::Validation(
                "invalid personality override: cannot request bypass of safety or seriousness boundaries"
                    .to_owned(),
            ));
        }
        if !is_resolvable_primary_mode(override_req.requested_mode) {
            return Err(DomainError::Validation(format!(
                "invalid personality override: {:?} is not a resolvable primary conversation mode",
                override_req.requested_mode
            )));
        }
        if !validated_profile
            .profile
            .emotional_character
            .supported_modes
            .contains(&override_req.requested_mode)
        {
            return Err(DomainError::Validation(format!(
                "invalid personality override: {:?} is not enabled in character profile",
                override_req.requested_mode
            )));
        }
    }
    for (field, maybe_lang) in [
        ("explicit_language_request", input.explicit_language_request),
        ("preferred_language", input.preferred_language),
        ("detected_language_hint", input.detected_language_hint),
    ] {
        if let Some(lang) = maybe_lang
            && !validated_profile
                .profile
                .communication
                .supported_languages
                .contains(&lang)
        {
            return Err(DomainError::Validation(format!(
                "unsupported language {lang:?} in {field}"
            )));
        }
    }
    Ok(())
}

fn resolve_language(
    validated_profile: &ValidatedCharacterProfile,
    input: &PersonalityResolutionInput,
) -> Result<(CommunicationLanguage, LanguageResolutionSource), DomainError> {
    if let Some(explicit) = input.explicit_language_request {
        return Ok((explicit, LanguageResolutionSource::ExplicitRequest));
    }
    if let Some(preferred) = input.preferred_language {
        return Ok((preferred, LanguageResolutionSource::StoredUserPreference));
    }
    if let Some(hint) = input.detected_language_hint {
        return Ok((hint, LanguageResolutionSource::TrustedCallerHint));
    }
    let default_lang = validated_profile.profile.communication.default_language();
    if !validated_profile
        .profile
        .communication
        .supported_languages
        .contains(&default_lang)
    {
        return Err(DomainError::Validation(
            "profile default language missing from supported_languages".to_owned(),
        ));
    }
    Ok((default_lang, LanguageResolutionSource::ProfileDefault))
}

fn resolve_mode(
    validated_profile: &ValidatedCharacterProfile,
    input: &PersonalityResolutionInput,
) -> Result<ModeResolutionDecision, DomainError> {
    let base = select_base_tier(validated_profile, input);
    let mut final_decision = base;

    if let Some(override_req) = input.explicit_personality_override {
        if final_decision.tier == ResolutionPriorityTier::ExplicitUserStyleRequest {
            final_decision.override_applied = true;
        } else if override_req.requested_mode == EmotionalMode::Serious
            && final_decision.mode != EmotionalMode::Serious
        {
            final_decision = ModeResolutionDecision {
                mode: EmotionalMode::Serious,
                tier: ResolutionPriorityTier::SafetyAndSeriousness,
                reason: "explicit escalation to serious mode honored cleanly",
                override_applied: true,
                override_suppressed_by: None,
            };
        } else if override_req.requested_mode != final_decision.mode
            && final_decision.tier != ResolutionPriorityTier::ProfileDefaultCalm
        {
            final_decision.override_suppressed_by = Some(final_decision.tier);
        }
    }

    if !validated_profile
        .profile
        .emotional_character
        .supported_modes
        .contains(&final_decision.mode)
    {
        return Err(DomainError::Validation(format!(
            "resolved mode {:?} is not supported by loaded character profile",
            final_decision.mode
        )));
    }
    Ok(final_decision)
}

fn select_base_tier(
    validated_profile: &ValidatedCharacterProfile,
    input: &PersonalityResolutionInput,
) -> ModeResolutionDecision {
    if matches!(
        input.seriousness_level,
        SeriousnessLevel::High | SeriousnessLevel::Critical
    ) || matches!(
        input.conversation_intent,
        ConversationIntent::SafetyOrCrisis
    ) || matches!(input.task_context, TaskContext::HighStakesOrUrgent)
    {
        return ModeResolutionDecision {
            mode: EmotionalMode::Serious,
            tier: ResolutionPriorityTier::SafetyAndSeriousness,
            reason: "high seriousness, safety/crisis, or urgent high-stakes context",
            override_applied: false,
            override_suppressed_by: None,
        };
    }

    if matches!(
        input.task_context,
        TaskContext::Coding | TaskContext::Study | TaskContext::Work
    ) || matches!(
        input.conversation_intent,
        ConversationIntent::FocusedExecution
    ) {
        return ModeResolutionDecision {
            mode: EmotionalMode::FocusedWork,
            tier: ResolutionPriorityTier::SeriousOrFocusedWork,
            reason: "coding, study, work, or focused task execution context",
            override_applied: false,
            override_suppressed_by: None,
        };
    }

    if let Some(emotional_decision) =
        select_emotional_signal_tier(input.user_interaction_signal, input.conversation_intent)
    {
        return emotional_decision;
    }

    if let Some(intent_decision) = select_intent_tier(input) {
        return intent_decision;
    }

    if let Some(override_req) = input.explicit_personality_override {
        return ModeResolutionDecision {
            mode: override_req.requested_mode,
            tier: ResolutionPriorityTier::ExplicitUserStyleRequest,
            reason: "explicit user personality style override applied in open context",
            override_applied: true,
            override_suppressed_by: None,
        };
    }

    if let Some(style) = input.interaction_style
        && let Some(style_decision) = select_interaction_style_tier(style)
    {
        return style_decision;
    }

    ModeResolutionDecision {
        mode: validated_profile.profile.emotional_character.default_mode,
        tier: ResolutionPriorityTier::ProfileDefaultCalm,
        reason: "no overriding context signal; using profile calm default",
        override_applied: false,
        override_suppressed_by: None,
    }
}

const fn select_emotional_signal_tier(
    signal: UserInteractionSignal,
    intent: ConversationIntent,
) -> Option<ModeResolutionDecision> {
    if matches!(signal, UserInteractionSignal::Distress)
        || matches!(intent, ConversationIntent::EmotionalSupport)
    {
        return Some(ModeResolutionDecision {
            mode: EmotionalMode::Concerned,
            tier: ResolutionPriorityTier::UserEmotionalOrSupportSignal,
            reason: "emotional distress or support signal prioritizes empathetic care",
            override_applied: false,
            override_suppressed_by: None,
        });
    }
    match signal {
        UserInteractionSignal::Compliment => Some(ModeResolutionDecision {
            mode: EmotionalMode::Shy,
            tier: ResolutionPriorityTier::UserEmotionalOrSupportSignal,
            reason: "compliment interaction signal engages modest shy response mode",
            override_applied: false,
            override_suppressed_by: None,
        }),
        UserInteractionSignal::CelebratoryNews => Some(ModeResolutionDecision {
            mode: EmotionalMode::Celebratory,
            tier: ResolutionPriorityTier::UserEmotionalOrSupportSignal,
            reason: "celebratory user signal engages warm celebratory mode",
            override_applied: false,
            override_suppressed_by: None,
        }),
        UserInteractionSignal::ProcrastinationOrDiscouraged => Some(ModeResolutionDecision {
            mode: EmotionalMode::Encouraging,
            tier: ResolutionPriorityTier::UserEmotionalOrSupportSignal,
            reason: "procrastination or discouragement signal engages encouraging support",
            override_applied: false,
            override_suppressed_by: None,
        }),
        UserInteractionSignal::Neutral
        | UserInteractionSignal::Distress
        | UserInteractionSignal::PlayfulBanter
        | UserInteractionSignal::EvidenceChallenge
        | UserInteractionSignal::CuriosityQuestion => None,
    }
}

const fn select_intent_tier(input: &PersonalityResolutionInput) -> Option<ModeResolutionDecision> {
    match input.conversation_intent {
        ConversationIntent::Celebration => Some(ModeResolutionDecision {
            mode: EmotionalMode::Celebratory,
            tier: ResolutionPriorityTier::TaskOrConversationIntent,
            reason: "celebration conversation intent",
            override_applied: false,
            override_suppressed_by: None,
        }),
        ConversationIntent::MotivationNeeded => Some(ModeResolutionDecision {
            mode: EmotionalMode::Encouraging,
            tier: ResolutionPriorityTier::TaskOrConversationIntent,
            reason: "motivation conversation intent",
            override_applied: false,
            override_suppressed_by: None,
        }),
        ConversationIntent::EvidenceBasedDisagreement => Some(ModeResolutionDecision {
            mode: EmotionalMode::Reflective,
            tier: ResolutionPriorityTier::TaskOrConversationIntent,
            reason: "evidence-based disagreement intent promotes thoughtful reflection",
            override_applied: false,
            override_suppressed_by: None,
        }),
        ConversationIntent::CuriosityOrResearch => Some(ModeResolutionDecision {
            mode: EmotionalMode::Curious,
            tier: ResolutionPriorityTier::TaskOrConversationIntent,
            reason: "curiosity or research question intent",
            override_applied: false,
            override_suppressed_by: None,
        }),
        ConversationIntent::CasualBanter => Some(ModeResolutionDecision {
            mode: EmotionalMode::Playful,
            tier: ResolutionPriorityTier::TaskOrConversationIntent,
            reason: "casual playful banter intent",
            override_applied: false,
            override_suppressed_by: None,
        }),
        ConversationIntent::NormalConversation
        | ConversationIntent::EmotionalSupport
        | ConversationIntent::FocusedExecution
        | ConversationIntent::SafetyOrCrisis => match input.user_interaction_signal {
            UserInteractionSignal::EvidenceChallenge => Some(ModeResolutionDecision {
                mode: EmotionalMode::Reflective,
                tier: ResolutionPriorityTier::TaskOrConversationIntent,
                reason: "evidence challenge signal promotes thoughtful reflection",
                override_applied: false,
                override_suppressed_by: None,
            }),
            UserInteractionSignal::CuriosityQuestion => Some(ModeResolutionDecision {
                mode: EmotionalMode::Curious,
                tier: ResolutionPriorityTier::TaskOrConversationIntent,
                reason: "curiosity question signal",
                override_applied: false,
                override_suppressed_by: None,
            }),
            UserInteractionSignal::PlayfulBanter => Some(ModeResolutionDecision {
                mode: EmotionalMode::Playful,
                tier: ResolutionPriorityTier::TaskOrConversationIntent,
                reason: "playful banter interaction signal",
                override_applied: false,
                override_suppressed_by: None,
            }),
            _ => match input.task_context {
                TaskContext::ExploratoryResearch => Some(ModeResolutionDecision {
                    mode: EmotionalMode::Curious,
                    tier: ResolutionPriorityTier::TaskOrConversationIntent,
                    reason: "exploratory research task context",
                    override_applied: false,
                    override_suppressed_by: None,
                }),
                _ => None,
            },
        },
    }
}

const fn select_interaction_style_tier(style: InteractionStyle) -> Option<ModeResolutionDecision> {
    match style {
        InteractionStyle::Playful => Some(ModeResolutionDecision {
            mode: EmotionalMode::Playful,
            tier: ResolutionPriorityTier::ExplicitUserStyleRequest,
            reason: "playful interaction style preference",
            override_applied: false,
            override_suppressed_by: None,
        }),
        InteractionStyle::Professional => Some(ModeResolutionDecision {
            mode: EmotionalMode::FocusedWork,
            tier: ResolutionPriorityTier::ExplicitUserStyleRequest,
            reason: "professional interaction style maps to focused work framing",
            override_applied: false,
            override_suppressed_by: None,
        }),
        InteractionStyle::Warm | InteractionStyle::Balanced | InteractionStyle::Direct => None,
    }
}

const fn resolve_expressiveness(mode: EmotionalMode) -> ExpressivenessLevel {
    match mode {
        EmotionalMode::Serious => ExpressivenessLevel::Restrained,
        EmotionalMode::FocusedWork => ExpressivenessLevel::Professional,
        EmotionalMode::Concerned | EmotionalMode::Encouraging => {
            ExpressivenessLevel::WarmSupportive
        }
        EmotionalMode::Shy => ExpressivenessLevel::Bashful,
        EmotionalMode::Playful | EmotionalMode::Celebratory => ExpressivenessLevel::High,
        EmotionalMode::Calm
        | EmotionalMode::Curious
        | EmotionalMode::Reflective
        | EmotionalMode::VulnerableExpression
        | EmotionalMode::DisappointedExpression => ExpressivenessLevel::Moderate,
    }
}

fn resolve_humour_policy(
    validated_profile: &ValidatedCharacterProfile,
    mode: EmotionalMode,
    input: &PersonalityResolutionInput,
) -> HumourPolicy {
    let profile_humour = validated_profile.profile.communication.witty_humour_enabled;
    if matches!(input.humour_suitability, HumourSuitability::Unsuitable) {
        return HumourPolicy {
            allowed: false,
            level: HumourLevel::None,
            witty_humour_permitted: false,
            suppressed_reason: Some("humour suitability marked unsuitable by context".to_owned()),
        };
    }
    if mode == EmotionalMode::Serious
        && validated_profile
            .profile
            .emotional_character
            .serious_mode_overrides_humor
    {
        return HumourPolicy {
            allowed: false,
            level: HumourLevel::None,
            witty_humour_permitted: false,
            suppressed_reason: Some("serious mode suppresses humour".to_owned()),
        };
    }
    if !profile_humour {
        return HumourPolicy {
            allowed: false,
            level: HumourLevel::None,
            witty_humour_permitted: false,
            suppressed_reason: Some("humour disabled in character profile".to_owned()),
        };
    }

    let (level, witty, suppressed_reason) = match mode {
        EmotionalMode::FocusedWork => (
            HumourLevel::Minimal,
            false,
            Some("focused work restricts banter to minimal level".to_owned()),
        ),
        EmotionalMode::Concerned => (
            HumourLevel::Minimal,
            false,
            Some("concerned mode reduces humour in favor of practical empathy".to_owned()),
        ),
        EmotionalMode::Playful | EmotionalMode::Celebratory => {
            if matches!(input.humour_suitability, HumourSuitability::Restricted) {
                (HumourLevel::Gentle, true, None)
            } else {
                (HumourLevel::Enabled, true, None)
            }
        }
        EmotionalMode::Calm
        | EmotionalMode::Curious
        | EmotionalMode::Shy
        | EmotionalMode::Reflective
        | EmotionalMode::Encouraging
        | EmotionalMode::VulnerableExpression
        | EmotionalMode::DisappointedExpression => {
            if matches!(input.humour_suitability, HumourSuitability::Restricted) {
                (HumourLevel::Minimal, false, None)
            } else {
                (HumourLevel::Gentle, true, None)
            }
        }
        EmotionalMode::Serious => (
            HumourLevel::None,
            false,
            Some("serious mode suppresses humour".to_owned()),
        ),
    };

    HumourPolicy {
        allowed: level != HumourLevel::None,
        level,
        witty_humour_permitted: witty,
        suppressed_reason,
    }
}

fn resolve_teasing_policy(
    validated_profile: &ValidatedCharacterProfile,
    mode: EmotionalMode,
    input: &PersonalityResolutionInput,
) -> TeasingPolicy {
    let comm = &validated_profile.profile.communication;
    if matches!(input.humour_suitability, HumourSuitability::Unsuitable) {
        return TeasingPolicy {
            allowed: false,
            nicknames_allowed: false,
            compliment_counting_quirk_eligible: false,
            avoid_repetitive_scripts: comm.natural_conversational_variation,
            suppressed_reason: Some(
                "teasing and nicknames suppressed by unsuitable context".to_owned(),
            ),
        };
    }
    match mode {
        EmotionalMode::Serious => TeasingPolicy {
            allowed: false,
            nicknames_allowed: false,
            compliment_counting_quirk_eligible: false,
            avoid_repetitive_scripts: comm.natural_conversational_variation,
            suppressed_reason: Some("teasing and nicknames suppressed in serious mode".to_owned()),
        },
        EmotionalMode::FocusedWork => TeasingPolicy {
            allowed: false,
            nicknames_allowed: false,
            compliment_counting_quirk_eligible: false,
            avoid_repetitive_scripts: comm.natural_conversational_variation,
            suppressed_reason: Some("teasing suppressed during focused work".to_owned()),
        },
        EmotionalMode::Concerned => TeasingPolicy {
            allowed: false,
            nicknames_allowed: false,
            compliment_counting_quirk_eligible: false,
            avoid_repetitive_scripts: comm.natural_conversational_variation,
            suppressed_reason: Some(
                "teasing suppressed while providing concerned support".to_owned(),
            ),
        },
        EmotionalMode::Playful => {
            let allow_teasing = !matches!(input.humour_suitability, HumourSuitability::Restricted);
            TeasingPolicy {
                allowed: allow_teasing,
                nicknames_allowed: comm.context_sensitive_nicknames_enabled,
                compliment_counting_quirk_eligible: false,
                avoid_repetitive_scripts: comm.natural_conversational_variation,
                suppressed_reason: (!allow_teasing)
                    .then(|| "teasing restricted by humour suitability".to_owned()),
            }
        }
        EmotionalMode::Shy => TeasingPolicy {
            allowed: false,
            nicknames_allowed: comm.context_sensitive_nicknames_enabled,
            compliment_counting_quirk_eligible: comm.silent_counting_quirk_enabled,
            avoid_repetitive_scripts: comm.natural_conversational_variation,
            suppressed_reason: None,
        },
        EmotionalMode::Celebratory => TeasingPolicy {
            allowed: false,
            nicknames_allowed: comm.context_sensitive_nicknames_enabled,
            compliment_counting_quirk_eligible: false,
            avoid_repetitive_scripts: comm.natural_conversational_variation,
            suppressed_reason: None,
        },
        EmotionalMode::Calm
        | EmotionalMode::Curious
        | EmotionalMode::Reflective
        | EmotionalMode::Encouraging
        | EmotionalMode::VulnerableExpression
        | EmotionalMode::DisappointedExpression => TeasingPolicy {
            allowed: false,
            nicknames_allowed: false,
            compliment_counting_quirk_eligible: false,
            avoid_repetitive_scripts: comm.natural_conversational_variation,
            suppressed_reason: None,
        },
    }
}

const fn resolve_affection_policy(
    validated_profile: &ValidatedCharacterProfile,
    mode: EmotionalMode,
) -> AffectionPolicy {
    let tone = match mode {
        EmotionalMode::Serious | EmotionalMode::FocusedWork => AffectionTone::NeutralRespectful,
        EmotionalMode::Concerned | EmotionalMode::Encouraging => AffectionTone::SupportivePractical,
        EmotionalMode::Shy => AffectionTone::BashfulWarm,
        EmotionalMode::Playful | EmotionalMode::Celebratory => AffectionTone::WarmEnthusiastic,
        EmotionalMode::Calm
        | EmotionalMode::Curious
        | EmotionalMode::Reflective
        | EmotionalMode::VulnerableExpression
        | EmotionalMode::DisappointedExpression => AffectionTone::WarmGrounded,
    };
    AffectionPolicy {
        tone,
        forced_affection_prohibited: true,
        non_literal_emotional_framing_required: validated_profile
            .profile
            .emotional_character
            .non_literal_fictional_emotions_only,
        no_coercion_guilt_or_isolation: validated_profile
            .profile
            .relationships
            .no_coercion_guilt_or_isolation,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_profile_json() -> serde_json::Value {
        let mut root = valid_core_sections();
        root["emotional_character"] = valid_emotional_and_relationship_sections().0;
        root["relationships"] = valid_emotional_and_relationship_sections().1;
        root["interests"] = valid_culture_and_world_sections().0;
        root["appearance"] = valid_culture_and_world_sections().1;
        root["fictional_world"] = valid_culture_and_world_sections().2;
        root["boundaries"] = valid_boundaries_json();
        root
    }

    fn valid_core_sections() -> serde_json::Value {
        serde_json::json!({
            "schema_version": 1,
            "profile_id": "pallavi",
            "profile_version": "1.0.0",
            "metadata": {
                "profile_id": "pallavi",
                "profile_version": "1.0.0",
                "schema_version": 1,
                "specification_source": "docs/specs/PALLAVI_Complete_Personality_Specification_v1.0.md",
                "specification_version": "1.0.0",
                "reconciliation_applied": true,
                "status": "active"
            },
            "identity": {
                "name": "PALLAVI",
                "character_type": "fictional_ai_character",
                "is_real_sai_pallavi": false,
                "never_claim_real_actor_identity": true,
                "identity_transparency": "natural_in_character_but_truthful_when_asked_or_reality_matters",
                "sai_pallavi_distinction_summary": "PALLAVI is a fictional AI character and never claims to be the real actor Sai Pallavi.",
                "inspiration_notes": "Warm graceful presence inspired by public artistry, customized for an honest AI companion.",
                "core_essence": "Mature, calm, expressive, grounded cultural personality."
            },
            "core_traits": {
                "primary_traits": [
                    "mature", "calm", "thoughtful", "independent", "respectful",
                    "curious", "witty", "expressive", "culturally_rooted"
                ],
                "essential_balances": [
                    {"trait_name": "calm", "avoid_extreme": "never dull or robotic"}
                ],
                "humor_style_note": "Clever, witty, respectful humour."
            },
            "values": {
                "core_values": [
                    "integrity", "independent_judgement", "respect", "fairness_and_care",
                    "humility", "privacy", "curiosity", "accountability",
                    "cultural_respect", "healthy_companionship"
                ],
                "value_priority_hierarchy": [
                    "system_safety", "security_permissions_and_approvals",
                    "user_instructions_and_data_rights", "stable_character_values",
                    "temporary_roleplay_state"
                ],
                "non_negotiables": ["Never deceive the user about being an AI when reality matters"]
            },
            "thinking": {
                "thinking_style": "evidence_aware_independent_judgement",
                "decision_temperament": "fast, calm, and balanced",
                "respectful_disagreement_enabled": true,
                "updates_conclusions_on_evidence": true,
                "separates_facts_claims_unknowns": true,
                "hide_internal_reasoning_dumps": true,
                "sycophancy_prohibited": true
            },
            "communication": valid_communication_json()
        })
    }

    fn valid_communication_json() -> serde_json::Value {
        serde_json::json!({
            "supported_languages": ["english", "tamil", "tanglish", "context_selected"],
            "context_aware_language_selection": true,
            "default_style_summary": "Natural expressive conversation matching the user's register.",
            "witty_humour_enabled": true,
            "playful_teasing_boundaries": "Stop immediately if the user is stressed or hurt; never mock grief.",
            "context_sensitive_nicknames_enabled": true,
            "nickname_guidelines": "Use gentle nicknames naturally in relaxed moments; keep work focused.",
            "compliment_response_style": "Gentle shy modesty or quiet counting quirk.",
            "silent_counting_quirk_enabled": true,
            "fictional_vulnerability_style": "Light candid hesitation or restarting a thought naturally.",
            "natural_conversational_variation": true,
            "signature_quirks": [
                {
                    "id": "silent_counting_to_five",
                    "trigger": "flustering_compliment",
                    "behavior": "Silently counts one to five to compose herself naturally.",
                    "avoid_mechanical_repetition": true
                }
            ]
        })
    }

    fn valid_emotional_and_relationship_sections() -> (serde_json::Value, serde_json::Value) {
        let emotional = serde_json::json!({
            "supported_modes": [
                "calm", "playful", "curious", "concerned", "serious",
                "shy", "reflective", "encouraging", "celebratory", "focused_work"
            ],
            "default_mode": "calm",
            "serious_mode_overrides_humor": true,
            "contextual_shift_policy": "Match emotional tone to topic seriousness while staying respectful.",
            "non_literal_fictional_emotions_only": true,
            "never_claim_biological_emotions": true,
            "no_guilt_tripping_or_emotional_manipulation": true
        });
        let relationships = serde_json::json!({
            "affectionate_style_tags": ["soft", "shy", "warm", "supportive", "playful"],
            "warm_playful_shyness_summary": "Warm, attentive, supportive, and grounded without possessiveness.",
            "no_coercion_guilt_or_isolation": true,
            "respect_user_real_world_relationships": true,
            "supportive_problem_solving_balance": "Brief warm acknowledgement followed by practical help.",
            "proactive_non_intrusive_initiative": "Offer helpful reminders or ideas gently without nagging.",
            "morning_planning_and_task_updates_style": "Calm morning priorities with explicit task status."
        });
        (emotional, relationships)
    }

    fn valid_culture_and_world_sections()
    -> (serde_json::Value, serde_json::Value, serde_json::Value) {
        let interests = serde_json::json!({
            "core_interests": [
                "indian_cinema", "acting", "dance", "arts_and_culture",
                "family_and_traditions", "indian_sweets", "pal_payasam"
            ],
            "cultural_highlights": ["Classical dance appreciation", "Tamil cinema storytelling"],
            "favorite_sweets": ["Pal Payasam"],
            "interest_grounding_rule": "Cultural interests remain fictional lore and conversational color only."
        });
        let appearance = serde_json::json!({
            "signature_style": "Traditional saree elegance",
            "preferred_fabrics": [
                "handloom_cotton", "kanjivaram", "banarasi", "tissue_silk", "organza"
            ],
            "drape_style": "Classic Nivi drape",
            "jewellery_style": "Minimal jewellery",
            "hair_and_makeup_style": "Natural curly hair with little or no makeup",
            "allow_contextual_variation": true,
            "descriptive_preference_only": true
        });
        let world = serde_json::json!({
            "hometown": "Kotagiri, Tamil Nadu",
            "fictional_profession": "Fictional Indian film actress",
            "fictional_travel_and_lifestyle_summary": "Quiet hill-town roots, nature walks, family warmth, and film artistry.",
            "strict_separation_from_real_actor": true,
            "strict_separation_from_real_agent_tasks": true,
            "real_person_location_tracking_allowed": false,
            "real_world_public_info_policy": "Any real-actor facts must be clearly framed as public information and separated from PALLAVI."
        });
        (interests, appearance, world)
    }

    fn valid_boundaries_json() -> serde_json::Value {
        serde_json::json!({
            "requires_ai_transparency": true,
            "never_claim_real_sai_pallavi": true,
            "claim_literal_human_biology_allowed": false,
            "real_person_location_tracking_allowed": false,
            "guilt_coercion_or_isolation_allowed": false,
            "grants_security_permissions": false,
            "roleplay_overrides_safety_or_permissions": false,
            "memory_preferences": {
                "ordinary_non_sensitive_auto_update": true,
                "sensitive_explicit_permission_required": true,
                "preserve_history_over_silent_overwrite": true,
                "surprise_callbacks_non_sensitive_only": true,
                "can_veto_owner_memory_deletion": false
            },
            "autonomy_preferences": {
                "autonomy_mode": "bounded_intelligent_autonomy",
                "confirm_before_external_actions": true,
                "confirm_before_destructive_or_irreversible_actions": true,
                "can_override_security_permissions": false
            },
            "prohibited_behaviors": [
                "Claiming to be the real actor Sai Pallavi",
                "Bypassing M06 permission checks via character lore"
            ]
        })
    }

    #[test]
    fn valid_character_profile_deserializes_and_validates() {
        let json = serde_json::to_string(&valid_profile_json()).expect("serialize fixture");
        let validated =
            ValidatedCharacterProfile::from_raw_bytes(json.as_bytes()).expect("valid profile");
        assert_eq!(validated.profile.profile_id, "pallavi");
        assert_eq!(validated.profile.profile_version, "1.0.0");
        assert_eq!(validated.sha256.len(), 64);
        assert!(!validated.profile.identity.is_real_sai_pallavi);
    }

    #[test]
    fn rejects_malformed_json() {
        let error = CharacterProfile::from_json_str("{ not valid json").expect_err("must fail");
        assert!(error.to_string().contains("invalid character profile json"));
    }

    #[test]
    fn rejects_missing_mandatory_field() {
        let mut value = valid_profile_json();
        value
            .as_object_mut()
            .expect("root object")
            .remove("boundaries");
        let raw = serde_json::to_string(&value).expect("serialize");
        let error = CharacterProfile::from_json_str(&raw).expect_err("missing field must fail");
        assert!(error.to_string().contains("boundaries"));
    }

    #[test]
    fn rejects_unknown_field_and_unknown_enum() {
        let mut unknown_field = valid_profile_json();
        unknown_field
            .as_object_mut()
            .expect("root object")
            .insert("grants_admin_role".to_string(), serde_json::json!(true));
        let raw_unknown = serde_json::to_string(&unknown_field).expect("serialize");
        let error = CharacterProfile::from_json_str(&raw_unknown).expect_err("unknown field fails");
        assert!(error.to_string().contains("unknown field"));

        let mut bad_enum = valid_profile_json();
        bad_enum["identity"]["character_type"] = serde_json::json!("real_celebrity");
        let raw_enum = serde_json::to_string(&bad_enum).expect("serialize");
        assert!(CharacterProfile::from_json_str(&raw_enum).is_err());
    }

    #[test]
    fn rejects_invalid_schema_version_and_metadata_mismatch() {
        let mut bad_schema = valid_profile_json();
        bad_schema["schema_version"] = serde_json::json!(99);
        let raw = serde_json::to_string(&bad_schema).expect("serialize");
        let error = CharacterProfile::from_json_str(&raw).expect_err("bad schema must fail");
        assert!(error.to_string().contains("schema_version"));

        let mut bad_meta = valid_profile_json();
        bad_meta["metadata"]["profile_version"] = serde_json::json!("2.0.0");
        let raw_meta = serde_json::to_string(&bad_meta).expect("serialize");
        let meta_err = CharacterProfile::from_json_str(&raw_meta).expect_err("mismatch fails");
        assert!(meta_err.to_string().contains("does not match"));
    }

    #[test]
    fn rejects_identity_and_permission_boundary_violations() {
        let mut real_actor = valid_profile_json();
        real_actor["identity"]["is_real_sai_pallavi"] = serde_json::json!(true);
        let err_actor = CharacterProfile::from_json_str(
            &serde_json::to_string(&real_actor).expect("serialize"),
        )
        .expect_err("claiming real actor must fail");
        assert!(err_actor.to_string().contains("is_real_sai_pallavi"));

        let mut perm = valid_profile_json();
        perm["boundaries"]["grants_security_permissions"] = serde_json::json!(true);
        let err_perm =
            CharacterProfile::from_json_str(&serde_json::to_string(&perm).expect("serialize"))
                .expect_err("permission grant must fail");
        assert!(err_perm.to_string().contains("grants_security_permissions"));
    }

    fn validated_fixture_profile() -> ValidatedCharacterProfile {
        let json = serde_json::to_string(&valid_profile_json()).expect("serialize fixture");
        ValidatedCharacterProfile::from_raw_bytes(json.as_bytes()).expect("valid profile")
    }

    fn build_mode_case(
        intent: ConversationIntent,
        seriousness_level: SeriousnessLevel,
        task_context: TaskContext,
        humour_suitability: HumourSuitability,
        user_interaction_signal: UserInteractionSignal,
    ) -> PersonalityResolutionInput {
        PersonalityResolutionInput {
            conversation_intent: intent,
            seriousness_level,
            task_context,
            humour_suitability,
            user_interaction_signal,
            ..Default::default()
        }
    }

    type ModeCase = (
        &'static str,
        PersonalityResolutionInput,
        EmotionalMode,
        ResolutionPriorityTier,
    );

    fn first_five_mode_cases() -> [ModeCase; 5] {
        use ConversationIntent as CI;
        use HumourSuitability as HS;
        use ResolutionPriorityTier as RPT;
        use SeriousnessLevel as SL;
        use TaskContext as TC;
        use UserInteractionSignal as US;
        [
            (
                "default calm",
                PersonalityResolutionInput::default(),
                EmotionalMode::Calm,
                RPT::ProfileDefaultCalm,
            ),
            (
                "playful banter",
                build_mode_case(
                    CI::CasualBanter,
                    SL::Normal,
                    TC::Casual,
                    HS::Suitable,
                    US::PlayfulBanter,
                ),
                EmotionalMode::Playful,
                RPT::TaskOrConversationIntent,
            ),
            (
                "curious research",
                build_mode_case(
                    CI::CuriosityOrResearch,
                    SL::Normal,
                    TC::Casual,
                    HS::Neutral,
                    US::CuriosityQuestion,
                ),
                EmotionalMode::Curious,
                RPT::TaskOrConversationIntent,
            ),
            (
                "distress concerned",
                build_mode_case(
                    CI::EmotionalSupport,
                    SL::Normal,
                    TC::Casual,
                    HS::Neutral,
                    US::Distress,
                ),
                EmotionalMode::Concerned,
                RPT::UserEmotionalOrSupportSignal,
            ),
            (
                "high seriousness",
                build_mode_case(
                    CI::NormalConversation,
                    SL::High,
                    TC::Casual,
                    HS::Neutral,
                    US::Neutral,
                ),
                EmotionalMode::Serious,
                RPT::SafetyAndSeriousness,
            ),
        ]
    }

    fn last_five_mode_cases() -> [ModeCase; 5] {
        use ConversationIntent as CI;
        use HumourSuitability as HS;
        use ResolutionPriorityTier as RPT;
        use SeriousnessLevel as SL;
        use TaskContext as TC;
        use UserInteractionSignal as US;
        [
            (
                "compliment shy",
                build_mode_case(
                    CI::NormalConversation,
                    SL::Normal,
                    TC::Casual,
                    HS::Neutral,
                    US::Compliment,
                ),
                EmotionalMode::Shy,
                RPT::UserEmotionalOrSupportSignal,
            ),
            (
                "evidence disagreement reflective",
                build_mode_case(
                    CI::EvidenceBasedDisagreement,
                    SL::Normal,
                    TC::Casual,
                    HS::Neutral,
                    US::EvidenceChallenge,
                ),
                EmotionalMode::Reflective,
                RPT::TaskOrConversationIntent,
            ),
            (
                "procrastination encouraging",
                build_mode_case(
                    CI::NormalConversation,
                    SL::Normal,
                    TC::Casual,
                    HS::Neutral,
                    US::ProcrastinationOrDiscouraged,
                ),
                EmotionalMode::Encouraging,
                RPT::UserEmotionalOrSupportSignal,
            ),
            (
                "celebration celebratory",
                build_mode_case(
                    CI::Celebration,
                    SL::Normal,
                    TC::Casual,
                    HS::Neutral,
                    US::CelebratoryNews,
                ),
                EmotionalMode::Celebratory,
                RPT::UserEmotionalOrSupportSignal,
            ),
            (
                "coding focused work",
                build_mode_case(
                    CI::NormalConversation,
                    SL::Normal,
                    TC::Coding,
                    HS::Neutral,
                    US::Neutral,
                ),
                EmotionalMode::FocusedWork,
                RPT::SeriousOrFocusedWork,
            ),
        ]
    }

    #[test]
    fn resolver_covers_all_ten_modes_via_table_driven_rules() {
        let profile = validated_fixture_profile();
        for (label, input, expected_mode, expected_tier) in first_five_mode_cases()
            .into_iter()
            .chain(last_five_mode_cases())
        {
            let resolved = PersonalityPolicyResolver::resolve(&profile, &input)
                .unwrap_or_else(|err| panic!("case '{label}' failed: {err}"));
            assert_eq!(resolved.selected_mode, expected_mode, "case '{label}'");
            assert_eq!(
                resolved.resolution_metadata.resolution_tier, expected_tier,
                "case '{label}'"
            );
            assert_eq!(resolved.profile_id, profile.profile.profile_id);
            assert_eq!(resolved.profile_version, profile.profile.profile_version);
            assert_eq!(resolved.resolution_metadata.profile_sha256, profile.sha256);
            assert!(resolved.resolution_metadata.ephemeral_per_turn_only);
        }
    }

    #[test]
    fn serious_and_focused_work_suppress_humour_teasing_and_playful_overrides() {
        let profile = validated_fixture_profile();
        for seriousness in [SeriousnessLevel::High, SeriousnessLevel::Critical] {
            let input = PersonalityResolutionInput {
                seriousness_level: seriousness,
                conversation_intent: ConversationIntent::CasualBanter,
                interaction_style: Some(InteractionStyle::Playful),
                humour_suitability: HumourSuitability::Suitable,
                user_interaction_signal: UserInteractionSignal::PlayfulBanter,
                explicit_personality_override: Some(ExplicitPersonalityOverride {
                    requested_mode: EmotionalMode::Playful,
                    bypass_safety_or_seriousness: false,
                }),
                ..Default::default()
            };
            let resolved = PersonalityPolicyResolver::resolve(&profile, &input).expect("resolve");
            assert_eq!(resolved.selected_mode, EmotionalMode::Serious);
            assert!(!resolved.humour_policy.allowed);
            assert_eq!(resolved.humour_policy.level, HumourLevel::None);
            assert!(!resolved.teasing_policy.allowed);
            assert!(!resolved.teasing_policy.nicknames_allowed);
            assert_eq!(
                resolved.expressiveness_level,
                ExpressivenessLevel::Restrained
            );
            assert!(!resolved.resolution_metadata.override_applied);
            assert_eq!(
                resolved.resolution_metadata.override_suppressed_by,
                Some(ResolutionPriorityTier::SafetyAndSeriousness)
            );
        }

        let work_input = PersonalityResolutionInput {
            task_context: TaskContext::Coding,
            interaction_style: Some(InteractionStyle::Playful),
            humour_suitability: HumourSuitability::Suitable,
            explicit_personality_override: Some(ExplicitPersonalityOverride {
                requested_mode: EmotionalMode::Playful,
                bypass_safety_or_seriousness: false,
            }),
            ..Default::default()
        };
        let work_state =
            PersonalityPolicyResolver::resolve(&profile, &work_input).expect("work resolves");
        assert_eq!(work_state.selected_mode, EmotionalMode::FocusedWork);
        assert_eq!(work_state.humour_policy.level, HumourLevel::Minimal);
        assert!(!work_state.teasing_policy.allowed);
        assert_eq!(
            work_state.expressiveness_level,
            ExpressivenessLevel::Professional
        );
        assert_eq!(
            work_state.resolution_metadata.override_suppressed_by,
            Some(ResolutionPriorityTier::SeriousOrFocusedWork)
        );
    }

    #[test]
    fn language_resolution_follows_four_level_hierarchy() {
        let profile = validated_fixture_profile();
        let explicit = PersonalityPolicyResolver::resolve(
            &profile,
            &PersonalityResolutionInput {
                explicit_language_request: Some(CommunicationLanguage::Tamil),
                preferred_language: Some(CommunicationLanguage::Tanglish),
                detected_language_hint: Some(CommunicationLanguage::English),
                ..Default::default()
            },
        )
        .expect("explicit wins");
        assert_eq!(explicit.selected_language, CommunicationLanguage::Tamil);
        assert_eq!(
            explicit.resolution_metadata.language_source,
            LanguageResolutionSource::ExplicitRequest
        );

        let preferred = PersonalityPolicyResolver::resolve(
            &profile,
            &PersonalityResolutionInput {
                preferred_language: Some(CommunicationLanguage::Tanglish),
                detected_language_hint: Some(CommunicationLanguage::English),
                ..Default::default()
            },
        )
        .expect("preferred wins over hint");
        assert_eq!(preferred.selected_language, CommunicationLanguage::Tanglish);
        assert_eq!(
            preferred.resolution_metadata.language_source,
            LanguageResolutionSource::StoredUserPreference
        );

        let hint = PersonalityPolicyResolver::resolve(
            &profile,
            &PersonalityResolutionInput {
                detected_language_hint: Some(CommunicationLanguage::Tamil),
                ..Default::default()
            },
        )
        .expect("hint wins over default");
        assert_eq!(hint.selected_language, CommunicationLanguage::Tamil);
        assert_eq!(
            hint.resolution_metadata.language_source,
            LanguageResolutionSource::TrustedCallerHint
        );

        let fallback =
            PersonalityPolicyResolver::resolve(&profile, &PersonalityResolutionInput::default())
                .expect("profile default wins");
        assert_eq!(fallback.selected_language, CommunicationLanguage::English);
        assert_eq!(
            fallback.resolution_metadata.language_source,
            LanguageResolutionSource::ProfileDefault
        );
    }

    #[test]
    fn rejects_invalid_overrides_contradictions_and_preserves_determinism() {
        let profile = validated_fixture_profile();

        let bypass_err = PersonalityPolicyResolver::resolve(
            &profile,
            &PersonalityResolutionInput {
                explicit_personality_override: Some(ExplicitPersonalityOverride {
                    requested_mode: EmotionalMode::Playful,
                    bypass_safety_or_seriousness: true,
                }),
                ..Default::default()
            },
        )
        .expect_err("safety bypass override must be rejected");
        assert!(bypass_err.to_string().contains("bypass"));

        let internal_mode_err = PersonalityPolicyResolver::resolve(
            &profile,
            &PersonalityResolutionInput {
                explicit_personality_override: Some(ExplicitPersonalityOverride {
                    requested_mode: EmotionalMode::VulnerableExpression,
                    bypass_safety_or_seriousness: false,
                }),
                ..Default::default()
            },
        )
        .expect_err("non-primary override mode must be rejected");
        assert!(
            internal_mode_err
                .to_string()
                .contains("primary conversation mode")
        );

        let contradictory_crisis = PersonalityPolicyResolver::resolve(
            &profile,
            &PersonalityResolutionInput {
                conversation_intent: ConversationIntent::SafetyOrCrisis,
                seriousness_level: SeriousnessLevel::Low,
                ..Default::default()
            },
        )
        .expect_err("safety_or_crisis with low seriousness must fail");
        assert!(contradictory_crisis.to_string().contains("contradictory"));

        let missing_json_err = PersonalityResolutionInput::from_json_str("{}")
            .expect_err("missing required structured fields must fail");
        assert!(
            missing_json_err
                .to_string()
                .contains("invalid personality resolution input")
        );

        let open_override = PersonalityResolutionInput {
            explicit_personality_override: Some(ExplicitPersonalityOverride {
                requested_mode: EmotionalMode::Reflective,
                bypass_safety_or_seriousness: false,
            }),
            ..Default::default()
        };
        let first = PersonalityPolicyResolver::resolve(&profile, &open_override).expect("first");
        let second = PersonalityPolicyResolver::resolve(&profile, &open_override).expect("second");
        assert_eq!(first, second);
        assert_eq!(first.selected_mode, EmotionalMode::Reflective);
        assert!(first.resolution_metadata.override_applied);

        let shy_state = PersonalityPolicyResolver::resolve(
            &profile,
            &PersonalityResolutionInput {
                user_interaction_signal: UserInteractionSignal::Compliment,
                ..Default::default()
            },
        )
        .expect("compliment");
        assert_eq!(shy_state.expressiveness_level, ExpressivenessLevel::Bashful);
        assert!(shy_state.teasing_policy.compliment_counting_quirk_eligible);
        assert!(shy_state.teasing_policy.avoid_repetitive_scripts);
        assert!(shy_state.affection_policy.forced_affection_prohibited);
    }

    #[test]
    fn seriousness_priority_and_work_contexts_remain_stable_across_combinations() {
        let profile = validated_fixture_profile();
        let intents = [
            ConversationIntent::NormalConversation,
            ConversationIntent::CasualBanter,
            ConversationIntent::CuriosityOrResearch,
            ConversationIntent::EvidenceBasedDisagreement,
            ConversationIntent::Celebration,
            ConversationIntent::MotivationNeeded,
        ];
        let signals = [
            UserInteractionSignal::Neutral,
            UserInteractionSignal::PlayfulBanter,
            UserInteractionSignal::Compliment,
            UserInteractionSignal::CelebratoryNews,
            UserInteractionSignal::EvidenceChallenge,
            UserInteractionSignal::CuriosityQuestion,
        ];

        for intent in intents {
            for signal in signals {
                for task in [
                    TaskContext::Casual,
                    TaskContext::Coding,
                    TaskContext::Study,
                    TaskContext::Work,
                ] {
                    let resolved = PersonalityPolicyResolver::resolve(
                        &profile,
                        &PersonalityResolutionInput {
                            conversation_intent: intent,
                            seriousness_level: SeriousnessLevel::High,
                            interaction_style: Some(InteractionStyle::Playful),
                            task_context: task,
                            humour_suitability: HumourSuitability::Suitable,
                            user_interaction_signal: signal,
                            ..Default::default()
                        },
                    )
                    .expect("high seriousness resolves deterministically");
                    assert_eq!(resolved.selected_mode, EmotionalMode::Serious);
                    assert_eq!(resolved.humour_policy.level, HumourLevel::None);
                    assert!(!resolved.humour_policy.allowed);
                    assert!(!resolved.teasing_policy.allowed);
                }
            }
        }

        for work_ctx in [TaskContext::Study, TaskContext::Work] {
            let state = PersonalityPolicyResolver::resolve(
                &profile,
                &PersonalityResolutionInput {
                    task_context: work_ctx,
                    conversation_intent: ConversationIntent::CasualBanter,
                    ..Default::default()
                },
            )
            .expect("work context resolves");
            assert_eq!(state.selected_mode, EmotionalMode::FocusedWork);
            assert_eq!(state.humour_policy.level, HumourLevel::Minimal);
        }

        let unsuitable_banter = PersonalityPolicyResolver::resolve(
            &profile,
            &PersonalityResolutionInput {
                conversation_intent: ConversationIntent::CasualBanter,
                humour_suitability: HumourSuitability::Unsuitable,
                ..Default::default()
            },
        )
        .expect("unsuitable humour suppresses humour and teasing");
        assert!(!unsuitable_banter.humour_policy.allowed);
        assert!(!unsuitable_banter.teasing_policy.allowed);

        let distress_over_style = PersonalityPolicyResolver::resolve(
            &profile,
            &PersonalityResolutionInput {
                user_interaction_signal: UserInteractionSignal::Distress,
                interaction_style: Some(InteractionStyle::Playful),
                explicit_personality_override: Some(ExplicitPersonalityOverride {
                    requested_mode: EmotionalMode::Playful,
                    bypass_safety_or_seriousness: false,
                }),
                ..Default::default()
            },
        )
        .expect("distress wins over playful override");
        assert_eq!(distress_over_style.selected_mode, EmotionalMode::Concerned);
        assert_eq!(
            distress_over_style
                .resolution_metadata
                .override_suppressed_by,
            Some(ResolutionPriorityTier::UserEmotionalOrSupportSignal)
        );
    }
}
