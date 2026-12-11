use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::DomainError;

/// Default maximum permitted raw document payload size (2 MiB).
pub const DEFAULT_MAX_DOCUMENT_BYTES: usize = 2 * 1024 * 1024;

/// Maximum permitted length for a sanitized upload filename.
pub const MAX_FILENAME_CHARS: usize = 255;

/// Supported document formats for Milestone 02 ingestion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocumentMediaType {
    PlainText,
    Markdown,
    Pdf,
}

impl DocumentMediaType {
    /// Canonical MIME type string.
    pub const fn mime_type(&self) -> &'static str {
        match self {
            Self::PlainText => "text/plain",
            Self::Markdown => "text/markdown",
            Self::Pdf => "application/pdf",
        }
    }

    /// Resolves and validates supported document formats from MIME type and optional filename.
    pub fn parse(mime_type: Option<&str>, filename: Option<&str>) -> Result<Self, DomainError> {
        let by_mime = match mime_type
            .map(|raw| {
                raw.split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase()
            })
            .as_deref()
        {
            Some("") | None => None,
            Some("text/plain") => Some(Self::PlainText),
            Some("text/markdown" | "text/x-markdown") => Some(Self::Markdown),
            Some("application/pdf") => Some(Self::Pdf),
            Some(other) => {
                return Err(DomainError::Validation(format!(
                    "unsupported document content_type '{other}'; supported types are text/plain, text/markdown, application/pdf"
                )));
            }
        };

        let by_ext = match filename.and_then(extract_extension).as_deref() {
            None => None,
            Some("txt" | "text" | "log") => Some(Self::PlainText),
            Some("md" | "markdown") => Some(Self::Markdown),
            Some("pdf") => Some(Self::Pdf),
            Some(other) => {
                return Err(DomainError::Validation(format!(
                    "unsupported document extension '.{other}'; supported extensions are .txt, .md, .markdown, .pdf"
                )));
            }
        };

        match (by_mime, by_ext) {
            (Some(m), Some(e)) if m != e => Err(DomainError::Validation(format!(
                "document content_type '{}' does not match filename extension",
                m.mime_type()
            ))),
            (Some(m), _) => Ok(m),
            (None, Some(e)) => Ok(e),
            (None, None) => Err(DomainError::Validation(
                "document requires a supported content_type or filename extension".to_owned(),
            )),
        }
    }
}

/// Validated document payload ready for text extraction and provenance tracking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedDocument {
    pub filename: String,
    pub media_type: DocumentMediaType,
    pub raw_bytes: Vec<u8>,
    pub content_hash_sha256: String,
}

impl ValidatedDocument {
    /// Validates filename safety, media type, byte size bounds, and UTF-8 for text/markdown.
    pub fn from_bytes(
        filename: &str,
        mime_type: Option<&str>,
        raw_bytes: Vec<u8>,
        max_bytes: usize,
    ) -> Result<Self, DomainError> {
        let safe_filename = sanitize_filename(filename)?;
        let media_type = DocumentMediaType::parse(mime_type, Some(&safe_filename))?;

        if raw_bytes.is_empty() {
            return Err(DomainError::Validation(
                "document content cannot be empty".to_owned(),
            ));
        }

        if raw_bytes.len() > max_bytes {
            return Err(DomainError::Validation(format!(
                "document exceeds maximum size of {max_bytes} bytes"
            )));
        }

        match media_type {
            DocumentMediaType::PlainText | DocumentMediaType::Markdown => {
                let text = std::str::from_utf8(&raw_bytes).map_err(|_| {
                    DomainError::Validation(
                        "text/markdown documents must be valid UTF-8".to_owned(),
                    )
                })?;
                if text.trim().is_empty() {
                    return Err(DomainError::Validation(
                        "document text cannot be blank".to_owned(),
                    ));
                }
            }
            DocumentMediaType::Pdf => {
                if !raw_bytes.starts_with(b"%PDF-") {
                    return Err(DomainError::Validation(
                        "invalid PDF header; expected '%PDF-'".to_owned(),
                    ));
                }
            }
        }

        let content_hash_sha256 = sha256_hex(&raw_bytes);

        Ok(Self {
            filename: safe_filename,
            media_type,
            raw_bytes,
            content_hash_sha256,
        })
    }
}

/// Validates that a supplied filename is a safe basename with no path traversal or control chars.
pub fn sanitize_filename(raw: &str) -> Result<String, DomainError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(DomainError::Validation(
            "document filename cannot be empty".to_owned(),
        ));
    }
    if trimmed.chars().count() > MAX_FILENAME_CHARS {
        return Err(DomainError::Validation(format!(
            "document filename exceeds {MAX_FILENAME_CHARS} characters"
        )));
    }
    if trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.contains(':')
        || trimmed.chars().any(char::is_control)
    {
        return Err(DomainError::Validation(
            "document filename must be a safe basename without path separators or traversal"
                .to_owned(),
        ));
    }

    Ok(trimmed.to_owned())
}

/// Computes base64-encoded ceiling length for a given raw byte limit.
pub const fn max_base64_chars_for_bytes(max_bytes: usize) -> usize {
    max_bytes.div_ceil(3).saturating_mul(4)
}

/// Computes a safe HTTP request body cap for JSON payloads containing raw text or base64 documents.
pub const fn max_http_body_bytes_for_limit(max_document_bytes: usize) -> usize {
    max_base64_chars_for_bytes(max_document_bytes).saturating_add(16 * 1024)
}

/// Computes lowercase hexadecimal SHA-256 digest for provenance tracking.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

fn extract_extension(filename: &str) -> Option<String> {
    let (_, ext) = filename.rsplit_once('.')?;
    let trimmed = ext.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_markdown_document_and_hashes_content() {
        let doc = ValidatedDocument::from_bytes(
            "notes.md",
            Some("text/markdown"),
            b"# PALLAVI\nUser builds PALLAVI in Rust.".to_vec(),
            DEFAULT_MAX_DOCUMENT_BYTES,
        )
        .unwrap();

        assert_eq!(doc.media_type, DocumentMediaType::Markdown);
        assert_eq!(doc.filename, "notes.md");
        assert_eq!(doc.content_hash_sha256.len(), 64);
    }

    #[test]
    fn rejects_path_traversal_in_filename() {
        let err = ValidatedDocument::from_bytes(
            "../secrets.txt",
            Some("text/plain"),
            b"hello".to_vec(),
            DEFAULT_MAX_DOCUMENT_BYTES,
        )
        .unwrap_err();
        assert!(matches!(err, DomainError::Validation(_)));
    }

    #[test]
    fn rejects_oversized_or_unsupported_documents() {
        let oversized =
            ValidatedDocument::from_bytes("big.txt", Some("text/plain"), vec![b'a'; 128], 64)
                .unwrap_err();
        assert!(matches!(oversized, DomainError::Validation(_)));

        let exe = ValidatedDocument::from_bytes(
            "script.py",
            Some("text/x-python"),
            b"print('hi')".to_vec(),
            DEFAULT_MAX_DOCUMENT_BYTES,
        )
        .unwrap_err();
        assert!(matches!(exe, DomainError::Validation(_)));
    }
}
