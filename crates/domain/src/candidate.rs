use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::DomainError;
use crate::memory::{
    ConfidenceScore, ImportanceScore, MemoryContent, MemoryRecord, MemoryType, NewMemoryRecord,
};
use crate::source::MemorySourceId;
use crate::validation::{MAX_LABEL_CHARS, validate_metadata_object, validate_non_empty_text};

/// Maximum number of entities or tags stored on a single extracted memory candidate.
pub const MAX_LABELS_PER_CANDIDATE: usize = 32;

/// Input payload for constructing a domain-validated [`MemoryCandidate`].
#[derive(Debug, Clone)]
pub struct NewMemoryCandidate {
    pub content: String,
    pub memory_type: MemoryType,
    pub importance: f32,
    pub confidence: f32,
    pub entities: Vec<String>,
    pub tags: Vec<String>,
}

/// Validated candidate memory returned by an extraction engine prior to persistence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryCandidate {
    pub content: MemoryContent,
    pub memory_type: MemoryType,
    pub importance: ImportanceScore,
    pub confidence: ConfidenceScore,
    pub entities: Vec<String>,
    pub tags: Vec<String>,
}

impl MemoryCandidate {
    /// Validates candidate fields using PALLAVI domain invariants.
    pub fn new(input: NewMemoryCandidate) -> Result<Self, DomainError> {
        let content = MemoryContent::new(&input.content)?;
        let importance = ImportanceScore::new(input.importance)?;
        let confidence = ConfidenceScore::new(input.confidence)?;
        let entities = normalize_labels("entities", input.entities, false)?;
        let tags = normalize_labels("tags", input.tags, true)?;

        Ok(Self {
            content,
            memory_type: input.memory_type,
            importance,
            confidence,
            entities,
            tags,
        })
    }

    /// Converts this validated candidate into an authoritative [`MemoryRecord`],
    /// preserving entities, tags, and extraction provenance inside structured metadata.
    pub fn into_memory_record(
        self,
        source_label: &str,
        source_id: Option<MemorySourceId>,
        extra_metadata: Value,
    ) -> Result<MemoryRecord, DomainError> {
        let mut metadata_map = match validate_metadata_object(extra_metadata)? {
            Value::Object(map) => map,
            _ => Map::new(),
        };

        if !self.entities.is_empty() {
            metadata_map.insert(
                "entities".to_owned(),
                Value::Array(self.entities.into_iter().map(Value::String).collect()),
            );
        }
        if !self.tags.is_empty() {
            metadata_map.insert(
                "tags".to_owned(),
                Value::Array(self.tags.into_iter().map(Value::String).collect()),
            );
        }

        MemoryRecord::new(NewMemoryRecord {
            memory_type: self.memory_type,
            content: self.content.as_str().to_owned(),
            source: source_label.to_owned(),
            source_id,
            importance: self.importance.value(),
            confidence: self.confidence.value(),
            metadata: Value::Object(metadata_map),
        })
    }
}

/// Deduplication outcome for a single extraction batch.
#[derive(Debug, Clone, PartialEq)]
pub struct DeduplicatedBatch {
    pub candidates: Vec<MemoryCandidate>,
    pub duplicates_removed: usize,
}

/// Removes duplicate statements within an extraction batch using case-insensitive,
/// whitespace-normalized content comparison, retaining the stronger candidate on collision.
pub fn deduplicate_candidates(candidates: Vec<MemoryCandidate>) -> DeduplicatedBatch {
    let mut kept: Vec<MemoryCandidate> = Vec::with_capacity(candidates.len());
    let mut index_by_key: std::collections::HashMap<String, usize> =
        std::collections::HashMap::with_capacity(candidates.len());
    let mut duplicates_removed = 0usize;

    for candidate in candidates {
        let key = normalize_dedup_key(candidate.content.as_str());
        if let Some(&existing_idx) = index_by_key.get(&key) {
            duplicates_removed += 1;
            let existing = &kept[existing_idx];
            if candidate.confidence.value() > existing.confidence.value()
                || (candidate.confidence.value() - existing.confidence.value()).abs() < f32::EPSILON
                    && candidate.importance.value() > existing.importance.value()
            {
                kept[existing_idx] = candidate;
            }
        } else {
            let idx = kept.len();
            index_by_key.insert(key, idx);
            kept.push(candidate);
        }
    }

    DeduplicatedBatch {
        candidates: kept,
        duplicates_removed,
    }
}

pub(crate) fn normalize_dedup_key(content: &str) -> String {
    content
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn normalize_labels(
    field: &str,
    items: Vec<String>,
    lowercase: bool,
) -> Result<Vec<String>, DomainError> {
    if items.len() > MAX_LABELS_PER_CANDIDATE {
        return Err(DomainError::Validation(format!(
            "{field} exceeds maximum count of {MAX_LABELS_PER_CANDIDATE}"
        )));
    }

    let mut seen = HashSet::with_capacity(items.len());
    let mut normalized = Vec::with_capacity(items.len());
    for raw in items {
        let trimmed = validate_non_empty_text(field, &raw, MAX_LABEL_CHARS)?;
        let value = if lowercase {
            trimmed.to_ascii_lowercase()
        } else {
            trimmed
        };
        let dedup_key = value.to_ascii_lowercase();
        if seen.insert(dedup_key) {
            normalized.push(value);
        }
    }
    Ok(normalized)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn validates_and_normalizes_memory_candidate() {
        let candidate = MemoryCandidate::new(NewMemoryCandidate {
            content: "  Prefers Rust for core infrastructure. ".to_owned(),
            memory_type: MemoryType::Preference,
            importance: 0.9,
            confidence: 0.95,
            entities: vec!["Rust".to_owned(), "rust".to_owned(), "PALLAVI".to_owned()],
            tags: vec!["Programming".to_owned(), "programming".to_owned()],
        })
        .unwrap();

        assert_eq!(candidate.entities, vec!["Rust", "PALLAVI"]);
        assert_eq!(candidate.tags, vec!["programming"]);

        let record = candidate
            .into_memory_record("manual", None, json!({"prompt_version": "v1"}))
            .unwrap();
        assert_eq!(record.metadata["entities"], json!(["Rust", "PALLAVI"]));
        assert_eq!(record.metadata["tags"], json!(["programming"]));
        assert_eq!(record.metadata["prompt_version"], json!("v1"));
    }

    #[test]
    fn rejects_invalid_candidate_scores() {
        let err = MemoryCandidate::new(NewMemoryCandidate {
            content: "Valid statement".to_owned(),
            memory_type: MemoryType::Fact,
            importance: 1.2,
            confidence: 0.9,
            entities: vec![],
            tags: vec![],
        })
        .unwrap_err();
        assert!(matches!(err, DomainError::Validation(_)));
    }

    #[test]
    fn deduplicates_candidates_keeping_higher_confidence() {
        let low = MemoryCandidate::new(NewMemoryCandidate {
            content: "User is learning   Rust".to_owned(),
            memory_type: MemoryType::Fact,
            importance: 0.7,
            confidence: 0.6,
            entities: vec![],
            tags: vec![],
        })
        .unwrap();
        let high = MemoryCandidate::new(NewMemoryCandidate {
            content: "user is learning rust".to_owned(),
            memory_type: MemoryType::Fact,
            importance: 0.8,
            confidence: 0.95,
            entities: vec!["Rust".to_owned()],
            tags: vec![],
        })
        .unwrap();
        let distinct = MemoryCandidate::new(NewMemoryCandidate {
            content: "PALLAVI uses PostgreSQL".to_owned(),
            memory_type: MemoryType::Fact,
            importance: 0.85,
            confidence: 0.9,
            entities: vec![],
            tags: vec![],
        })
        .unwrap();

        let result = deduplicate_candidates(vec![low, high, distinct]);
        assert_eq!(result.duplicates_removed, 1);
        assert_eq!(result.candidates.len(), 2);
        assert!((result.candidates[0].confidence.value() - 0.95).abs() < f32::EPSILON);
    }
}
