//! Core domain layer for SALLAVI.
//!
//! Contains pure business entities, value objects, invariants, and domain errors.
//! This crate intentionally has zero database, HTTP, or transport dependencies.

pub mod candidate;
pub mod document;
pub mod error;
pub mod memory;
pub mod outbox;
pub mod source;
pub mod validation;

pub use candidate::{
    DeduplicatedBatch, MemoryCandidate, NewMemoryCandidate, deduplicate_candidates,
};
pub use document::{
    DEFAULT_MAX_DOCUMENT_BYTES, DocumentMediaType, ValidatedDocument, sanitize_filename, sha256_hex,
};
pub use error::DomainError;
pub use memory::{
    ConfidenceScore, ImportanceScore, MemoryContent, MemoryId, MemoryRecord, MemoryType,
    NewMemoryRecord,
};
pub use outbox::{OutboxAggregateType, OutboxEvent, OutboxEventId, OutboxEventType, OutboxStatus};
pub use source::{MemorySource, MemorySourceId, NewMemorySource, SourceKind};
pub use validation::validate_collection_name;
