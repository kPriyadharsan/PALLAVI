//! Core domain layer for SALLAVI.
//!
//! Contains pure business entities, value objects, invariants, and domain errors.
//! This crate intentionally has zero database, HTTP, or transport dependencies.

pub mod error;
pub mod memory;
pub mod source;
pub mod validation;

pub use error::DomainError;
pub use memory::{
    ConfidenceScore, ImportanceScore, MemoryContent, MemoryId, MemoryRecord, MemoryType,
    NewMemoryRecord,
};
pub use source::{MemorySource, MemorySourceId, NewMemorySource, SourceKind};
pub use validation::validate_collection_name;
