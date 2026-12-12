//! Core domain layer for PALLAVI.
//!
//! Contains pure business entities, value objects, invariants, and domain errors.
//! This crate intentionally has zero database, HTTP, or transport dependencies.

pub mod agent;
pub mod analysis;
pub mod candidate;
pub mod document;
pub mod error;
pub mod memory;
pub mod outbox;
pub mod personality;
pub mod review;
pub mod security;
pub mod source;
pub mod validation;

pub use agent::{
    AgentDefinition, AgentDefinitionId, AgentMessage, AgentMessageId, AgentMessageRole, AgentRun,
    AgentRunCheckpoint, AgentRunCheckpointId, AgentRunEvent, AgentRunEventId, AgentRunEventType,
    AgentRunId, AgentRunStatus, AgentSession, AgentSessionId, AgentSessionStatus, AgentStatus,
    DEFAULT_AGENT_DISPLAY_NAME, DEFAULT_AGENT_KEY, ExecutionPhase, validate_agent_input_text,
    validate_session_title,
};
pub use analysis::{
    AnalysisClassificationSummary, AnalysisConfidence, AnalysisEvidence, EvidenceKind,
    MemoryComparisonClassification, MemoryPairAnalysis, PairRetrievalSignals,
    RecommendedReviewAction, TemporalRelationship, analyze_memory_pair,
    deduplicate_candidate_records, determine_temporal_relationship, normalize_for_comparison,
    sort_pair_analyses,
};

pub use candidate::{
    DeduplicatedBatch, MemoryCandidate, NewMemoryCandidate, deduplicate_candidates,
};
pub use document::{
    DEFAULT_MAX_DOCUMENT_BYTES, DocumentMediaType, ValidatedDocument, max_base64_chars_for_bytes,
    max_http_body_bytes_for_limit, sanitize_filename, sha256_hex,
};
pub use error::DomainError;
pub use memory::{
    ConfidenceScore, ImportanceScore, MemoryContent, MemoryId, MemoryLifecycleStatus, MemoryRecord,
    MemoryType, NewMemoryRecord, NewVersionInput,
};
pub use outbox::{OutboxAggregateType, OutboxEvent, OutboxEventId, OutboxEventType, OutboxStatus};
pub use personality::{
    AffectionPolicy, AffectionTone, AppearancePreferences, AutonomyPreference,
    CANONICAL_CHARACTER_NAME, CANONICAL_PROFILE_ID, CharacterBoundaries, CharacterIdentity,
    CharacterInterests, CharacterKind, CharacterProfile, CharacterProfileMetadata,
    CharacterValueTag, CharacterValues, CommunicationLanguage, CommunicationPreferences,
    ConversationIntent, CoreTrait, CoreTraits, EmotionalCharacterConfig, EmotionalMode,
    ExplicitPersonalityOverride, ExpressivenessLevel, FictionalWorldProfile, HumourLevel,
    HumourPolicy, HumourSuitability, IdentityTransparencyRule, InteractionStyle, InterestTopic,
    LanguageResolutionSource, MemoryHandlingPreference, PersonalityPolicyResolver,
    PersonalityResolutionInput, PersonalityResolutionMetadata, ProfileStatus,
    RelationshipPreferences, RelationshipToneTag, ResolutionPriorityTier, ResolvedPersonalityState,
    SUPPORTED_PERSONALITY_SCHEMA_VERSION, SareeFabric, SeriousnessLevel, SignatureQuirk,
    TaskContext, TeasingPolicy, ThinkingPreferences, ThinkingStyle, TraitBalancePair,
    UserInteractionSignal, ValidatedCharacterProfile,
};
pub use review::{
    MemoryRelationship, MemoryRelationshipId, MemoryRelationshipType, MemoryReview,
    MemoryReviewDecision, MemoryReviewId, MemoryReviewStatus, OrderedMemoryPair, ReviewActor,
    ReviewActorKind, ReviewAuditEventKind, ReviewDecisionEvent, compute_memory_fingerprint,
    normalize_optional_reason,
};
pub use security::{
    API_TOKEN_PREFIX, ApiCredential, ApprovalRequest, ApprovalRequestId, ApprovalStatus,
    AuthenticatedPrincipal, Capability, CredentialId, CredentialStatus, GeneratedToken,
    PolicyAction, PolicyDecision, PolicyEngine, Principal, PrincipalId, PrincipalStatus,
    PrincipalType, RoleTemplate, SecurityAuditEvent, SecurityAuditEventId, SecurityAuditOutcome,
    generate_api_token, hash_api_token, intersect_capabilities, sha256_canonical_json,
    validate_external_key, verify_api_token_hash,
};
pub use source::{MemorySource, MemorySourceId, NewMemorySource, SourceKind};
pub use validation::validate_collection_name;
