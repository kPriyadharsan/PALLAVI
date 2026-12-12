use std::sync::Arc;
use std::time::Duration;

use pallavi_application::{
    AgentRuntimeSupervisor, AgentSessionManager, AnalyzeMemoryUseCase, ArchiveMemoryUseCase,
    AssembleContextUseCase, CheckReadinessUseCase, CreateManualMemoryUseCase,
    CreateMemoryVersionUseCase, DeleteMemoryUseCase, GetIndexingHealthUseCase,
    GetIngestionHealthUseCase, GetMemoryHistoryUseCase, GetMemoryUseCase, IdempotencyStore,
    IngestMemoryUseCase, ListMemoriesUseCase, ModelProvider, ReindexMemoriesUseCase,
    RescanReviewsUseCase, ReviewManagementUseCase, SearchMemoriesUseCase,
    SecurityGovernanceUseCase, SecurityRepository,
};
use pallavi_domain::DEFAULT_MAX_DOCUMENT_BYTES;

/// Container for memory and ingestion use cases injected into HTTP handlers.
#[derive(Clone)]
pub struct MemoryServices {
    pub create_manual: Arc<CreateManualMemoryUseCase>,
    pub create_version: Arc<CreateMemoryVersionUseCase>,
    pub ingest: Arc<IngestMemoryUseCase>,
    pub get: Arc<GetMemoryUseCase>,
    pub get_history: Arc<GetMemoryHistoryUseCase>,
    pub list: Arc<ListMemoriesUseCase>,
    pub archive: Arc<ArchiveMemoryUseCase>,
    pub delete: Arc<DeleteMemoryUseCase>,
    pub ingestion_health: Arc<GetIngestionHealthUseCase>,
    pub idempotency: Option<Arc<dyn IdempotencyStore>>,
    pub max_document_bytes: usize,
}

/// Container for semantic search, reranking, context assembly, and indexing health use cases.
#[derive(Clone)]
pub struct SemanticServices {
    pub search: Arc<SearchMemoriesUseCase>,
    pub context: Arc<AssembleContextUseCase>,
    pub analyze: Arc<AnalyzeMemoryUseCase>,
    pub reindex: Arc<ReindexMemoriesUseCase>,
    pub indexing_health: Arc<GetIndexingHealthUseCase>,
}

/// Container for M05.3 persistent review, duplicate relationship, and rescan use cases.
#[derive(Clone)]
pub struct ReviewServices {
    pub manager: Arc<ReviewManagementUseCase>,
    pub rescan: Arc<RescanReviewsUseCase>,
    pub idempotency: Option<Arc<dyn IdempotencyStore>>,
}

/// Container for M06 identity authentication, policy enforcement, human approvals, and audit logging.
#[derive(Clone)]
pub struct SecurityServices {
    pub use_case: Arc<SecurityGovernanceUseCase>,
    pub repo: Arc<dyn SecurityRepository>,
    pub auth_enabled: bool,
}

/// Container for M07.1 durable Agent Runtime session, supervisor, and streaming services.
#[derive(Clone)]
pub struct AgentServices {
    pub session_manager: Arc<AgentSessionManager>,
    pub supervisor: Arc<AgentRuntimeSupervisor>,
    pub model_provider: Arc<dyn ModelProvider>,
    pub idempotency: Option<Arc<dyn IdempotencyStore>>,
    pub sse_heartbeat_interval: Duration,
}

/// Shared immutable application state injected into Axum route handlers.
#[derive(Clone)]
pub struct AppState {
    pub service_name: &'static str,
    pub service_version: &'static str,
    pub readiness_use_case: Arc<CheckReadinessUseCase>,
    pub memory_services: Option<MemoryServices>,
    pub semantic_services: Option<SemanticServices>,
    pub review_services: Option<ReviewServices>,
    pub security_services: Option<SecurityServices>,
    pub agent_services: Option<AgentServices>,
    pub personality_profile: Option<Arc<pallavi_domain::ValidatedCharacterProfile>>,
}

impl AppState {
    /// Creates an application state containing readiness probes (useful for health-only tests).
    pub fn new(readiness_use_case: Arc<CheckReadinessUseCase>) -> Self {
        Self {
            service_name: "pallavi-api",
            service_version: env!("CARGO_PKG_VERSION"),
            readiness_use_case,
            memory_services: None,
            semantic_services: None,
            review_services: None,
            security_services: None,
            agent_services: None,
            personality_profile: None,
        }
    }

    /// Creates a full application state with readiness and Milestone 02 memory/ingestion use cases.
    pub fn with_memory_services(
        readiness_use_case: Arc<CheckReadinessUseCase>,
        memory_services: MemoryServices,
    ) -> Self {
        Self {
            service_name: "pallavi-api",
            service_version: env!("CARGO_PKG_VERSION"),
            readiness_use_case,
            memory_services: Some(memory_services),
            semantic_services: None,
            review_services: None,
            security_services: None,
            agent_services: None,
            personality_profile: None,
        }
    }

    /// Attaches Milestone 03 semantic search and indexing use cases.
    #[must_use]
    pub fn with_semantic_services(mut self, semantic_services: SemanticServices) -> Self {
        self.semantic_services = Some(semantic_services);
        self
    }

    /// Attaches Milestone 05.3 persistent review and duplicate-relationship services.
    #[must_use]
    pub fn with_review_services(mut self, review_services: ReviewServices) -> Self {
        self.review_services = Some(review_services);
        self
    }

    /// Attaches Milestone 06 authentication, policy engine, approval, and audit services.
    #[must_use]
    pub fn with_security_services(mut self, security_services: SecurityServices) -> Self {
        self.security_services = Some(security_services);
        self
    }

    /// Attaches Milestone 07.1 durable Agent Runtime session, supervisor, and streaming services.
    #[must_use]
    pub fn with_agent_services(mut self, agent_services: AgentServices) -> Self {
        self.agent_services = Some(agent_services);
        self
    }

    /// Attaches an optional M07.2.1 validated character profile loaded at startup.
    #[must_use]
    pub fn with_personality_profile(
        mut self,
        personality_profile: Option<Arc<pallavi_domain::ValidatedCharacterProfile>>,
    ) -> Self {
        self.personality_profile = personality_profile;
        self
    }

    /// Loads and logs the startup character profile according to `PALLAVI_PERSONALITY_*` config.
    pub fn load_startup_personality(
        config: &pallavi_infrastructure::PersonalityConfig,
    ) -> Result<
        Option<Arc<pallavi_domain::ValidatedCharacterProfile>>,
        pallavi_infrastructure::PersonalityLoadError,
    > {
        let loaded =
            pallavi_infrastructure::load_startup_personality_profile(config)?.map(Arc::new);
        if let Some(ref validated) = loaded {
            tracing::info!(
                profile_id = %validated.profile.profile_id,
                profile_version = %validated.profile.profile_version,
                schema_version = validated.profile.schema_version,
                sha256_prefix = %validated.sha256_prefix(),
                "PALLAVI character profile loaded and verified"
            );
        } else {
            tracing::info!(
                personality_enabled = config.enabled,
                "PALLAVI character profile disabled; keeping M07.1 runtime behavior"
            );
        }
        Ok(loaded)
    }

    /// Returns the configured maximum document/content byte limit.
    pub fn max_document_bytes(&self) -> usize {
        self.memory_services
            .as_ref()
            .map_or(DEFAULT_MAX_DOCUMENT_BYTES, |s| s.max_document_bytes)
    }
}
