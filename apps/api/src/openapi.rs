use utoipa::OpenApi;

use crate::error::{ErrorDetail, ErrorResponse};
use crate::routes::health::{
    __path_health_live, __path_health_ready, DependencyHealthDto, LivenessResponse,
    ReadinessResponse,
};
use crate::routes::memories::{
    __path_archive_memory, __path_create_memory, __path_create_memory_version,
    __path_delete_memory, __path_get_memory, __path_get_memory_history, __path_ingest_memories,
    __path_ingestion_health, __path_list_memories, ArchiveMemoryHttpResponse,
    CreateMemoryHttpRequest, CreateMemoryHttpResponse, CreateMemoryVersionHttpRequest,
    CreateMemoryVersionHttpResponse, DeleteMemoryHttpResponse, IngestDocumentHttpRequest,
    IngestMemoriesHttpRequest, IngestMemoriesHttpResponse, IngestionHealthHttpResponse, MemoryDto,
    MemoryHistoryHttpResponse, MemoryListHttpResponse,
};
use crate::routes::semantic::{
    __path_analyze_memory, __path_assemble_context, __path_indexing_health,
    __path_reindex_memories, __path_search_memories, AnalysisClassificationSummaryHttpDto,
    AnalysisEvidenceHttpDto, AnalyzeMemoryHttpRequest, AnalyzeMemoryHttpResponse,
    AssembleContextHttpRequest, AssembleContextHttpResponse, DuplicateOverlapSuggestionHttpDto,
    EmbeddingHealthDto, ExcludedContextCandidateHttpDto, IndexingHealthHttpResponse,
    MemoryPairAnalysisHttpDto, OutboxStatsDto, PairRetrievalSignalsHttpDto,
    ReindexMemoriesHttpRequest, ReindexMemoriesHttpResponse, RerankHealthDto, SearchHitHttpDto,
    SearchMemoriesHttpRequest, SearchMemoriesHttpResponse, SelectedContextMemoryHttpDto,
    VectorIndexStatusDto,
};

/// `OpenAPI` 3.1 specification for the PALLAVI HTTP API.
#[derive(OpenApi)]
#[openapi(
    info(
        title = "PALLAVI Core API",
        version = "0.1.0",
        description = "PALLAVI Personal AI Agent infrastructure API — Milestones 01–05.2 Temporal Lifecycle, Duplicate/Conflict Analysis & Context Assembly",
        license(name = "MIT OR Apache-2.0")
    ),
    tags(
        (name = "health", description = "Liveness and dependency readiness probes"),
        (name = "memories", description = "Authoritative memory creation, ingestion, versioning, history, retrieval, and deletion"),
        (name = "ingestion", description = "AI extraction engine availability"),
        (name = "indexing", description = "Outbox indexing, reindexing, and embedding health")
    ),
    paths(
        health_live,
        health_ready,
        create_memory,
        create_memory_version,
        get_memory_history,
        archive_memory,
        ingest_memories,
        search_memories,
        assemble_context,
        analyze_memory,
        reindex_memories,
        get_memory,
        list_memories,
        delete_memory,
        ingestion_health,
        indexing_health,
    ),
    components(
        schemas(
            LivenessResponse,
            ReadinessResponse,
            DependencyHealthDto,
            MemoryDto,
            CreateMemoryHttpRequest,
            CreateMemoryHttpResponse,
            CreateMemoryVersionHttpRequest,
            CreateMemoryVersionHttpResponse,
            MemoryHistoryHttpResponse,
            ArchiveMemoryHttpResponse,
            IngestDocumentHttpRequest,
            IngestMemoriesHttpRequest,
            IngestMemoriesHttpResponse,
            SearchMemoriesHttpRequest,
            SearchHitHttpDto,
            SearchMemoriesHttpResponse,
            AssembleContextHttpRequest,
            SelectedContextMemoryHttpDto,
            ExcludedContextCandidateHttpDto,
            DuplicateOverlapSuggestionHttpDto,
            AssembleContextHttpResponse,
            AnalyzeMemoryHttpRequest,
            AnalyzeMemoryHttpResponse,
            MemoryPairAnalysisHttpDto,
            AnalysisClassificationSummaryHttpDto,
            PairRetrievalSignalsHttpDto,
            AnalysisEvidenceHttpDto,
            ReindexMemoriesHttpRequest,
            ReindexMemoriesHttpResponse,
            EmbeddingHealthDto,
            RerankHealthDto,
            VectorIndexStatusDto,
            OutboxStatsDto,
            IndexingHealthHttpResponse,
            MemoryListHttpResponse,
            DeleteMemoryHttpResponse,
            IngestionHealthHttpResponse,
            ErrorResponse,
            ErrorDetail
        )
    )
)]
pub struct ApiDoc;
