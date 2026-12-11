use utoipa::OpenApi;

use crate::error::{ErrorDetail, ErrorResponse};
use crate::routes::health::{
    __path_health_live, __path_health_ready, DependencyHealthDto, LivenessResponse,
    ReadinessResponse,
};
use crate::routes::memories::{
    __path_create_memory, __path_delete_memory, __path_get_memory, __path_ingest_memories,
    __path_ingestion_health, __path_list_memories, CreateMemoryHttpRequest,
    CreateMemoryHttpResponse, DeleteMemoryHttpResponse, IngestDocumentHttpRequest,
    IngestMemoriesHttpRequest, IngestMemoriesHttpResponse, IngestionHealthHttpResponse, MemoryDto,
    MemoryListHttpResponse,
};
use crate::routes::semantic::{
    __path_indexing_health, __path_reindex_memories, __path_search_memories, EmbeddingHealthDto,
    IndexingHealthHttpResponse, OutboxStatsDto, ReindexMemoriesHttpRequest,
    ReindexMemoriesHttpResponse, SearchHitHttpDto, SearchMemoriesHttpRequest,
    SearchMemoriesHttpResponse, VectorIndexStatusDto,
};

/// `OpenAPI` 3.1 specification for the PALLAVI HTTP API.
#[derive(OpenApi)]
#[openapi(
    info(
        title = "PALLAVI Core API",
        version = "0.1.0",
        description = "PALLAVI Personal AI Agent infrastructure API — Milestones 01–03 Semantic Memory",
        license(name = "MIT OR Apache-2.0")
    ),
    tags(
        (name = "health", description = "Liveness and dependency readiness probes"),
        (name = "memories", description = "Authoritative memory creation, ingestion, retrieval, and deletion"),
        (name = "ingestion", description = "AI extraction engine availability"),
        (name = "indexing", description = "Outbox indexing, reindexing, and embedding health")
    ),
    paths(
        health_live,
        health_ready,
        create_memory,
        ingest_memories,
        search_memories,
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
            IngestDocumentHttpRequest,
            IngestMemoriesHttpRequest,
            IngestMemoriesHttpResponse,
            SearchMemoriesHttpRequest,
            SearchHitHttpDto,
            SearchMemoriesHttpResponse,
            ReindexMemoriesHttpRequest,
            ReindexMemoriesHttpResponse,
            EmbeddingHealthDto,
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
