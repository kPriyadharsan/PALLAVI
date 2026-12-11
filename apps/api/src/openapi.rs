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

/// `OpenAPI` 3.1 specification for the SALLAVI HTTP API.
#[derive(OpenApi)]
#[openapi(
    info(
        title = "SALLAVI Core API",
        version = "0.1.0",
        description = "SALLAVI Personal AI Agent infrastructure API — Milestone 02 Memory Ingestion",
        license(name = "MIT OR Apache-2.0")
    ),
    tags(
        (name = "health", description = "Liveness and dependency readiness probes"),
        (name = "memories", description = "Authoritative memory creation, ingestion, retrieval, and deletion"),
        (name = "ingestion", description = "AI extraction engine availability")
    ),
    paths(
        health_live,
        health_ready,
        create_memory,
        ingest_memories,
        get_memory,
        list_memories,
        delete_memory,
        ingestion_health,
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
            MemoryListHttpResponse,
            DeleteMemoryHttpResponse,
            IngestionHealthHttpResponse,
            ErrorResponse,
            ErrorDetail
        )
    )
)]
pub struct ApiDoc;
