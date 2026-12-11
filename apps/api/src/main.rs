use std::sync::Arc;

use anyhow::Context;
use pallavi_application::{
    CheckReadinessUseCase, CreateManualMemoryUseCase, DeleteMemoryUseCase, DependencyProbe,
    EnsureVectorCollectionUseCase, GetIngestionHealthUseCase, GetMemoryUseCase,
    IngestMemoryUseCase, ListMemoriesUseCase,
};
use pallavi_infrastructure::{
    AppConfig, HttpAiWorkerClient, PgHealthProbe, PgIdempotencyStore, PgMemoryRepository,
    PgTransactionalMemoryStore, QdrantHealthProbe, QdrantVectorStore, connect_pool,
    connect_pool_lazy, init_tracing, run_migrations,
};
use tokio::net::TcpListener;

use pallavi_api::build_router;
use pallavi_api::state::{AppState, MemoryServices};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let config = AppConfig::from_env().context("failed loading PALLAVI configuration")?;
    init_tracing(config.log_format);

    tracing::info!(
        environment = ?config.environment,
        host = %config.server.host,
        port = config.server.port,
        "starting PALLAVI API server"
    );

    let pg_pool = if config.database.run_migrations_on_startup {
        let pool = connect_pool(&config.database)
            .await
            .context("PostgreSQL connection required for startup migrations")?;
        run_migrations(&pool)
            .await
            .context("failed executing PostgreSQL migrations on startup")?;
        tracing::info!("PostgreSQL migrations verified");
        pool
    } else {
        connect_pool_lazy(&config.database).context("failed initializing lazy PostgreSQL pool")?
    };

    let qdrant_store = Arc::new(
        QdrantVectorStore::from_config(&config.qdrant)
            .context("failed initializing Qdrant client")?,
    );

    if config.qdrant.init_collection_on_startup {
        let ensure_collection = EnsureVectorCollectionUseCase::new(qdrant_store.clone());
        let created = ensure_collection
            .execute(&config.qdrant.collection_spec)
            .await
            .context("failed initializing Qdrant collection on startup")?;
        tracing::info!(
            collection = %config.qdrant.collection_spec.collection_name,
            created,
            "Qdrant hybrid vector collection verified"
        );
    }

    let ai_worker = Arc::new(
        HttpAiWorkerClient::from_config(&config.ai_worker)
            .context("failed initializing AI worker HTTP client")?,
    );
    let memory_repo = Arc::new(PgMemoryRepository::new(pg_pool.clone()));
    let transactional_store = Arc::new(PgTransactionalMemoryStore::new(pg_pool.clone()));
    let idempotency_store = Arc::new(PgIdempotencyStore::new(pg_pool.clone()));

    let memory_services = MemoryServices {
        create_manual: Arc::new(CreateManualMemoryUseCase::new(transactional_store.clone())),
        ingest: Arc::new(IngestMemoryUseCase::new(
            ai_worker.clone(),
            transactional_store.clone(),
            config.ingestion.max_document_bytes,
        )),
        get: Arc::new(GetMemoryUseCase::new(memory_repo.clone())),
        list: Arc::new(ListMemoriesUseCase::new(memory_repo.clone())),
        delete: Arc::new(DeleteMemoryUseCase::new(memory_repo, transactional_store)),
        ingestion_health: Arc::new(GetIngestionHealthUseCase::new(ai_worker)),
        idempotency: Some(idempotency_store),
        max_document_bytes: config.ingestion.max_document_bytes,
    };

    let probes: Vec<Arc<dyn DependencyProbe>> = vec![
        Arc::new(PgHealthProbe::new(pg_pool, config.database.connect_timeout)),
        Arc::new(QdrantHealthProbe::new((*qdrant_store).clone())),
    ];
    let readiness_use_case = Arc::new(CheckReadinessUseCase::new(probes));
    let app_state = AppState::with_memory_services(readiness_use_case, memory_services);

    let router = build_router(app_state, &config.cors, config.server.request_timeout)
        .context("failed building Axum HTTP router")?;

    let bind_addr = config
        .server
        .socket_addr()
        .context("invalid API bind address")?;
    let listener = TcpListener::bind(bind_addr)
        .await
        .with_context(|| format!("failed binding TCP listener to {bind_addr}"))?;

    tracing::info!(
        address = %bind_addr,
        swagger_ui = "/swagger-ui",
        openapi_json = "/api/v1/openapi.json",
        "PALLAVI API listening"
    );

    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server terminated with error")?;

    tracing::info!("PALLAVI API shutdown complete");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            tracing::error!(error = %err, "failed installing Ctrl+C signal handler");
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut stream) => {
                stream.recv().await;
            }
            Err(err) => {
                tracing::error!(error = %err, "failed installing SIGTERM signal handler");
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => tracing::info!("received Ctrl+C shutdown signal"),
        () = terminate => tracing::info!("received SIGTERM shutdown signal"),
    }
}
