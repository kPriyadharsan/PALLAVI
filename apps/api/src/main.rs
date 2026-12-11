use std::sync::Arc;

use anyhow::Context;
use sallavi_application::{CheckReadinessUseCase, DependencyProbe, EnsureVectorCollectionUseCase};
use sallavi_infrastructure::{
    AppConfig, PgHealthProbe, QdrantHealthProbe, QdrantVectorStore, connect_pool,
    connect_pool_lazy, init_tracing, run_migrations,
};
use tokio::net::TcpListener;

use sallavi_api::build_router;
use sallavi_api::state::AppState;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let config = AppConfig::from_env().context("failed loading SALLAVI configuration")?;
    init_tracing(config.log_format);

    tracing::info!(
        environment = ?config.environment,
        host = %config.server.host,
        port = config.server.port,
        "starting SALLAVI API server"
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

    let probes: Vec<Arc<dyn DependencyProbe>> = vec![
        Arc::new(PgHealthProbe::new(pg_pool, config.database.connect_timeout)),
        Arc::new(QdrantHealthProbe::new((*qdrant_store).clone())),
    ];
    let readiness_use_case = Arc::new(CheckReadinessUseCase::new(probes));
    let app_state = AppState::new(readiness_use_case);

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
        "SALLAVI API listening"
    );

    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server terminated with error")?;

    tracing::info!("SALLAVI API shutdown complete");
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
