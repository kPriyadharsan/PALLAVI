use std::sync::Arc;

use anyhow::Context;
use pallavi_application::{
    AgentContextCompiler, AgentRuntimeSupervisor, AgentSessionManager, ArchiveMemoryUseCase,
    AssembleContextUseCase, CheckReadinessUseCase, ContextAssemblyPolicy,
    CreateManualMemoryUseCase, CreateMemoryVersionUseCase, DeleteMemoryUseCase, DependencyProbe,
    EnsureVectorCollectionUseCase, GetIndexingHealthUseCase, GetIngestionHealthUseCase,
    GetMemoryHistoryUseCase, GetMemoryUseCase, IngestMemoryUseCase, ListMemoriesUseCase,
    ProcessOutboxBatchUseCase, ReindexMemoriesUseCase, RescanReviewsUseCase,
    ReviewManagementUseCase, SearchMemoriesUseCase, SecurityGovernanceUseCase, build_token_counter,
};
use pallavi_infrastructure::{
    AppConfig, GeminiModelProvider, HttpAiWorkerClient, PgAgentRuntimeStore, PgHealthProbe,
    PgIdempotencyStore, PgMemoryRepository, PgMemoryReviewStore, PgOutboxRepository,
    PgSecurityStore, PgTransactionalMemoryStore, QdrantHealthProbe, QdrantVectorStore,
    connect_pool, connect_pool_lazy, init_tracing, run_migrations,
};
use tokio::net::TcpListener;

use pallavi_api::build_router;
use pallavi_api::state::{
    AgentServices, AppState, MemoryServices, ReviewServices, SecurityServices, SemanticServices,
};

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
    let outbox_repo = Arc::new(PgOutboxRepository::new(pg_pool.clone()));
    let (app_state, agent_supervisor) = build_app_state(
        &config,
        pg_pool,
        &qdrant_store,
        ai_worker.clone(),
        memory_repo.clone(),
        outbox_repo.clone(),
    )
    .context("failed building PALLAVI application state")?;

    let recovery_report = agent_supervisor
        .recover_on_startup()
        .await
        .context("failed recovering PALLAVI agent runtime state on startup")?;
    tracing::info!(
        marked_interrupted = recovery_report.marked_interrupted,
        requeued_runs = recovery_report.requeued_runs,
        "agent runtime startup recovery finished"
    );

    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let outbox_worker_handle = config.indexing.outbox_worker_enabled.then(|| {
        spawn_outbox_worker(
            outbox_repo,
            memory_repo,
            ai_worker,
            qdrant_store,
            config.qdrant.collection_spec.clone(),
            &config.indexing,
            shutdown_rx,
        )
    });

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

    let _ = shutdown_tx.send(true);
    agent_supervisor.shutdown();
    if let Some(handle) = outbox_worker_handle {
        let _ = handle.await;
    }

    tracing::info!("PALLAVI API shutdown complete");
    Ok(())
}

fn build_app_state(
    config: &AppConfig,
    pg_pool: pallavi_infrastructure::PgPool,
    qdrant_store: &Arc<QdrantVectorStore>,
    ai_worker: Arc<HttpAiWorkerClient>,
    memory_repo: Arc<PgMemoryRepository>,
    outbox_repo: Arc<PgOutboxRepository>,
) -> anyhow::Result<(AppState, Arc<AgentRuntimeSupervisor>)> {
    let personality_profile = AppState::load_startup_personality(&config.personality)
        .context("failed loading PALLAVI character profile on startup")?;
    let transactional_store = Arc::new(PgTransactionalMemoryStore::new(pg_pool.clone()));
    let idempotency_store = Arc::new(PgIdempotencyStore::new(pg_pool.clone()));
    let review_store = Arc::new(PgMemoryReviewStore::new(pg_pool.clone()));

    let memory_services = MemoryServices {
        create_manual: Arc::new(CreateManualMemoryUseCase::new(transactional_store.clone())),
        create_version: Arc::new(CreateMemoryVersionUseCase::new(transactional_store.clone())),
        ingest: Arc::new(IngestMemoryUseCase::new(
            ai_worker.clone(),
            transactional_store.clone(),
            config.ingestion.max_document_bytes,
        )),
        get: Arc::new(GetMemoryUseCase::new(memory_repo.clone())),
        get_history: Arc::new(GetMemoryHistoryUseCase::new(memory_repo.clone())),
        list: Arc::new(ListMemoriesUseCase::new(memory_repo.clone())),
        archive: Arc::new(ArchiveMemoryUseCase::new(transactional_store.clone())),
        delete: Arc::new(DeleteMemoryUseCase::new(
            memory_repo.clone(),
            transactional_store,
        )),
        ingestion_health: Arc::new(GetIngestionHealthUseCase::new(ai_worker.clone())),
        idempotency: Some(idempotency_store.clone()),
        max_document_bytes: config.ingestion.max_document_bytes,
    };

    let semantic_services = build_semantic_services(
        config,
        qdrant_store,
        ai_worker,
        memory_repo.clone(),
        outbox_repo,
    );
    let review_manager = Arc::new(ReviewManagementUseCase::new(
        memory_repo,
        review_store.clone(),
    ));
    let review_services = ReviewServices {
        manager: review_manager.clone(),
        rescan: Arc::new(RescanReviewsUseCase::new(
            review_store,
            review_manager,
            semantic_services.analyze.clone(),
        )),
        idempotency: Some(idempotency_store.clone()),
    };

    let security_services = build_security_services(config, pg_pool.clone());
    let (agent_services, agent_supervisor) = build_agent_services(
        config,
        pg_pool.clone(),
        semantic_services.context.clone(),
        security_services.repo.clone(),
        idempotency_store,
    )?;

    let probes: Vec<Arc<dyn DependencyProbe>> = vec![
        Arc::new(PgHealthProbe::new(pg_pool, config.database.connect_timeout)),
        Arc::new(QdrantHealthProbe::new(qdrant_store.as_ref().clone())),
    ];
    let readiness_use_case = Arc::new(CheckReadinessUseCase::new(probes));
    let state = AppState::with_memory_services(readiness_use_case, memory_services)
        .with_semantic_services(semantic_services)
        .with_review_services(review_services)
        .with_security_services(security_services)
        .with_agent_services(agent_services)
        .with_personality_profile(personality_profile);
    Ok((state, agent_supervisor))
}

fn build_semantic_services(
    config: &AppConfig,
    qdrant_store: &Arc<QdrantVectorStore>,
    ai_worker: Arc<HttpAiWorkerClient>,
    memory_repo: Arc<PgMemoryRepository>,
    outbox_repo: Arc<PgOutboxRepository>,
) -> SemanticServices {
    let search_use_case = Arc::new(
        SearchMemoriesUseCase::new(
            ai_worker.clone(),
            qdrant_store.clone(),
            memory_repo.clone(),
            config.qdrant.collection_spec.clone(),
            config.indexing.rrf_k,
        )
        .with_reranker(
            ai_worker.clone(),
            config.rerank.enabled,
            config.rerank.candidate_limit,
        ),
    );
    let token_counter = build_token_counter(config.context.target_tokenizer.as_deref());
    let context_policy = build_context_policy(&config.context);
    let analyze_use_case = Arc::new(pallavi_application::AnalyzeMemoryUseCase::new(
        memory_repo.clone(),
        search_use_case.clone(),
    ));
    SemanticServices {
        search: search_use_case.clone(),
        context: Arc::new(AssembleContextUseCase::new(
            search_use_case,
            token_counter,
            context_policy,
            config.indexing.rrf_k,
        )),
        analyze: analyze_use_case,
        reindex: Arc::new(
            ReindexMemoriesUseCase::new(
                memory_repo,
                outbox_repo.clone(),
                ai_worker.clone(),
                qdrant_store.clone(),
                config.qdrant.collection_spec.clone(),
                config.indexing.outbox_batch_size,
            )
            .with_embedding_batch_size(config.indexing.embedding_batch_size),
        ),
        indexing_health: Arc::new(
            GetIndexingHealthUseCase::new(
                ai_worker.clone(),
                qdrant_store.clone(),
                outbox_repo,
                config.qdrant.collection_spec.collection_name.clone(),
            )
            .with_reranker(ai_worker),
        ),
    }
}

fn build_agent_services(
    config: &AppConfig,
    pg_pool: pallavi_infrastructure::PgPool,
    context_use_case: Arc<AssembleContextUseCase>,
    security_repo: Arc<dyn pallavi_application::SecurityRepository>,
    idempotency_store: Arc<PgIdempotencyStore>,
) -> anyhow::Result<(AgentServices, Arc<AgentRuntimeSupervisor>)> {
    let agent_store = Arc::new(PgAgentRuntimeStore::new(pg_pool));
    let gemini_provider = Arc::new(
        GeminiModelProvider::from_config(&config.llm.to_gemini_config())
            .map_err(|err| anyhow::anyhow!("failed initializing Gemini model provider: {err}"))?,
    );
    let agent_settings = config.agent_runtime.to_runtime_settings(&config.llm);
    let context_compiler = Arc::new(AgentContextCompiler::new(
        Some(context_use_case),
        agent_settings.clone(),
    ));
    let agent_session_manager = Arc::new(AgentSessionManager::new(
        agent_store.clone(),
        Some(security_repo.clone()),
        agent_settings.default_agent_key.clone(),
    ));
    let agent_supervisor = AgentRuntimeSupervisor::new(
        agent_store,
        gemini_provider.clone(),
        context_compiler,
        Some(security_repo),
        agent_settings,
    );
    let agent_services = AgentServices {
        session_manager: agent_session_manager,
        supervisor: agent_supervisor.clone(),
        model_provider: gemini_provider,
        idempotency: Some(idempotency_store),
        sse_heartbeat_interval: config.agent_runtime.sse_heartbeat_interval,
    };
    Ok((agent_services, agent_supervisor))
}

fn build_security_services(
    config: &AppConfig,
    pg_pool: pallavi_infrastructure::PgPool,
) -> SecurityServices {
    let security_store = Arc::new(PgSecurityStore::new(pg_pool));
    SecurityServices {
        use_case: Arc::new(SecurityGovernanceUseCase::new(
            security_store.clone(),
            Some(security_store.clone()),
            config.auth.token_ttl,
            config.auth.approval_ttl,
        )),
        repo: security_store,
        auth_enabled: config.auth.enabled,
    }
}

fn build_context_policy(ctx: &pallavi_infrastructure::ContextConfig) -> ContextAssemblyPolicy {
    ContextAssemblyPolicy {
        default_max_memories: ctx.default_max_memories,
        default_token_budget: ctx.default_token_budget,
        reserved_system_tokens: ctx.reserved_system_tokens,
        reserved_query_tokens: ctx.reserved_query_tokens,
        recency_half_life_days: ctx.recency_half_life_days,
        weight_relevance: ctx.weight_relevance,
        weight_importance: ctx.weight_importance,
        weight_recency: ctx.weight_recency,
        weight_confidence: ctx.weight_confidence,
    }
}

fn spawn_outbox_worker(
    outbox_repo: Arc<PgOutboxRepository>,
    memory_repo: Arc<PgMemoryRepository>,
    ai_worker: Arc<HttpAiWorkerClient>,
    qdrant_store: Arc<QdrantVectorStore>,
    collection_spec: pallavi_application::VectorCollectionSpec,
    indexing: &pallavi_infrastructure::IndexingConfig,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    let worker_id = format!("pallavi-api-outbox-{}", uuid::Uuid::new_v4());
    let processor = ProcessOutboxBatchUseCase::new(
        outbox_repo,
        memory_repo,
        ai_worker,
        qdrant_store,
        collection_spec,
        worker_id,
        indexing.outbox_lease_duration,
        indexing.outbox_batch_size,
    );
    let poll_interval = indexing.outbox_poll_interval;

    tokio::spawn(async move {
        loop {
            tokio::select! {
                () = tokio::time::sleep(poll_interval) => {}
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
            }
            if *shutdown_rx.borrow() {
                break;
            }
            match processor.process_once().await {
                Ok(report) if report.claimed > 0 => {
                    tracing::info!(
                        claimed = report.claimed,
                        indexed = report.indexed,
                        deleted = report.deleted,
                        skipped_deleted = report.skipped_deleted,
                        failed = report.failed,
                        "processed outbox indexing batch"
                    );
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(error = %err, "outbox indexing batch failed");
                }
            }
        }
    })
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
