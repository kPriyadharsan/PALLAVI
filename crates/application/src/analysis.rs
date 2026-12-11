use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use pallavi_domain::{
    AnalysisClassificationSummary, DomainError, MemoryId, MemoryLifecycleStatus,
    MemoryPairAnalysis, MemoryRecord, MemoryType, PairRetrievalSignals, analyze_memory_pair,
    sort_pair_analyses,
};

use crate::error::ApplicationError;
use crate::ports::MemoryRepository;
use crate::retrieval::{SearchMemoriesInput, SearchMemoriesUseCase};

pub const DEFAULT_ANALYSIS_CANDIDATE_LIMIT: u32 = 10;
pub const MAX_ANALYSIS_CANDIDATE_LIMIT: u32 = 30;

/// Request input for read-only duplicate and potential-conflict analysis around a stored memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnalyzeMemoryInput {
    pub memory_id: MemoryId,
    pub candidate_limit: u32,
    pub include_historical: bool,
    pub enable_reranking: bool,
}

/// Read-only duplicate, conflict, and temporal comparison report for a stored memory.
#[derive(Debug, Clone, PartialEq)]
pub struct AnalyzeMemoryResult {
    pub memory_id: MemoryId,
    pub target_lifecycle_status: MemoryLifecycleStatus,
    pub target_lineage_id: MemoryId,
    pub target_version: i32,
    pub target_memory_type: MemoryType,
    pub include_historical: bool,
    pub candidate_limit: u32,
    pub retrieval_method: String,
    pub ranking_source: String,
    pub fallback_reason: Option<String>,
    pub rerank_model: Option<String>,
    pub rerank_model_revision: Option<String>,
    pub collection: String,
    pub latency_ms: u64,
    pub total_candidates_evaluated: usize,
    pub summary: AnalysisClassificationSummary,
    pub analysis: Vec<MemoryPairAnalysis>,
}

/// Orchestrates bounded candidate generation and conservative pair classification without modifying records.
pub struct AnalyzeMemoryUseCase {
    memory_repo: Arc<dyn MemoryRepository>,
    search: Arc<SearchMemoriesUseCase>,
}

impl AnalyzeMemoryUseCase {
    pub fn new(memory_repo: Arc<dyn MemoryRepository>, search: Arc<SearchMemoriesUseCase>) -> Self {
        Self {
            memory_repo,
            search,
        }
    }

    pub async fn execute(
        &self,
        input: AnalyzeMemoryInput,
    ) -> Result<AnalyzeMemoryResult, ApplicationError> {
        let started = Instant::now();
        let target = self
            .memory_repo
            .find_by_id(input.memory_id)
            .await?
            .ok_or_else(|| {
                ApplicationError::from(DomainError::NotFound {
                    entity: "memory",
                    id: input.memory_id.to_string(),
                })
            })?;

        let effective_limit = if input.candidate_limit == 0 {
            DEFAULT_ANALYSIS_CANDIDATE_LIMIT
        } else {
            input.candidate_limit.min(MAX_ANALYSIS_CANDIDATE_LIMIT)
        };

        // Fetch one extra slot so excluding target.id itself still leaves up to effective_limit candidates.
        let search_res = self
            .search
            .execute(SearchMemoriesInput {
                query: target.content.as_str().to_owned(),
                limit: effective_limit.saturating_add(1),
                memory_type: None,
                source: None,
                tags: Vec::new(),
                enable_reranking: Some(input.enable_reranking),
                include_historical: input.include_historical,
                as_of: None,
            })
            .await?;

        let candidates = self
            .collect_deduplicated_candidates(
                &target,
                search_res.results,
                effective_limit,
                input.include_historical,
            )
            .await?;

        let mut analyses: Vec<MemoryPairAnalysis> = candidates
            .into_iter()
            .map(|(candidate, signals)| analyze_memory_pair(&target, &candidate, signals))
            .collect();

        sort_pair_analyses(&mut analyses);
        let summary = AnalysisClassificationSummary::from_analyses(&analyses);
        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

        Ok(AnalyzeMemoryResult {
            memory_id: target.id,
            target_lifecycle_status: target.lifecycle_status,
            target_lineage_id: target.lineage_id,
            target_version: target.version,
            target_memory_type: target.memory_type,
            include_historical: input.include_historical,
            candidate_limit: effective_limit,
            retrieval_method: search_res.retrieval_method,
            ranking_source: search_res.ranking_source,
            fallback_reason: search_res.fallback_reason,
            rerank_model: search_res.rerank_model,
            rerank_model_revision: search_res.rerank_model_revision,
            collection: search_res.collection,
            latency_ms,
            total_candidates_evaluated: analyses.len(),
            summary,
            analysis: analyses,
        })
    }

    async fn collect_deduplicated_candidates(
        &self,
        target: &MemoryRecord,
        hits: Vec<crate::retrieval::RankedMemoryHit>,
        effective_limit: u32,
        include_historical: bool,
    ) -> Result<Vec<(MemoryRecord, PairRetrievalSignals)>, ApplicationError> {
        let mut seen = HashSet::new();
        seen.insert(target.id);

        let mut candidates: Vec<(MemoryRecord, PairRetrievalSignals)> =
            Vec::with_capacity(effective_limit as usize);

        if include_historical {
            let lineage_records = self
                .memory_repo
                .find_history_by_memory_id(target.id)
                .await?;
            for rec in lineage_records {
                if candidates.len() >= effective_limit as usize {
                    break;
                }
                if seen.insert(rec.id) {
                    candidates.push((
                        rec,
                        PairRetrievalSignals {
                            retrieved_via_historical_store: true,
                            ..Default::default()
                        },
                    ));
                }
            }
        }

        for hit in hits {
            if candidates.len() >= effective_limit as usize {
                break;
            }
            if !include_historical && !hit.memory.is_active() {
                continue;
            }
            if seen.insert(hit.memory.id) {
                candidates.push((
                    hit.memory,
                    PairRetrievalSignals {
                        rrf_score: Some(hit.rrf_score),
                        dense_score: hit.dense_score,
                        sparse_score: hit.sparse_score,
                        rerank_score: hit.rerank_score,
                        retrieved_via_historical_store: hit.historical
                            && hit.dense_score.is_none()
                            && hit.sparse_score.is_none(),
                    },
                ));
            }
        }

        Ok(candidates)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use async_trait::async_trait;
    use pallavi_domain::{
        MemoryComparisonClassification, NewMemoryRecord, NewVersionInput, TemporalRelationship,
    };
    use serde_json::json;

    use super::*;
    use crate::ports::{
        EmbeddingBatchResult, EmbeddingHealth, EmbeddingInput, EmbeddingProvider,
        HistoricalSearchQuery, ListMemoriesQuery, MemoryPage, RerankCandidate, RerankHealth,
        RerankOutput, RerankProvider, RerankResult, VectorCollectionSpec, VectorCollectionStatus,
        VectorDistanceMetric, VectorFilter, VectorSearchHit, VectorSearchQuery, VectorStore,
        VectorUpsertPoint,
    };

    struct StubMemoryRepo {
        records: Mutex<Vec<MemoryRecord>>,
    }

    impl StubMemoryRepo {
        fn with_records(records: Vec<MemoryRecord>) -> Self {
            Self {
                records: Mutex::new(records),
            }
        }
    }

    #[async_trait]
    impl MemoryRepository for StubMemoryRepo {
        async fn insert(&self, memory: &MemoryRecord) -> Result<(), ApplicationError> {
            self.records.lock().unwrap().push(memory.clone());
            Ok(())
        }

        async fn find_by_id(&self, id: MemoryId) -> Result<Option<MemoryRecord>, ApplicationError> {
            Ok(self
                .records
                .lock()
                .unwrap()
                .iter()
                .find(|r| r.id == id)
                .cloned())
        }

        async fn find_by_ids(
            &self,
            ids: &[MemoryId],
        ) -> Result<Vec<MemoryRecord>, ApplicationError> {
            let guard = self.records.lock().unwrap();
            let map: HashMap<MemoryId, MemoryRecord> =
                guard.iter().cloned().map(|r| (r.id, r)).collect();
            Ok(ids.iter().filter_map(|id| map.get(id).cloned()).collect())
        }

        async fn list_recent(
            &self,
            _memory_type: Option<MemoryType>,
            limit: u32,
            _offset: u32,
        ) -> Result<Vec<MemoryRecord>, ApplicationError> {
            Ok(self
                .records
                .lock()
                .unwrap()
                .iter()
                .take(limit as usize)
                .cloned()
                .collect())
        }

        async fn list_page(
            &self,
            query: ListMemoriesQuery,
        ) -> Result<MemoryPage, ApplicationError> {
            let items: Vec<MemoryRecord> = self
                .records
                .lock()
                .unwrap()
                .iter()
                .take(query.limit as usize)
                .cloned()
                .collect();
            let total = items.len() as u64;
            Ok(MemoryPage {
                items,
                total,
                limit: query.limit,
                offset: query.offset,
            })
        }

        async fn find_history_by_memory_id(
            &self,
            id: MemoryId,
        ) -> Result<Vec<MemoryRecord>, ApplicationError> {
            let guard = self.records.lock().unwrap();
            let Some(target) = guard.iter().find(|r| r.id == id) else {
                return Ok(Vec::new());
            };
            let lineage = target.lineage_id;
            let mut out: Vec<MemoryRecord> = guard
                .iter()
                .filter(|r| r.lineage_id == lineage)
                .cloned()
                .collect();
            out.sort_by_key(|r| r.version);
            Ok(out)
        }

        async fn search_historical(
            &self,
            query: &HistoricalSearchQuery,
        ) -> Result<Vec<MemoryRecord>, ApplicationError> {
            Ok(self
                .records
                .lock()
                .unwrap()
                .iter()
                .filter(|r| !r.is_active())
                .take(query.limit as usize)
                .cloned()
                .collect())
        }

        async fn delete(&self, id: MemoryId) -> Result<bool, ApplicationError> {
            let mut guard = self.records.lock().unwrap();
            let before = guard.len();
            guard.retain(|r| r.id != id);
            Ok(guard.len() < before)
        }
    }

    struct StubEmbeddingProvider;

    #[async_trait]
    impl EmbeddingProvider for StubEmbeddingProvider {
        async fn health(&self) -> EmbeddingHealth {
            EmbeddingHealth {
                configured: true,
                available: true,
                status: "ready".to_owned(),
                provider: Some("mock".to_owned()),
                model: "BAAI/bge-m3".to_owned(),
                device: "cpu".to_owned(),
                dimension: 4,
                model_path: None,
                detail: "stub".to_owned(),
            }
        }

        async fn embed_batch(
            &self,
            inputs: Vec<EmbeddingInput>,
        ) -> Result<EmbeddingBatchResult, ApplicationError> {
            Ok(EmbeddingBatchResult {
                model: "BAAI/bge-m3".to_owned(),
                dimension: 4,
                embeddings: inputs
                    .into_iter()
                    .map(|i| crate::ports::DenseSparseEmbedding {
                        id: i.id,
                        dense: vec![0.5, 0.5, 0.5, 0.5],
                        sparse: Some(crate::ports::SparseVectorData {
                            indices: vec![1, 2],
                            values: vec![0.8, 0.4],
                        }),
                    })
                    .collect(),
            })
        }
    }

    struct StubVectorStore {
        hits: Vec<VectorSearchHit>,
    }

    #[async_trait]
    impl VectorStore for StubVectorStore {
        async fn collection_status(
            &self,
            name: &str,
        ) -> Result<VectorCollectionStatus, ApplicationError> {
            Ok(VectorCollectionStatus {
                collection_name: name.to_owned(),
                exists: true,
                points_count: Some(self.hits.len() as u64),
                detail: "ok".to_owned(),
            })
        }

        async fn ensure_collection(
            &self,
            _spec: &VectorCollectionSpec,
        ) -> Result<bool, ApplicationError> {
            Ok(true)
        }

        async fn upsert_points(
            &self,
            _collection_name: &str,
            _points: Vec<VectorUpsertPoint>,
        ) -> Result<(), ApplicationError> {
            Ok(())
        }

        async fn search(
            &self,
            query: VectorSearchQuery,
        ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
            Ok(self
                .hits
                .iter()
                .take(usize::try_from(query.limit).unwrap_or(10))
                .cloned()
                .collect())
        }

        async fn delete_by_memory_id(
            &self,
            _collection_name: &str,
            _memory_id: MemoryId,
        ) -> Result<(), ApplicationError> {
            Ok(())
        }

        async fn search_dense(
            &self,
            _collection_name: &str,
            _dense_vector: Vec<f32>,
            limit: u64,
            _filter: Option<&VectorFilter>,
            _score_threshold: Option<f32>,
        ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
            Ok(self
                .hits
                .iter()
                .take(usize::try_from(limit).unwrap_or(10))
                .cloned()
                .collect())
        }

        async fn search_sparse(
            &self,
            _collection_name: &str,
            _sparse: crate::ports::SparseVectorData,
            limit: u64,
            _filter: Option<&VectorFilter>,
            _score_threshold: Option<f32>,
        ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
            Ok(self
                .hits
                .iter()
                .take(usize::try_from(limit).unwrap_or(10))
                .cloned()
                .collect())
        }
    }

    struct FailingReranker;

    #[async_trait]
    impl RerankProvider for FailingReranker {
        async fn health(&self) -> RerankHealth {
            RerankHealth {
                configured: true,
                available: false,
                status: "unavailable".to_owned(),
                provider: Some("mock".to_owned()),
                model: "BAAI/bge-reranker-v2-m3".to_owned(),
                model_revision: None,
                device: "cpu".to_owned(),
                model_path: None,
                residency_policy: "single".to_owned(),
                detail: "simulated failure".to_owned(),
            }
        }

        async fn rerank(
            &self,
            _query: &str,
            _candidates: Vec<RerankCandidate>,
            _top_n: usize,
        ) -> Result<Vec<RerankResult>, ApplicationError> {
            Err(ApplicationError::ExternalService(
                "simulated reranker failure".to_owned(),
            ))
        }

        async fn rerank_with_metadata(
            &self,
            _query: &str,
            _candidates: Vec<RerankCandidate>,
            _top_n: usize,
        ) -> Result<RerankOutput, ApplicationError> {
            Err(ApplicationError::ExternalService(
                "simulated reranker failure".to_owned(),
            ))
        }
    }

    fn make_mem(content: &str, memory_type: MemoryType) -> MemoryRecord {
        MemoryRecord::new(NewMemoryRecord {
            memory_type,
            content: content.to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.8,
            confidence: 0.9,
            metadata: json!({}),
        })
        .unwrap()
    }

    fn spec() -> VectorCollectionSpec {
        VectorCollectionSpec {
            collection_name: "pallavi_memories_test".to_owned(),
            dense_vector_name: "dense".to_owned(),
            dense_dimension: 4,
            distance: VectorDistanceMetric::Cosine,
            sparse_vector_name: "sparse".to_owned(),
            on_disk_payload: true,
            sparse_use_idf: false,
        }
    }

    fn build_versioned_analysis_fixture() -> (
        Arc<StubMemoryRepo>,
        AnalyzeMemoryUseCase,
        MemoryRecord,
        MemoryRecord,
        MemoryRecord,
    ) {
        let mut target_v1 = make_mem(
            "I prefer Python for backend development.",
            MemoryType::Preference,
        );
        let target_v2 = target_v1
            .supersede_with_new_version(NewVersionInput {
                memory_type: None,
                content: "I now prefer Rust for backend development.".to_owned(),
                source: "manual".to_owned(),
                source_id: None,
                importance: None,
                confidence: None,
                metadata: json!({}),
                valid_from: None,
                valid_until: None,
                old_valid_until: None,
                supersession_reason: Some("shifted".to_owned()),
            })
            .unwrap();
        let dup_mem = make_mem(
            "  i now prefer rust for backend development ",
            MemoryType::Preference,
        );
        let mut archived_mem = make_mem("User lives in City A.", MemoryType::Fact);
        archived_mem.archive().unwrap();
        let deleted_id = MemoryId::new();

        let repo = Arc::new(StubMemoryRepo::with_records(vec![
            target_v1.clone(),
            target_v2.clone(),
            dup_mem.clone(),
            archived_mem.clone(),
        ]));
        let vector_store = Arc::new(StubVectorStore {
            hits: vec![
                VectorSearchHit {
                    memory_id: target_v2.id,
                    score: 0.99,
                },
                VectorSearchHit {
                    memory_id: dup_mem.id,
                    score: 0.96,
                },
                VectorSearchHit {
                    memory_id: dup_mem.id,
                    score: 0.95,
                },
                VectorSearchHit {
                    memory_id: deleted_id,
                    score: 0.90,
                },
                VectorSearchHit {
                    memory_id: archived_mem.id,
                    score: 0.65,
                },
            ],
        });
        let search = Arc::new(SearchMemoriesUseCase::new(
            Arc::new(StubEmbeddingProvider),
            vector_store,
            repo.clone(),
            spec(),
            60,
        ));
        let use_case = AnalyzeMemoryUseCase::new(repo.clone(), search);
        (repo, use_case, target_v1, target_v2, dup_mem)
    }

    #[tokio::test]
    async fn excludes_self_deduplicates_candidates_enforces_limit_and_handles_missing_historical() {
        let (repo, use_case, target_v1, target_v2, dup_mem) = build_versioned_analysis_fixture();

        // With include_historical = false: archived & superseded records excluded; self & deleted excluded.
        let active_only = use_case
            .execute(AnalyzeMemoryInput {
                memory_id: target_v2.id,
                candidate_limit: 5,
                include_historical: false,
                enable_reranking: false,
            })
            .await
            .unwrap();
        assert_eq!(active_only.total_candidates_evaluated, 1);
        assert_eq!(active_only.analysis[0].candidate_memory_id, dup_mem.id);
        assert_eq!(
            active_only.analysis[0].classification,
            MemoryComparisonClassification::ExactDuplicate
        );

        // With include_historical = true: lineage target_v1 + archived_mem included without mutating anything!
        let with_history = use_case
            .execute(AnalyzeMemoryInput {
                memory_id: target_v2.id,
                candidate_limit: 10,
                include_historical: true,
                enable_reranking: false,
            })
            .await
            .unwrap();
        assert_eq!(with_history.total_candidates_evaluated, 3);
        let hist_item = with_history
            .analysis
            .iter()
            .find(|a| a.candidate_memory_id == target_v1.id)
            .expect("lineage v1 present");
        assert_eq!(
            hist_item.temporal_relationship,
            TemporalRelationship::LineageSuperseded
        );
        assert_eq!(
            hist_item.classification,
            MemoryComparisonClassification::HistoricalChange
        );
        // Verify all original records remain intact and unmodified.
        assert_eq!(
            repo.find_by_id(target_v2.id)
                .await
                .unwrap()
                .unwrap()
                .lifecycle_status,
            MemoryLifecycleStatus::Active
        );
    }

    #[tokio::test]
    async fn enforces_candidate_limit_and_falls_back_cleanly_when_reranker_fails() {
        let target = make_mem("User currently lives in Berlin.", MemoryType::Fact);
        let c1 = make_mem("User lives in Munich.", MemoryType::Fact);
        let c2 = make_mem("User lives in Paris.", MemoryType::Fact);
        let c3 = make_mem("User lives in Tokyo.", MemoryType::Fact);
        let repo = Arc::new(StubMemoryRepo::with_records(vec![
            target.clone(),
            c1.clone(),
            c2.clone(),
            c3.clone(),
        ]));
        let vector_store = Arc::new(StubVectorStore {
            hits: vec![
                VectorSearchHit {
                    memory_id: c1.id,
                    score: 0.90,
                },
                VectorSearchHit {
                    memory_id: c2.id,
                    score: 0.85,
                },
                VectorSearchHit {
                    memory_id: c3.id,
                    score: 0.80,
                },
            ],
        });

        let search = Arc::new(
            SearchMemoriesUseCase::new(
                Arc::new(StubEmbeddingProvider),
                vector_store,
                repo.clone(),
                spec(),
                60,
            )
            .with_reranker(Arc::new(FailingReranker), true, 10),
        );
        let use_case = AnalyzeMemoryUseCase::new(repo, search);
        let res = use_case
            .execute(AnalyzeMemoryInput {
                memory_id: target.id,
                candidate_limit: 2,
                include_historical: false,
                enable_reranking: true,
            })
            .await
            .unwrap();
        assert_eq!(res.candidate_limit, 2);
        assert_eq!(res.analysis.len(), 2);
        assert_eq!(res.ranking_source, "hybrid_rrf_fallback");
        assert!(res.fallback_reason.is_some());
    }
}
