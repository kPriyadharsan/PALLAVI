use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use pallavi_domain::{DomainError, MemoryId, MemoryRecord, MemoryType};
use serde::{Deserialize, Serialize};

use crate::error::ApplicationError;
use crate::ports::{
    EmbeddingInput, EmbeddingProvider, MemoryRepository, SparseVectorData, VectorCollectionSpec,
    VectorFilter, VectorSearchHit, VectorStore,
};

const MAX_SEARCH_LIMIT: u32 = 50;
const DEFAULT_SEARCH_LIMIT: u32 = 10;
pub const DEFAULT_RRF_K: u32 = 60;

/// Input query and optional metadata filters for hybrid semantic search.
#[derive(Debug, Clone)]
pub struct SearchMemoriesInput {
    pub query: String,
    pub limit: u32,
    pub memory_type: Option<MemoryType>,
    pub source: Option<String>,
    pub tags: Vec<String>,
}

/// Rank-fused candidate before canonical PostgreSQL hydration.
#[derive(Debug, Clone, PartialEq)]
pub struct FusedRankCandidate {
    pub memory_id: MemoryId,
    pub rrf_score: f64,
    pub dense_rank: Option<usize>,
    pub dense_score: Option<f32>,
    pub sparse_rank: Option<usize>,
    pub sparse_score: Option<f32>,
}

/// Ranked semantic retrieval result backed by authoritative PostgreSQL [`MemoryRecord`].
#[derive(Debug, Clone, PartialEq)]
pub struct RankedMemoryHit {
    pub rank: usize,
    pub rrf_score: f64,
    pub dense_rank: Option<usize>,
    pub dense_score: Option<f32>,
    pub sparse_rank: Option<usize>,
    pub sparse_score: Option<f32>,
    pub memory: MemoryRecord,
}

/// Output returned by [`SearchMemoriesUseCase`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchMemoriesSummary {
    pub retrieval_method: String,
    pub collection: String,
    pub latency_ms: u64,
    pub total_candidates: usize,
}

/// Full hybrid search response including canonical records.
#[derive(Debug, Clone)]
pub struct SearchMemoriesResult {
    pub query: String,
    pub retrieval_method: String,
    pub collection: String,
    pub latency_ms: u64,
    pub total_candidates: usize,
    pub results: Vec<RankedMemoryHit>,
}

#[derive(Default)]
struct RankAccumulator {
    dense_rank: Option<usize>,
    dense_score: Option<f32>,
    sparse_rank: Option<usize>,
    sparse_score: Option<f32>,
    rrf_score: f64,
}

/// Combines dense and sparse ranked hit lists using Reciprocal Rank Fusion (RRF).
///
/// Each list contributes `1.0 / (k + rank)` (1-based rank) per unique `MemoryId`,
/// avoiding uncalibrated raw cosine vs. lexical score addition.
pub fn fuse_reciprocal_rank(
    dense_hits: &[VectorSearchHit],
    sparse_hits: &[VectorSearchHit],
    rrf_k: u32,
) -> Vec<FusedRankCandidate> {
    let k = f64::from(rrf_k.max(1));
    let mut by_id: HashMap<MemoryId, RankAccumulator> = HashMap::new();

    for (idx, hit) in dense_hits.iter().enumerate() {
        let rank = idx + 1;
        let entry = by_id.entry(hit.memory_id).or_default();
        if entry.dense_rank.is_none() {
            entry.dense_rank = Some(rank);
            entry.dense_score = Some(hit.score);
            #[allow(clippy::cast_precision_loss)]
            {
                entry.rrf_score += 1.0 / (k + rank as f64);
            }
        }
    }

    for (idx, hit) in sparse_hits.iter().enumerate() {
        let rank = idx + 1;
        let entry = by_id.entry(hit.memory_id).or_default();
        if entry.sparse_rank.is_none() {
            entry.sparse_rank = Some(rank);
            entry.sparse_score = Some(hit.score);
            #[allow(clippy::cast_precision_loss)]
            {
                entry.rrf_score += 1.0 / (k + rank as f64);
            }
        }
    }

    let mut fused: Vec<FusedRankCandidate> = by_id
        .into_iter()
        .map(|(memory_id, acc)| FusedRankCandidate {
            memory_id,
            rrf_score: acc.rrf_score,
            dense_rank: acc.dense_rank,
            dense_score: acc.dense_score,
            sparse_rank: acc.sparse_rank,
            sparse_score: acc.sparse_score,
        })
        .collect();

    fused.sort_by(|a, b| {
        b.rrf_score
            .partial_cmp(&a.rrf_score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| best_rank(a).cmp(&best_rank(b)))
            .then_with(|| a.memory_id.as_uuid().cmp(&b.memory_id.as_uuid()))
    });

    fused
}

fn best_rank(candidate: &FusedRankCandidate) -> usize {
    match (candidate.dense_rank, candidate.sparse_rank) {
        (Some(d), Some(s)) => d.min(s),
        (Some(d), None) => d,
        (None, Some(s)) => s,
        (None, None) => usize::MAX,
    }
}

/// Validates embedding dimensions and finiteness before querying Qdrant.
pub fn validate_query_embedding(
    dense: &[f32],
    sparse: Option<&SparseVectorData>,
    expected_dimension: usize,
) -> Result<(), ApplicationError> {
    if dense.len() != expected_dimension {
        return Err(ApplicationError::ExternalService(format!(
            "query embedding dimension mismatch: expected {expected_dimension}, got {}",
            dense.len()
        )));
    }
    if dense.iter().any(|v| !v.is_finite()) {
        return Err(ApplicationError::ExternalService(
            "query dense embedding contains non-finite values".to_owned(),
        ));
    }
    if let Some(sp) = sparse {
        if sp.indices.len() != sp.values.len() {
            return Err(ApplicationError::ExternalService(
                "query sparse embedding indices and values length mismatch".to_owned(),
            ));
        }
        if sp.values.iter().any(|v| !v.is_finite()) {
            return Err(ApplicationError::ExternalService(
                "query sparse embedding contains non-finite values".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Hybrid semantic memory retrieval use case (BGE-M3 dense + sparse, Qdrant, RRF, Postgres hydration).
pub struct SearchMemoriesUseCase {
    embeddings: Arc<dyn EmbeddingProvider>,
    vector_store: Arc<dyn VectorStore>,
    memory_repo: Arc<dyn MemoryRepository>,
    collection_spec: VectorCollectionSpec,
    rrf_k: u32,
}

impl SearchMemoriesUseCase {
    pub fn new(
        embeddings: Arc<dyn EmbeddingProvider>,
        vector_store: Arc<dyn VectorStore>,
        memory_repo: Arc<dyn MemoryRepository>,
        collection_spec: VectorCollectionSpec,
        rrf_k: u32,
    ) -> Self {
        Self {
            embeddings,
            vector_store,
            memory_repo,
            collection_spec,
            rrf_k: rrf_k.max(1),
        }
    }

    pub async fn execute(
        &self,
        input: SearchMemoriesInput,
    ) -> Result<SearchMemoriesResult, ApplicationError> {
        let started = Instant::now();
        let query = input.query.trim().to_owned();
        if query.is_empty() {
            return Err(ApplicationError::from(DomainError::Validation(
                "search query cannot be empty".to_owned(),
            )));
        }
        if query.len() > 16_384 {
            return Err(ApplicationError::from(DomainError::Validation(
                "search query exceeds maximum length of 16384 characters".to_owned(),
            )));
        }

        let requested_limit = if input.limit == 0 {
            DEFAULT_SEARCH_LIMIT
        } else {
            input.limit.min(MAX_SEARCH_LIMIT)
        };
        let prefetch_limit = u64::from(requested_limit).saturating_mul(2).max(20);

        let batch = self
            .embeddings
            .embed_batch(vec![EmbeddingInput {
                id: "query".to_owned(),
                text: query.clone(),
            }])
            .await?;

        let query_vec = batch.embeddings.into_iter().next().ok_or_else(|| {
            ApplicationError::ExternalService("embedding provider returned empty batch".to_owned())
        })?;
        let expected_dim = usize::try_from(self.collection_spec.dense_dimension).unwrap_or(1024);
        validate_query_embedding(&query_vec.dense, query_vec.sparse.as_ref(), expected_dim)?;

        let filter = build_vector_filter(input.memory_type, input.source, input.tags);
        let collection_status = self
            .vector_store
            .collection_status(&self.collection_spec.collection_name)
            .await?;

        if !collection_status.exists {
            let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            return Ok(SearchMemoriesResult {
                query,
                retrieval_method: "hybrid_rrf".to_owned(),
                collection: self.collection_spec.collection_name.clone(),
                latency_ms,
                total_candidates: 0,
                results: Vec::new(),
            });
        }

        let (dense_hits, sparse_hits) = self
            .fetch_dense_and_sparse_hits(
                query_vec.dense,
                query_vec.sparse,
                prefetch_limit,
                filter.as_ref(),
            )
            .await?;

        let retrieval_method = if sparse_hits.is_empty() {
            "dense_rrf".to_owned()
        } else {
            "hybrid_rrf".to_owned()
        };

        let fused = fuse_reciprocal_rank(&dense_hits, &sparse_hits, self.rrf_k);
        let total_candidates = fused.len();
        let candidate_ids: Vec<MemoryId> = fused.iter().map(|c| c.memory_id).collect();
        let authoritative_records = self.memory_repo.find_by_ids(&candidate_ids).await?;
        let records_by_id: HashMap<MemoryId, MemoryRecord> = authoritative_records
            .into_iter()
            .map(|rec| (rec.id, rec))
            .collect();

        let mut results = Vec::new();
        for candidate in fused {
            if let Some(memory) = records_by_id.get(&candidate.memory_id) {
                results.push(RankedMemoryHit {
                    rank: results.len() + 1,
                    rrf_score: candidate.rrf_score,
                    dense_rank: candidate.dense_rank,
                    dense_score: candidate.dense_score,
                    sparse_rank: candidate.sparse_rank,
                    sparse_score: candidate.sparse_score,
                    memory: memory.clone(),
                });
                if results.len() >= requested_limit as usize {
                    break;
                }
            }
        }

        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok(SearchMemoriesResult {
            query,
            retrieval_method,
            collection: self.collection_spec.collection_name.clone(),
            latency_ms,
            total_candidates,
            results,
        })
    }

    async fn fetch_dense_and_sparse_hits(
        &self,
        dense_vector: Vec<f32>,
        sparse_vector: Option<SparseVectorData>,
        prefetch_limit: u64,
        filter: Option<&VectorFilter>,
    ) -> Result<(Vec<VectorSearchHit>, Vec<VectorSearchHit>), ApplicationError> {
        let dense_hits = self
            .vector_store
            .search_dense(
                &self.collection_spec.collection_name,
                dense_vector,
                prefetch_limit,
                filter,
                None,
            )
            .await?;

        let sparse_hits = match sparse_vector {
            Some(sparse) if !sparse.indices.is_empty() => {
                self.vector_store
                    .search_sparse(
                        &self.collection_spec.collection_name,
                        sparse,
                        prefetch_limit,
                        filter,
                        None,
                    )
                    .await?
            }
            _ => Vec::new(),
        };

        Ok((dense_hits, sparse_hits))
    }
}

fn build_vector_filter(
    memory_type: Option<MemoryType>,
    source: Option<String>,
    tags: Vec<String>,
) -> Option<VectorFilter> {
    let cleaned_source = source
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let cleaned_tags: Vec<String> = tags
        .into_iter()
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();

    if memory_type.is_none() && cleaned_source.is_none() && cleaned_tags.is_empty() {
        None
    } else {
        Some(VectorFilter {
            memory_type,
            source: cleaned_source,
            tags: cleaned_tags,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;
    use pallavi_domain::NewMemoryRecord;
    use serde_json::json;

    use super::*;
    use crate::ports::{
        DenseSparseEmbedding, EmbeddingBatchResult, EmbeddingHealth, ListMemoriesQuery, MemoryPage,
        VectorCollectionStatus, VectorDistanceMetric, VectorSearchQuery, VectorUpsertPoint,
    };

    #[test]
    fn reciprocal_rank_fusion_combines_and_deduplicates_deterministically() {
        let id_a = MemoryId::new();
        let id_b = MemoryId::new();
        let id_c = MemoryId::new();

        let dense = vec![
            VectorSearchHit {
                memory_id: id_a,
                score: 0.92,
            },
            VectorSearchHit {
                memory_id: id_b,
                score: 0.85,
            },
            VectorSearchHit {
                memory_id: id_a,
                score: 0.50,
            },
        ];
        let sparse = vec![
            VectorSearchHit {
                memory_id: id_b,
                score: 4.5,
            },
            VectorSearchHit {
                memory_id: id_c,
                score: 3.1,
            },
        ];

        let fused = fuse_reciprocal_rank(&dense, &sparse, 60);
        assert_eq!(fused.len(), 3);
        // id_b appears in both lists (rank 2 dense + rank 1 sparse) -> highest RRF score.
        assert_eq!(fused[0].memory_id, id_b);
        assert_eq!(fused[0].dense_rank, Some(2));
        assert_eq!(fused[0].sparse_rank, Some(1));
        assert_eq!(fused[1].memory_id, id_a);
        assert_eq!(fused[1].dense_rank, Some(1));
        assert_eq!(fused[1].sparse_rank, None);
        assert_eq!(fused[2].memory_id, id_c);
    }

    struct StubEmbeddings;

    #[async_trait]
    impl EmbeddingProvider for StubEmbeddings {
        async fn embed_batch(
            &self,
            inputs: Vec<EmbeddingInput>,
        ) -> Result<EmbeddingBatchResult, ApplicationError> {
            Ok(EmbeddingBatchResult {
                model: "BAAI/bge-m3".to_owned(),
                dimension: 4,
                embeddings: inputs
                    .into_iter()
                    .map(|item| DenseSparseEmbedding {
                        id: item.id,
                        dense: vec![0.1, 0.2, 0.3, 0.4],
                        sparse: Some(SparseVectorData {
                            indices: vec![1, 2],
                            values: vec![0.8, 0.4],
                        }),
                    })
                    .collect(),
            })
        }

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
                detail: "ok".to_owned(),
            }
        }
    }

    struct StubVectorStore {
        dense_hits: Vec<VectorSearchHit>,
        sparse_hits: Vec<VectorSearchHit>,
        last_filter: Mutex<Option<VectorFilter>>,
    }

    #[async_trait]
    impl VectorStore for StubVectorStore {
        async fn ensure_collection(
            &self,
            _spec: &VectorCollectionSpec,
        ) -> Result<bool, ApplicationError> {
            Ok(false)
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
            _query: VectorSearchQuery,
        ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
            Ok(self.dense_hits.clone())
        }

        async fn search_dense(
            &self,
            _collection_name: &str,
            _dense_vector: Vec<f32>,
            _limit: u64,
            filter: Option<&VectorFilter>,
            _score_threshold: Option<f32>,
        ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
            *self.last_filter.lock().unwrap() = filter.cloned();
            Ok(self.dense_hits.clone())
        }

        async fn search_sparse(
            &self,
            _collection_name: &str,
            _sparse_vector: SparseVectorData,
            _limit: u64,
            _filter: Option<&VectorFilter>,
            _score_threshold: Option<f32>,
        ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
            Ok(self.sparse_hits.clone())
        }

        async fn collection_status(
            &self,
            collection_name: &str,
        ) -> Result<VectorCollectionStatus, ApplicationError> {
            Ok(VectorCollectionStatus {
                collection_name: collection_name.to_owned(),
                exists: true,
                points_count: Some(2),
                detail: "ok".to_owned(),
            })
        }

        async fn delete_by_memory_id(
            &self,
            _collection_name: &str,
            _memory_id: MemoryId,
        ) -> Result<(), ApplicationError> {
            Ok(())
        }
    }

    #[derive(Default)]
    struct StubMemoryRepo {
        records: HashMap<MemoryId, MemoryRecord>,
    }

    #[async_trait]
    impl MemoryRepository for StubMemoryRepo {
        async fn insert(&self, _memory: &MemoryRecord) -> Result<(), ApplicationError> {
            Ok(())
        }

        async fn find_by_id(&self, id: MemoryId) -> Result<Option<MemoryRecord>, ApplicationError> {
            Ok(self.records.get(&id).cloned())
        }

        async fn list_recent(
            &self,
            _memory_type: Option<MemoryType>,
            _limit: u32,
            _offset: u32,
        ) -> Result<Vec<MemoryRecord>, ApplicationError> {
            Ok(Vec::new())
        }

        async fn list_page(
            &self,
            _query: ListMemoriesQuery,
        ) -> Result<MemoryPage, ApplicationError> {
            Ok(MemoryPage {
                items: Vec::new(),
                total: 0,
                limit: 20,
                offset: 0,
            })
        }

        async fn delete(&self, _id: MemoryId) -> Result<bool, ApplicationError> {
            Ok(false)
        }
    }

    #[tokio::test]
    async fn search_hydrates_from_postgres_and_skips_deleted_vectors() {
        let live = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "PALLAVI uses Qdrant hybrid search.".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.9,
            confidence: 1.0,
            metadata: json!({"tags": ["qdrant"]}),
        })
        .unwrap();
        let deleted_id = MemoryId::new();

        let mut records = HashMap::new();
        records.insert(live.id, live.clone());

        let vector_store = Arc::new(StubVectorStore {
            dense_hits: vec![
                VectorSearchHit {
                    memory_id: deleted_id,
                    score: 0.95,
                },
                VectorSearchHit {
                    memory_id: live.id,
                    score: 0.88,
                },
            ],
            sparse_hits: vec![VectorSearchHit {
                memory_id: live.id,
                score: 2.1,
            }],
            last_filter: Mutex::new(None),
        });
        let use_case = SearchMemoriesUseCase::new(
            Arc::new(StubEmbeddings),
            vector_store.clone(),
            Arc::new(StubMemoryRepo { records }),
            VectorCollectionSpec {
                collection_name: "pallavi_memories".to_owned(),
                dense_vector_name: "dense".to_owned(),
                dense_dimension: 4,
                distance: VectorDistanceMetric::Cosine,
                sparse_vector_name: "sparse".to_owned(),
                on_disk_payload: true,
                sparse_use_idf: false,
            },
            60,
        );

        let res = use_case
            .execute(SearchMemoriesInput {
                query: "hybrid search".to_owned(),
                limit: 10,
                memory_type: Some(MemoryType::Fact),
                source: Some("manual".to_owned()),
                tags: vec!["Qdrant".to_owned()],
            })
            .await
            .unwrap();

        assert_eq!(res.results.len(), 1);
        assert_eq!(res.results[0].memory.id, live.id);
        assert_eq!(res.results[0].rank, 1);
        assert_eq!(res.retrieval_method, "hybrid_rrf");

        let captured_filter = vector_store.last_filter.lock().unwrap().clone().unwrap();
        assert_eq!(captured_filter.memory_type, Some(MemoryType::Fact));
        assert_eq!(captured_filter.source.as_deref(), Some("manual"));
        assert_eq!(captured_filter.tags, vec!["qdrant"]);
    }
}
