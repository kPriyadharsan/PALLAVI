use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use chrono::{DateTime, Utc};
use pallavi_domain::{DomainError, MemoryId, MemoryRecord, MemoryType};
use serde::{Deserialize, Serialize};

use crate::error::ApplicationError;
use crate::ports::{
    EmbeddingInput, EmbeddingProvider, HistoricalSearchQuery, MemoryRepository, RerankCandidate,
    RerankProvider, SparseVectorData, VectorCollectionSpec, VectorFilter, VectorSearchHit,
    VectorStore,
};

const MAX_SEARCH_LIMIT: u32 = 50;
const DEFAULT_SEARCH_LIMIT: u32 = 10;
const DEFAULT_RERANK_CANDIDATE_LIMIT: u32 = 25;
pub const DEFAULT_RRF_K: u32 = 60;

/// Input query and optional metadata/temporal filters for hybrid semantic search.
#[derive(Debug, Clone)]
pub struct SearchMemoriesInput {
    pub query: String,
    pub limit: u32,
    pub memory_type: Option<MemoryType>,
    pub source: Option<String>,
    pub tags: Vec<String>,
    pub enable_reranking: Option<bool>,
    pub include_historical: bool,
    pub as_of: Option<DateTime<Utc>>,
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
    pub rrf_rank: usize,
    pub rrf_score: f64,
    pub rerank_score: Option<f32>,
    pub dense_rank: Option<usize>,
    pub dense_score: Option<f32>,
    pub sparse_rank: Option<usize>,
    pub sparse_score: Option<f32>,
    pub historical: bool,
    pub memory: MemoryRecord,
}

/// Output returned by [`SearchMemoriesUseCase`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchMemoriesSummary {
    pub retrieval_method: String,
    pub ranking_source: String,
    pub collection: String,
    pub latency_ms: u64,
    pub total_candidates: usize,
}

/// Full hybrid search response including canonical records.
#[derive(Debug, Clone)]
pub struct SearchMemoriesResult {
    pub query: String,
    pub retrieval_method: String,
    pub ranking_source: String,
    pub fallback_reason: Option<String>,
    pub rerank_model: Option<String>,
    pub rerank_model_revision: Option<String>,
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

/// Hybrid semantic memory retrieval use case (BGE-M3 dense + sparse, Qdrant, RRF, Postgres hydration,
/// and optional cross-encoder reranking with honest RRF fallback).
pub struct SearchMemoriesUseCase {
    embeddings: Arc<dyn EmbeddingProvider>,
    vector_store: Arc<dyn VectorStore>,
    memory_repo: Arc<dyn MemoryRepository>,
    collection_spec: VectorCollectionSpec,
    rrf_k: u32,
    reranker: Option<Arc<dyn RerankProvider>>,
    rerank_enabled_by_default: bool,
    rerank_candidate_limit: u32,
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
            reranker: None,
            rerank_enabled_by_default: false,
            rerank_candidate_limit: DEFAULT_RERANK_CANDIDATE_LIMIT,
        }
    }

    /// Attaches an optional cross-encoder reranker with configurable default enablement and shortlist cap.
    #[must_use]
    pub fn with_reranker(
        mut self,
        reranker: Arc<dyn RerankProvider>,
        enabled_by_default: bool,
        candidate_limit: u32,
    ) -> Self {
        self.reranker = Some(reranker);
        self.rerank_enabled_by_default = enabled_by_default;
        self.rerank_candidate_limit = candidate_limit.clamp(1, 100);
        self
    }

    /// Returns the configured maximum number of candidates passed to cross-encoder reranking.
    #[must_use]
    pub fn rerank_candidate_limit(&self) -> u32 {
        self.rerank_candidate_limit
    }

    /// Returns true if a reranker is attached and reranking will be attempted for this request.
    #[must_use]
    pub fn will_attempt_reranking(&self, enable_reranking: Option<bool>) -> bool {
        self.reranker.is_some() && enable_reranking.unwrap_or(self.rerank_enabled_by_default)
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
        let rerank_requested = input
            .enable_reranking
            .unwrap_or(self.rerank_enabled_by_default);
        let shortlist_size = if rerank_requested && self.reranker.is_some() {
            requested_limit.max(self.rerank_candidate_limit).min(100)
        } else {
            requested_limit
        };
        let prefetch_limit = u64::from(shortlist_size).saturating_mul(2).max(20);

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

        let (retrieval_method, total_candidates, hydrated_hits) = self
            .collect_candidates(
                query_vec.dense,
                query_vec.sparse,
                prefetch_limit,
                shortlist_size,
                &query,
                &input,
            )
            .await?;

        let rerank_outcome = self
            .apply_optional_reranking(
                &query,
                hydrated_hits,
                requested_limit as usize,
                rerank_requested,
            )
            .await;

        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok(SearchMemoriesResult {
            query,
            retrieval_method,
            ranking_source: rerank_outcome.ranking_source,
            fallback_reason: rerank_outcome.fallback_reason,
            rerank_model: rerank_outcome.rerank_model,
            rerank_model_revision: rerank_outcome.rerank_model_revision,
            collection: self.collection_spec.collection_name.clone(),
            latency_ms,
            total_candidates,
            results: rerank_outcome.results,
        })
    }

    async fn collect_candidates(
        &self,
        dense_vector: Vec<f32>,
        sparse_vector: Option<SparseVectorData>,
        prefetch_limit: u64,
        shortlist_size: u32,
        query: &str,
        input: &SearchMemoriesInput,
    ) -> Result<(String, usize, Vec<RankedMemoryHit>), ApplicationError> {
        let include_historical = input.include_historical;
        let as_of = input.as_of;
        let filter =
            build_vector_filter(input.memory_type, input.source.clone(), input.tags.clone());
        let collection_status = self
            .vector_store
            .collection_status(&self.collection_spec.collection_name)
            .await?;

        let (mut retrieval_method, total_fused, mut hydrated_hits) = if collection_status.exists {
            let (dense_hits, sparse_hits) = self
                .fetch_dense_and_sparse_hits(
                    dense_vector,
                    sparse_vector,
                    prefetch_limit,
                    filter.as_ref(),
                )
                .await?;
            let method = if sparse_hits.is_empty() {
                "dense_rrf".to_owned()
            } else {
                "hybrid_rrf".to_owned()
            };
            let fused = fuse_reciprocal_rank(&dense_hits, &sparse_hits, self.rrf_k);
            let total = fused.len();
            let hydrated = self
                .hydrate_fused_candidates(fused, shortlist_size as usize, include_historical, as_of)
                .await?;
            (method, total, hydrated)
        } else {
            ("hybrid_rrf".to_owned(), 0, Vec::new())
        };

        if include_historical {
            self.append_historical_postgres_hits(
                query,
                input.memory_type,
                input.source.clone(),
                input.tags.clone(),
                as_of,
                shortlist_size,
                &mut hydrated_hits,
            )
            .await?;
            if total_fused == 0 && !hydrated_hits.is_empty() {
                "postgres_historical".clone_into(&mut retrieval_method);
            }
        }

        let total_candidates = total_fused.max(hydrated_hits.len());
        Ok((retrieval_method, total_candidates, hydrated_hits))
    }

    async fn hydrate_fused_candidates(
        &self,
        fused: Vec<FusedRankCandidate>,
        shortlist_size: usize,
        include_historical: bool,
        as_of: Option<DateTime<Utc>>,
    ) -> Result<Vec<RankedMemoryHit>, ApplicationError> {
        if fused.is_empty() {
            return Ok(Vec::new());
        }
        let candidate_ids: Vec<MemoryId> = fused.iter().map(|c| c.memory_id).collect();
        let authoritative_records = self.memory_repo.find_by_ids(&candidate_ids).await?;
        let records_by_id: HashMap<MemoryId, MemoryRecord> = authoritative_records
            .into_iter()
            .map(|rec| (rec.id, rec))
            .collect();

        let mut hydrated_hits = Vec::new();
        for candidate in fused {
            if let Some(memory) = records_by_id.get(&candidate.memory_id) {
                if !include_historical && !memory.is_active() {
                    continue;
                }
                if let Some(target_ts) = as_of
                    && !memory.is_valid_at(target_ts)
                {
                    continue;
                }
                let rrf_rank = hydrated_hits.len() + 1;
                hydrated_hits.push(RankedMemoryHit {
                    rank: rrf_rank,
                    rrf_rank,
                    rrf_score: candidate.rrf_score,
                    rerank_score: None,
                    dense_rank: candidate.dense_rank,
                    dense_score: candidate.dense_score,
                    sparse_rank: candidate.sparse_rank,
                    sparse_score: candidate.sparse_score,
                    historical: memory.is_historical(),
                    memory: memory.clone(),
                });
                if hydrated_hits.len() >= shortlist_size {
                    break;
                }
            }
        }
        Ok(hydrated_hits)
    }

    #[allow(clippy::too_many_arguments)]
    async fn append_historical_postgres_hits(
        &self,
        query: &str,
        memory_type: Option<MemoryType>,
        source: Option<String>,
        tags: Vec<String>,
        as_of: Option<DateTime<Utc>>,
        shortlist_size: u32,
        hydrated_hits: &mut Vec<RankedMemoryHit>,
    ) -> Result<(), ApplicationError> {
        let historical_rows = self
            .memory_repo
            .search_historical(&HistoricalSearchQuery {
                query: query.to_owned(),
                memory_type,
                source,
                tags,
                as_of,
                limit: shortlist_size,
            })
            .await?;

        let mut seen: HashSet<MemoryId> = hydrated_hits.iter().map(|h| h.memory.id).collect();
        for memory in historical_rows {
            if hydrated_hits.len() >= shortlist_size as usize {
                break;
            }
            if !seen.insert(memory.id) {
                continue;
            }
            if let Some(target_ts) = as_of
                && !memory.is_valid_at(target_ts)
            {
                continue;
            }
            let rrf_rank = hydrated_hits.len() + 1;
            hydrated_hits.push(RankedMemoryHit {
                rank: rrf_rank,
                rrf_rank,
                rrf_score: 0.0,
                rerank_score: None,
                dense_rank: None,
                dense_score: None,
                sparse_rank: None,
                sparse_score: None,
                historical: memory.is_historical(),
                memory,
            });
        }
        Ok(())
    }

    async fn apply_optional_reranking(
        &self,
        query: &str,
        mut candidates: Vec<RankedMemoryHit>,
        requested_limit: usize,
        rerank_requested: bool,
    ) -> RerankApplicationOutcome {
        if !rerank_requested || candidates.is_empty() {
            candidates.truncate(requested_limit);
            return RerankApplicationOutcome::rrf_only(candidates, None);
        }

        let Some(reranker) = &self.reranker else {
            candidates.truncate(requested_limit);
            return RerankApplicationOutcome::rrf_fallback(
                candidates,
                "reranker service is not configured",
            );
        };

        let max_rerank = (self.rerank_candidate_limit as usize).min(candidates.len());
        if max_rerank == 0 {
            candidates.truncate(requested_limit);
            return RerankApplicationOutcome::rrf_only(candidates, None);
        }

        let rerank_inputs: Vec<RerankCandidate> = candidates
            .iter()
            .take(max_rerank)
            .map(|hit| RerankCandidate {
                id: hit.memory.id.as_uuid().to_string(),
                text: hit.memory.content.as_str().to_owned(),
            })
            .collect();
        let top_n = rerank_inputs.len();

        let rerank_output = match reranker
            .rerank_with_metadata(query, rerank_inputs, top_n)
            .await
        {
            Ok(out) => out,
            Err(err) => {
                candidates.truncate(requested_limit);
                return RerankApplicationOutcome::rrf_fallback(candidates, err.to_string());
            }
        };

        let mut scores_by_id: HashMap<String, f32> = HashMap::new();
        for scored in rerank_output.results {
            if !scored.score.is_finite() {
                candidates.truncate(requested_limit);
                return RerankApplicationOutcome::rrf_fallback(
                    candidates,
                    "reranker returned non-finite score",
                );
            }
            scores_by_id.insert(scored.id, scored.score);
        }

        if scores_by_id.is_empty() {
            candidates.truncate(requested_limit);
            return RerankApplicationOutcome::rrf_fallback(
                candidates,
                "reranker returned empty result set",
            );
        }

        for hit in &mut candidates {
            let key = hit.memory.id.as_uuid().to_string();
            hit.rerank_score = scores_by_id.get(&key).copied();
        }

        candidates.sort_by(|a, b| match (a.rerank_score, b.rerank_score) {
            (Some(sa), Some(sb)) => sb
                .partial_cmp(&sa)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.rrf_rank.cmp(&b.rrf_rank))
                .then_with(|| a.memory.id.as_uuid().cmp(&b.memory.id.as_uuid())),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => a
                .rrf_rank
                .cmp(&b.rrf_rank)
                .then_with(|| a.memory.id.as_uuid().cmp(&b.memory.id.as_uuid())),
        });

        candidates.truncate(requested_limit);
        for (idx, hit) in candidates.iter_mut().enumerate() {
            hit.rank = idx + 1;
        }

        RerankApplicationOutcome {
            ranking_source: "cross_encoder_reranked".to_owned(),
            fallback_reason: None,
            rerank_model: Some(rerank_output.model),
            rerank_model_revision: rerank_output.model_revision,
            results: candidates,
        }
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

struct RerankApplicationOutcome {
    ranking_source: String,
    fallback_reason: Option<String>,
    rerank_model: Option<String>,
    rerank_model_revision: Option<String>,
    results: Vec<RankedMemoryHit>,
}

impl RerankApplicationOutcome {
    fn rrf_only(results: Vec<RankedMemoryHit>, fallback_reason: Option<String>) -> Self {
        Self {
            ranking_source: "hybrid_rrf".to_owned(),
            fallback_reason,
            rerank_model: None,
            rerank_model_revision: None,
            results,
        }
    }

    fn rrf_fallback(results: Vec<RankedMemoryHit>, reason: impl Into<String>) -> Self {
        Self {
            ranking_source: "hybrid_rrf_fallback".to_owned(),
            fallback_reason: Some(reason.into()),
            rerank_model: None,
            rerank_model_revision: None,
            results,
        }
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
                enable_reranking: None,
                include_historical: false,
                as_of: None,
            })
            .await
            .unwrap();

        assert_eq!(res.results.len(), 1);
        assert_eq!(res.results[0].memory.id, live.id);
        assert_eq!(res.results[0].rank, 1);
        assert_eq!(res.retrieval_method, "hybrid_rrf");
        assert_eq!(res.ranking_source, "hybrid_rrf");

        let captured_filter = vector_store.last_filter.lock().unwrap().clone().unwrap();
        assert_eq!(captured_filter.memory_type, Some(MemoryType::Fact));
        assert_eq!(captured_filter.source.as_deref(), Some("manual"));
        assert_eq!(captured_filter.tags, vec!["qdrant"]);
    }

    struct StubReranker {
        scores: HashMap<String, f32>,
        fail_with: Option<String>,
    }

    #[async_trait]
    impl RerankProvider for StubReranker {
        async fn rerank(
            &self,
            query: &str,
            candidates: Vec<RerankCandidate>,
            top_n: usize,
        ) -> Result<Vec<crate::ports::RerankResult>, ApplicationError> {
            Ok(self
                .rerank_with_metadata(query, candidates, top_n)
                .await?
                .results)
        }

        async fn rerank_with_metadata(
            &self,
            _query: &str,
            candidates: Vec<RerankCandidate>,
            top_n: usize,
        ) -> Result<crate::ports::RerankOutput, ApplicationError> {
            if let Some(msg) = &self.fail_with {
                return Err(ApplicationError::ExternalService(msg.clone()));
            }
            let mut scored: Vec<crate::ports::RerankResult> = candidates
                .into_iter()
                .map(|c| crate::ports::RerankResult {
                    score: *self.scores.get(&c.id).unwrap_or(&0.1),
                    id: c.id,
                })
                .collect();
            scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
            scored.truncate(top_n);
            Ok(crate::ports::RerankOutput {
                model: "BAAI/bge-reranker-v2-m3".to_owned(),
                model_revision: Some("rev-test".to_owned()),
                results: scored,
                metadata: json!({"device": "cpu"}),
            })
        }
    }

    #[allow(clippy::type_complexity)]
    fn build_rerank_test_records() -> (
        MemoryRecord,
        MemoryRecord,
        HashMap<MemoryId, MemoryRecord>,
        Arc<StubVectorStore>,
        VectorCollectionSpec,
    ) {
        let m1 = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "General software architecture note.".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.8,
            confidence: 0.9,
            metadata: json!({}),
        })
        .unwrap();
        let m2 = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "Cross-encoder reranking scores query-passage pairs.".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.8,
            confidence: 0.9,
            metadata: json!({}),
        })
        .unwrap();

        let mut records = HashMap::new();
        records.insert(m1.id, m1.clone());
        records.insert(m2.id, m2.clone());

        let vector_store = Arc::new(StubVectorStore {
            dense_hits: vec![
                VectorSearchHit {
                    memory_id: m1.id,
                    score: 0.95,
                },
                VectorSearchHit {
                    memory_id: m2.id,
                    score: 0.70,
                },
            ],
            sparse_hits: vec![],
            last_filter: Mutex::new(None),
        });
        let spec = VectorCollectionSpec {
            collection_name: "pallavi_memories".to_owned(),
            dense_vector_name: "dense".to_owned(),
            dense_dimension: 4,
            distance: VectorDistanceMetric::Cosine,
            sparse_vector_name: "sparse".to_owned(),
            on_disk_payload: true,
            sparse_use_idf: false,
        };
        (m1, m2, records, vector_store, spec)
    }

    #[tokio::test]
    async fn search_applies_reranker_ordering_and_falls_back_cleanly_on_error() {
        let (m1, m2, records, vector_store, spec) = build_rerank_test_records();

        let mut scores = HashMap::new();
        scores.insert(m1.id.as_uuid().to_string(), 0.25);
        scores.insert(m2.id.as_uuid().to_string(), 0.92);

        let reranked_uc = SearchMemoriesUseCase::new(
            Arc::new(StubEmbeddings),
            vector_store.clone(),
            Arc::new(StubMemoryRepo {
                records: records.clone(),
            }),
            spec.clone(),
            60,
        )
        .with_reranker(
            Arc::new(StubReranker {
                scores,
                fail_with: None,
            }),
            true,
            25,
        );

        let ok = reranked_uc
            .execute(SearchMemoriesInput {
                query: "cross-encoder scoring".to_owned(),
                limit: 10,
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: Some(true),
                include_historical: false,
                as_of: None,
            })
            .await
            .unwrap();
        assert_eq!(ok.ranking_source, "cross_encoder_reranked");
        assert_eq!(ok.rerank_model.as_deref(), Some("BAAI/bge-reranker-v2-m3"));
        assert_eq!(ok.results[0].memory.id, m2.id);
        assert_eq!(ok.results[0].rank, 1);
        assert_eq!(ok.results[0].rrf_rank, 2);
        assert_eq!(ok.results[0].rerank_score, Some(0.92));

        // Failure triggers honest RRF fallback without losing results.
        let fallback_uc = SearchMemoriesUseCase::new(
            Arc::new(StubEmbeddings),
            vector_store,
            Arc::new(StubMemoryRepo { records }),
            spec,
            60,
        )
        .with_reranker(
            Arc::new(StubReranker {
                scores: HashMap::new(),
                fail_with: Some("reranker model not downloaded".to_owned()),
            }),
            true,
            25,
        );

        let fb = fallback_uc
            .execute(SearchMemoriesInput {
                query: "cross-encoder scoring".to_owned(),
                limit: 10,
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: Some(true),
                include_historical: false,
                as_of: None,
            })
            .await
            .unwrap();
        assert_eq!(fb.ranking_source, "hybrid_rrf_fallback");
        assert!(
            fb.fallback_reason
                .as_deref()
                .unwrap_or_default()
                .contains("not downloaded")
        );
        assert_eq!(fb.results[0].memory.id, m1.id);
        assert_eq!(fb.results[0].rerank_score, None);
    }

    struct RecordingReranker {
        observed_counts: Arc<Mutex<Vec<usize>>>,
    }

    #[async_trait]
    impl RerankProvider for RecordingReranker {
        async fn rerank(
            &self,
            query: &str,
            candidates: Vec<RerankCandidate>,
            top_n: usize,
        ) -> Result<Vec<crate::ports::RerankResult>, ApplicationError> {
            Ok(self
                .rerank_with_metadata(query, candidates, top_n)
                .await?
                .results)
        }

        async fn rerank_with_metadata(
            &self,
            _query: &str,
            candidates: Vec<RerankCandidate>,
            top_n: usize,
        ) -> Result<crate::ports::RerankOutput, ApplicationError> {
            self.observed_counts.lock().unwrap().push(candidates.len());
            let mut results: Vec<crate::ports::RerankResult> = candidates
                .into_iter()
                .enumerate()
                .map(|(i, c)| crate::ports::RerankResult {
                    id: c.id,
                    #[allow(clippy::cast_precision_loss)]
                    score: 0.1 + (i as f32 * 0.01),
                })
                .collect();
            results.sort_by(|a, b| b.score.total_cmp(&a.score));
            results.truncate(top_n);
            Ok(crate::ports::RerankOutput {
                model: "BAAI/bge-reranker-v2-m3".to_owned(),
                model_revision: Some("rev-test".to_owned()),
                results,
                metadata: json!({"device": "cpu"}),
            })
        }
    }

    #[tokio::test]
    async fn rerank_enforces_candidate_limit_and_handles_empty_shortlists() {
        let mut records = HashMap::new();
        let mut dense_hits = Vec::new();
        for idx in 0..15_usize {
            let m = MemoryRecord::new(NewMemoryRecord {
                memory_type: MemoryType::Fact,
                content: format!("Canonical memory entry #{idx}"),
                source: "manual".to_owned(),
                source_id: None,
                importance: 0.8,
                confidence: 0.9,
                metadata: json!({}),
            })
            .unwrap();
            #[allow(clippy::cast_precision_loss)]
            dense_hits.push(VectorSearchHit {
                memory_id: m.id,
                score: 0.99 - (idx as f32 * 0.01),
            });
            records.insert(m.id, m);
        }

        let spec = VectorCollectionSpec {
            collection_name: "pallavi_memories".to_owned(),
            dense_vector_name: "dense".to_owned(),
            dense_dimension: 4,
            distance: VectorDistanceMetric::Cosine,
            sparse_vector_name: "sparse".to_owned(),
            on_disk_payload: true,
            sparse_use_idf: false,
        };
        let vector_store = Arc::new(StubVectorStore {
            dense_hits,
            sparse_hits: vec![],
            last_filter: Mutex::new(None),
        });
        let repo = Arc::new(StubMemoryRepo { records });

        for (cap, req_limit) in [(10_u32, 15_u32), (4_u32, 10_u32)] {
            let counts = Arc::new(Mutex::new(Vec::new()));
            let uc = SearchMemoriesUseCase::new(
                Arc::new(StubEmbeddings),
                vector_store.clone(),
                repo.clone(),
                spec.clone(),
                60,
            )
            .with_reranker(
                Arc::new(RecordingReranker {
                    observed_counts: counts.clone(),
                }),
                true,
                cap,
            );
            let res = uc
                .execute(SearchMemoriesInput {
                    query: "memory limit test".to_owned(),
                    limit: req_limit,
                    memory_type: None,
                    source: None,
                    tags: vec![],
                    enable_reranking: Some(true),
                    include_historical: false,
                    as_of: None,
                })
                .await
                .unwrap();
            assert_eq!(*counts.lock().unwrap(), vec![cap as usize]);
            assert_eq!(res.results.len(), req_limit as usize);
            assert!(
                res.results[..cap as usize]
                    .iter()
                    .all(|h| h.rerank_score.is_some())
            );
            assert!(
                res.results[cap as usize..]
                    .iter()
                    .all(|h| h.rerank_score.is_none())
            );
        }
    }

    #[tokio::test]
    async fn empty_candidates_skip_reranker_cleanly() {
        let empty_counts = Arc::new(Mutex::new(Vec::new()));
        let empty_uc = SearchMemoriesUseCase::new(
            Arc::new(StubEmbeddings),
            Arc::new(StubVectorStore {
                dense_hits: vec![],
                sparse_hits: vec![],
                last_filter: Mutex::new(None),
            }),
            Arc::new(StubMemoryRepo {
                records: HashMap::new(),
            }),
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
        )
        .with_reranker(
            Arc::new(RecordingReranker {
                observed_counts: empty_counts.clone(),
            }),
            true,
            10,
        );
        let empty_res = empty_uc
            .execute(SearchMemoriesInput {
                query: "nothing stored".to_owned(),
                limit: 10,
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: Some(true),
                include_historical: false,
                as_of: None,
            })
            .await
            .unwrap();
        assert_eq!(empty_res.results.len(), 0);
        assert_eq!(empty_counts.lock().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn default_search_excludes_superseded_and_archived_while_opt_in_includes_history() {
        let mut v1_old = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Preference,
            content: "I prefer Python backend tools.".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.8,
            confidence: 0.9,
            metadata: json!({}),
        })
        .unwrap();
        let v2_active = v1_old
            .supersede_with_new_version(pallavi_domain::NewVersionInput {
                memory_type: None,
                content: "I prefer Rust backend tools.".to_owned(),
                source: "manual".to_owned(),
                source_id: None,
                importance: Some(0.95),
                confidence: Some(1.0),
                metadata: json!({}),
                valid_from: None,
                valid_until: None,
                old_valid_until: None,
                supersession_reason: Some("Migrated to Rust".to_owned()),
            })
            .unwrap();

        let mut records = HashMap::new();
        records.insert(v1_old.id, v1_old.clone());
        records.insert(v2_active.id, v2_active.clone());

        let vector_store = Arc::new(StubVectorStore {
            dense_hits: vec![
                // Even if Qdrant temporarily returned superseded v1, Postgres hydration excludes it by default.
                VectorSearchHit {
                    memory_id: v1_old.id,
                    score: 0.96,
                },
                VectorSearchHit {
                    memory_id: v2_active.id,
                    score: 0.90,
                },
            ],
            sparse_hits: vec![],
            last_filter: Mutex::new(None),
        });
        let uc = SearchMemoriesUseCase::new(
            Arc::new(StubEmbeddings),
            vector_store,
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

        let default_res = uc
            .execute(SearchMemoriesInput {
                query: "backend tools".to_owned(),
                limit: 10,
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: None,
                include_historical: false,
                as_of: None,
            })
            .await
            .unwrap();
        assert_eq!(default_res.results.len(), 1);
        assert_eq!(default_res.results[0].memory.id, v2_active.id);
        assert!(!default_res.results[0].historical);

        let hist_res = uc
            .execute(SearchMemoriesInput {
                query: "backend tools".to_owned(),
                limit: 10,
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: None,
                include_historical: true,
                as_of: None,
            })
            .await
            .unwrap();
        assert_eq!(hist_res.results.len(), 2);
        assert!(
            hist_res
                .results
                .iter()
                .any(|h| h.memory.id == v1_old.id && h.historical)
        );
    }
}
