use std::cmp::Ordering;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use chrono::{DateTime, Utc};
use pallavi_domain::{DomainError, MemoryId, MemoryRecord, MemoryType};
use serde::{Deserialize, Serialize};

use crate::error::ApplicationError;
use crate::retrieval::{RankedMemoryHit, SearchMemoriesInput, SearchMemoriesUseCase};

const MIN_TOKEN_BUDGET: usize = 64;
const MAX_TOKEN_BUDGET: usize = 128_000;
const NEAR_DUPLICATE_JACCARD_THRESHOLD: f64 = 0.85;

/// Identifies whether reported token counts come from an exact configured tokenizer or a conservative estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenCountMethod {
    Exact,
    Estimated,
}

/// Strategy contract for counting prompt/context tokens without calling external APIs.
pub trait TokenCounter: Send + Sync {
    fn method(&self) -> TokenCountMethod;
    fn tokenizer_name(&self) -> &str;
    fn count_tokens(&self, text: &str) -> usize;
}

/// Default conservative estimator used when no generation-LLM tokenizer is configured.
///
/// Explicitly reports `TokenCountMethod::Estimated` and over-estimates slightly so memory
/// selection avoids overflowing future LLM prompt budgets.
#[derive(Debug, Default, Clone)]
pub struct ConservativeEstimatedTokenCounter;

impl TokenCounter for ConservativeEstimatedTokenCounter {
    fn method(&self) -> TokenCountMethod {
        TokenCountMethod::Estimated
    }

    #[allow(clippy::unnecessary_literal_bound)]
    fn tokenizer_name(&self) -> &str {
        "conservative_char_word_estimate_v1"
    }

    fn count_tokens(&self, text: &str) -> usize {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return 0;
        }
        let chars = trimmed.chars().count();
        let words = trimmed.split_whitespace().count();
        chars.div_ceil(3).max(words + words.div_ceil(2)).max(1)
    }
}

/// Explicit whitespace target tokenizer strictly for configured exact token-counting verification.
#[derive(Debug, Clone)]
pub struct WhitespaceExactTokenCounter {
    name: String,
}

impl WhitespaceExactTokenCounter {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }
}

impl TokenCounter for WhitespaceExactTokenCounter {
    fn method(&self) -> TokenCountMethod {
        TokenCountMethod::Exact
    }

    fn tokenizer_name(&self) -> &str {
        &self.name
    }

    fn count_tokens(&self, text: &str) -> usize {
        text.split_whitespace().count()
    }
}

/// Resolves a [`TokenCounter`] without ever mislabeling estimates or BGE-M3 tokens as exact LLM counts.
#[must_use]
pub fn build_token_counter(target_tokenizer: Option<&str>) -> Arc<dyn TokenCounter> {
    match target_tokenizer.map(str::trim).filter(|s| !s.is_empty()) {
        Some("whitespace_exact") => Arc::new(WhitespaceExactTokenCounter::new("whitespace_exact")),
        _ => Arc::new(ConservativeEstimatedTokenCounter),
    }
}

/// Configurable policy controlling candidate priority scoring and token budget reservations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextAssemblyPolicy {
    pub default_max_memories: u32,
    pub default_token_budget: usize,
    pub reserved_system_tokens: usize,
    pub reserved_query_tokens: usize,
    pub recency_half_life_days: f64,
    pub weight_relevance: f64,
    pub weight_importance: f64,
    pub weight_recency: f64,
    pub weight_confidence: f64,
}

impl Default for ContextAssemblyPolicy {
    fn default() -> Self {
        Self {
            default_max_memories: 10,
            default_token_budget: 2500,
            reserved_system_tokens: 300,
            reserved_query_tokens: 200,
            recency_half_life_days: 30.0,
            weight_relevance: 0.65,
            weight_importance: 0.15,
            weight_recency: 0.10,
            weight_confidence: 0.10,
        }
    }
}

/// Request parameters for context preparation (`POST /api/v1/memories/context`).
#[derive(Debug, Clone)]
pub struct AssembleContextInput {
    pub query: String,
    pub max_memories: Option<u32>,
    pub token_budget: Option<usize>,
    pub memory_type: Option<MemoryType>,
    pub source: Option<String>,
    pub tags: Vec<String>,
    pub enable_reranking: Option<bool>,
    pub include_historical: bool,
    pub as_of: Option<DateTime<Utc>>,
}

/// Transparent per-candidate priority score breakdown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorityScoreBreakdown {
    pub relevance_score: f64,
    pub importance_score: f64,
    pub recency_score: f64,
    pub confidence_score: f64,
    pub priority_score: f64,
}

/// Selected canonical memory included in the assembled context window.
#[derive(Debug, Clone)]
pub struct SelectedContextMemory {
    pub memory: MemoryRecord,
    pub rrf_rank: usize,
    pub rrf_score: f64,
    pub rerank_score: Option<f32>,
    pub tokens_used: usize,
    pub breakdown: PriorityScoreBreakdown,
}

/// Candidate retrieved by search but excluded from final assembled context.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExcludedContextCandidate {
    pub memory_id: MemoryId,
    pub priority_score: f64,
    pub relevance_score: f64,
    pub tokens_needed: usize,
    pub reason: String,
}

/// Non-destructive overlap alert surfaced as metadata without mutating stored memories.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DuplicateOverlapSuggestion {
    pub memory_id: MemoryId,
    pub overlaps_with_memory_id: MemoryId,
    pub similarity: f64,
    pub reason: String,
}

/// Assembled token-budgeted context response for future agent consumption.
#[derive(Debug, Clone)]
pub struct AssembleContextResult {
    pub query: String,
    pub assembled_context: String,
    pub selected_memories: Vec<SelectedContextMemory>,
    pub excluded_candidates: Vec<ExcludedContextCandidate>,
    pub overlap_suggestions: Vec<DuplicateOverlapSuggestion>,
    pub token_count: usize,
    pub token_count_method: TokenCountMethod,
    pub tokenizer_name: String,
    pub configured_token_budget: usize,
    pub reserved_system_tokens: usize,
    pub reserved_query_tokens: usize,
    pub available_memory_budget: usize,
    pub remaining_token_budget: usize,
    pub retrieval_method: String,
    pub ranking_source: String,
    pub fallback_reason: Option<String>,
    pub rerank_model: Option<String>,
    pub rerank_model_revision: Option<String>,
    pub scoring_formula: String,
    pub latency_ms: u64,
}

/// Computes semantic relevance normalized to `[0.0, 1.0]` and combines it with relevance-gated
/// importance, recency, and confidence so unrelated fresh records cannot outrank relevant matches.
#[must_use]
pub fn compute_memory_priority(
    hit: &RankedMemoryHit,
    rrf_k: u32,
    policy: &ContextAssemblyPolicy,
    now: DateTime<Utc>,
) -> PriorityScoreBreakdown {
    let relevance_score = normalize_semantic_relevance(hit, rrf_k);
    let importance_score = f64::from(hit.memory.importance.value()).clamp(0.0, 1.0);
    let confidence_score = f64::from(hit.memory.confidence.value()).clamp(0.0, 1.0);

    let age_secs = now
        .signed_duration_since(hit.memory.created_at)
        .num_seconds()
        .max(0);
    #[allow(clippy::cast_precision_loss)]
    let age_days = (age_secs as f64) / 86_400.0;
    let half_life = policy.recency_half_life_days.max(1.0);
    let recency_score = 0.5_f64.powf(age_days / half_life).clamp(0.0, 1.0);

    // Relevance gates auxiliary signals so strongly irrelevant memories remain near 0.
    let auxiliary = policy.weight_importance * importance_score
        + policy.weight_recency * recency_score
        + policy.weight_confidence * confidence_score;
    let priority_score = policy.weight_relevance * relevance_score + relevance_score * auxiliary;

    PriorityScoreBreakdown {
        relevance_score,
        importance_score,
        recency_score,
        confidence_score,
        priority_score,
    }
}

fn normalize_semantic_relevance(hit: &RankedMemoryHit, rrf_k: u32) -> f64 {
    if let Some(raw) = hit.rerank_score {
        let s = f64::from(raw);
        if (0.0..=1.0).contains(&s) {
            return s;
        }
        return 1.0 / (1.0 + (-s).exp());
    }
    let max_dual_rrf = 2.0 / (f64::from(rrf_k.max(1)) + 1.0);
    (hit.rrf_score / max_dual_rrf).clamp(0.0, 1.0)
}

fn format_memory_block(ordinal: usize, memory: &MemoryRecord, priority_score: f64) -> String {
    let valid_window = match (memory.valid_from, memory.valid_until) {
        (Some(from), Some(until)) => {
            format!(" | valid={}..{}", from.to_rfc3339(), until.to_rfc3339())
        }
        (Some(from), None) => format!(" | valid_from={}", from.to_rfc3339()),
        (None, Some(until)) => format!(" | valid_until={}", until.to_rfc3339()),
        (None, None) => String::new(),
    };
    format!(
        "--- MEMORY [{ordinal}] ---\nid: {}\ntype: {} | lifecycle: {} (v{}){}\nsource: {} | recorded_at: {} | importance: {:.2} | confidence: {:.2} | priority: {:.4}\ncontent:\n{}\n--- END MEMORY [{ordinal}] ---",
        memory.id,
        memory.memory_type,
        memory.lifecycle_status.as_str(),
        memory.version,
        valid_window,
        memory.source,
        memory.recorded_at.to_rfc3339(),
        memory.importance.value(),
        memory.confidence.value(),
        priority_score,
        memory.content.as_str(),
    )
}

fn normalized_token_set(text: &str) -> HashSet<String> {
    text.split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let intersection = a.intersection(b).count();
    let union = a.len() + b.len() - intersection;
    #[allow(clippy::cast_precision_loss)]
    {
        intersection as f64 / union.max(1) as f64
    }
}

/// Prepares token-budgeted, provenance-preserving memory context without mutating stored records.
pub struct AssembleContextUseCase {
    search: Arc<SearchMemoriesUseCase>,
    token_counter: Arc<dyn TokenCounter>,
    policy: ContextAssemblyPolicy,
    rrf_k: u32,
}

impl AssembleContextUseCase {
    pub fn new(
        search: Arc<SearchMemoriesUseCase>,
        token_counter: Arc<dyn TokenCounter>,
        policy: ContextAssemblyPolicy,
        rrf_k: u32,
    ) -> Self {
        Self {
            search,
            token_counter,
            policy,
            rrf_k: rrf_k.max(1),
        }
    }

    pub async fn execute(
        &self,
        input: AssembleContextInput,
    ) -> Result<AssembleContextResult, ApplicationError> {
        let started = Instant::now();
        let (query, max_memories, configured_budget) = self.validate_input(&input)?;
        let query_tokens = self.token_counter.count_tokens(&query);
        let effective_query_reservation = self.policy.reserved_query_tokens.max(query_tokens);
        let reserved_system = self.policy.reserved_system_tokens;
        let available_memory_budget =
            configured_budget.saturating_sub(reserved_system + effective_query_reservation);

        let include_historical = input.include_historical;
        let shortlist_limit = self.compute_shortlist_limit(max_memories, input.enable_reranking);
        let search_res = self
            .search
            .execute(SearchMemoriesInput {
                query: query.clone(),
                limit: shortlist_limit,
                memory_type: input.memory_type,
                source: input.source,
                tags: input.tags,
                enable_reranking: input.enable_reranking,
                include_historical,
                as_of: input.as_of,
            })
            .await?;

        let scored = self.score_and_sort_hits(search_res.results, include_historical);
        let selected = self.select_within_budget(scored, max_memories, available_memory_budget);

        let assembled_context = selected.blocks.join("\n\n");
        let token_count = if assembled_context.is_empty() {
            0
        } else {
            self.token_counter.count_tokens(&assembled_context)
        };
        let remaining_token_budget = available_memory_budget.saturating_sub(token_count);
        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

        Ok(AssembleContextResult {
            query,
            assembled_context,
            selected_memories: selected.memories,
            excluded_candidates: selected.excluded,
            overlap_suggestions: selected.overlaps,
            token_count,
            token_count_method: self.token_counter.method(),
            tokenizer_name: self.token_counter.tokenizer_name().to_owned(),
            configured_token_budget: configured_budget,
            reserved_system_tokens: reserved_system,
            reserved_query_tokens: effective_query_reservation,
            available_memory_budget,
            remaining_token_budget,
            retrieval_method: search_res.retrieval_method,
            ranking_source: search_res.ranking_source,
            fallback_reason: search_res.fallback_reason,
            rerank_model: search_res.rerank_model,
            rerank_model_revision: search_res.rerank_model_revision,
            scoring_formula: format!(
                "{:.2}*relevance + relevance*({:.2}*importance + {:.2}*recency + {:.2}*confidence)",
                self.policy.weight_relevance,
                self.policy.weight_importance,
                self.policy.weight_recency,
                self.policy.weight_confidence,
            ),
            latency_ms,
        })
    }

    fn compute_shortlist_limit(&self, max_memories: usize, enable_reranking: Option<bool>) -> u32 {
        if self.search.will_attempt_reranking(enable_reranking) {
            let rerank_cap = usize::try_from(self.search.rerank_candidate_limit()).unwrap_or(10);
            let bounded = (max_memories.saturating_mul(2))
                .min(rerank_cap)
                .max(max_memories)
                .clamp(1, 50);
            u32::try_from(bounded).unwrap_or(50)
        } else {
            u32::try_from((max_memories.saturating_mul(2)).clamp(20, 50)).unwrap_or(50)
        }
    }

    fn validate_input(
        &self,
        input: &AssembleContextInput,
    ) -> Result<(String, usize, usize), ApplicationError> {
        let query = input.query.trim().to_owned();
        if query.is_empty() {
            return Err(ApplicationError::from(DomainError::Validation(
                "context query cannot be empty".to_owned(),
            )));
        }
        if query.len() > 16_384 {
            return Err(ApplicationError::from(DomainError::Validation(
                "context query exceeds maximum length of 16384 characters".to_owned(),
            )));
        }

        let max_memories = usize::try_from(
            input
                .max_memories
                .unwrap_or(self.policy.default_max_memories)
                .clamp(1, 50),
        )
        .unwrap_or(10);
        let configured_budget = input
            .token_budget
            .unwrap_or(self.policy.default_token_budget);
        if !(MIN_TOKEN_BUDGET..=MAX_TOKEN_BUDGET).contains(&configured_budget) {
            return Err(ApplicationError::from(DomainError::Validation(format!(
                "token_budget must be between {MIN_TOKEN_BUDGET} and {MAX_TOKEN_BUDGET}"
            ))));
        }

        Ok((query, max_memories, configured_budget))
    }

    fn score_and_sort_hits(
        &self,
        hits: Vec<RankedMemoryHit>,
        include_historical: bool,
    ) -> Vec<(RankedMemoryHit, PriorityScoreBreakdown)> {
        let now = Utc::now();
        let mut scored: Vec<(RankedMemoryHit, PriorityScoreBreakdown)> = hits
            .into_iter()
            .filter(|hit| include_historical || hit.memory.is_active())
            .map(|hit| {
                let breakdown = compute_memory_priority(&hit, self.rrf_k, &self.policy, now);
                (hit, breakdown)
            })
            .collect();

        scored.sort_by(|(ha, ba), (hb, bb)| {
            bb.priority_score
                .partial_cmp(&ba.priority_score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| {
                    bb.relevance_score
                        .partial_cmp(&ba.relevance_score)
                        .unwrap_or(Ordering::Equal)
                })
                .then_with(|| ha.rank.cmp(&hb.rank))
                .then_with(|| ha.memory.id.as_uuid().cmp(&hb.memory.id.as_uuid()))
        });
        scored
    }

    fn select_within_budget(
        &self,
        scored: Vec<(RankedMemoryHit, PriorityScoreBreakdown)>,
        max_memories: usize,
        available_memory_budget: usize,
    ) -> BudgetSelectionOutput {
        let mut out = BudgetSelectionOutput::default();
        let mut seen_ids: HashSet<MemoryId> = HashSet::new();
        let mut selected_token_sets: Vec<(MemoryId, HashSet<String>)> = Vec::new();
        let mut used_tokens = 0_usize;

        for (hit, breakdown) in scored {
            if !seen_ids.insert(hit.memory.id) {
                out.excluded.push(ExcludedContextCandidate {
                    memory_id: hit.memory.id,
                    priority_score: breakdown.priority_score,
                    relevance_score: breakdown.relevance_score,
                    tokens_needed: 0,
                    reason: "duplicate_memory_id".to_owned(),
                });
                continue;
            }

            let cand_tokens = normalized_token_set(hit.memory.content.as_str());
            if let Some((existing_id, sim)) = selected_token_sets.iter().find_map(|(eid, eset)| {
                let s = jaccard_similarity(&cand_tokens, eset);
                (s >= NEAR_DUPLICATE_JACCARD_THRESHOLD).then_some((*eid, s))
            }) {
                out.overlaps.push(DuplicateOverlapSuggestion {
                    memory_id: hit.memory.id,
                    overlaps_with_memory_id: existing_id,
                    similarity: sim,
                    reason: "non-destructive high lexical overlap with higher-priority memory"
                        .to_owned(),
                });
                out.excluded.push(ExcludedContextCandidate {
                    memory_id: hit.memory.id,
                    priority_score: breakdown.priority_score,
                    relevance_score: breakdown.relevance_score,
                    tokens_needed: self.token_counter.count_tokens(hit.memory.content.as_str()),
                    reason: "redundant_overlap".to_owned(),
                });
                continue;
            }

            let ordinal = out.memories.len() + 1;
            let block = format_memory_block(ordinal, &hit.memory, breakdown.priority_score);
            let block_tokens = self.token_counter.count_tokens(&block);

            if out.memories.len() >= max_memories {
                out.excluded.push(ExcludedContextCandidate {
                    memory_id: hit.memory.id,
                    priority_score: breakdown.priority_score,
                    relevance_score: breakdown.relevance_score,
                    tokens_needed: block_tokens,
                    reason: "exceeds_max_memories".to_owned(),
                });
                continue;
            }

            if used_tokens + block_tokens > available_memory_budget {
                out.excluded.push(ExcludedContextCandidate {
                    memory_id: hit.memory.id,
                    priority_score: breakdown.priority_score,
                    relevance_score: breakdown.relevance_score,
                    tokens_needed: block_tokens,
                    reason: "exceeds_token_budget".to_owned(),
                });
                continue;
            }

            used_tokens += block_tokens;
            selected_token_sets.push((hit.memory.id, cand_tokens));
            out.blocks.push(block);
            out.memories.push(SelectedContextMemory {
                memory: hit.memory,
                rrf_rank: hit.rrf_rank,
                rrf_score: hit.rrf_score,
                rerank_score: hit.rerank_score,
                tokens_used: block_tokens,
                breakdown,
            });
        }

        out
    }
}

#[derive(Default)]
struct BudgetSelectionOutput {
    memories: Vec<SelectedContextMemory>,
    blocks: Vec<String>,
    excluded: Vec<ExcludedContextCandidate>,
    overlaps: Vec<DuplicateOverlapSuggestion>,
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use async_trait::async_trait;
    use chrono::Duration as ChronoDuration;
    use pallavi_domain::NewMemoryRecord;
    use serde_json::json;

    use super::*;
    use crate::ports::{
        DenseSparseEmbedding, EmbeddingBatchResult, EmbeddingHealth, EmbeddingInput,
        EmbeddingProvider, ListMemoriesQuery, MemoryPage, MemoryRepository, RerankCandidate,
        RerankOutput, RerankProvider, RerankResult, SparseVectorData, VectorCollectionSpec,
        VectorCollectionStatus, VectorDistanceMetric, VectorSearchHit, VectorSearchQuery,
        VectorStore, VectorUpsertPoint,
    };
    use std::sync::Mutex;

    fn make_memory(content: &str, importance: f32, age_days: i64) -> MemoryRecord {
        let mut rec = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: content.to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance,
            confidence: 0.95,
            metadata: json!({"tags": ["test"]}),
        })
        .unwrap();
        rec.created_at = Utc::now() - ChronoDuration::days(age_days);
        rec
    }

    #[test]
    fn token_counter_distinguishes_estimated_and_explicit_exact() {
        let est = build_token_counter(None);
        assert_eq!(est.method(), TokenCountMethod::Estimated);
        assert!(est.count_tokens("Rust and PostgreSQL power PALLAVI") >= 5);

        let unknown = build_token_counter(Some("unconfigured_model_xyz"));
        assert_eq!(unknown.method(), TokenCountMethod::Estimated);

        let exact = build_token_counter(Some("whitespace_exact"));
        assert_eq!(exact.method(), TokenCountMethod::Exact);
        assert_eq!(exact.count_tokens("Rust and PostgreSQL"), 3);
    }

    #[test]
    fn unrelated_recent_memory_cannot_outrank_relevant_older_memory() {
        let policy = ContextAssemblyPolicy::default();
        let now = Utc::now();

        let relevant_old = RankedMemoryHit {
            rank: 1,
            rrf_rank: 1,
            rrf_score: 0.032,
            rerank_score: Some(0.92),
            dense_rank: Some(1),
            dense_score: Some(0.85),
            sparse_rank: Some(1),
            sparse_score: Some(0.4),
            historical: false,
            memory: make_memory("Rust backend architecture", 0.5, 180),
        };
        let unrelated_fresh = RankedMemoryHit {
            rank: 2,
            rrf_rank: 2,
            rrf_score: 0.015,
            rerank_score: Some(0.05),
            dense_rank: Some(2),
            dense_score: Some(0.15),
            sparse_rank: None,
            sparse_score: None,
            historical: false,
            memory: make_memory("Bought groceries yesterday", 1.0, 0),
        };

        let p_rel = compute_memory_priority(&relevant_old, 60, &policy, now);
        let p_unrel = compute_memory_priority(&unrelated_fresh, 60, &policy, now);
        assert!(p_rel.priority_score > p_unrel.priority_score);
        assert!(p_unrel.priority_score < 0.06);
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
                    .map(|i| DenseSparseEmbedding {
                        id: i.id,
                        dense: vec![0.5, 0.5, 0.5, 0.5],
                        sparse: Some(SparseVectorData {
                            indices: vec![1],
                            values: vec![1.0],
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

    struct StubVectorStore(Vec<MemoryId>);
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
            Ok(self
                .0
                .iter()
                .enumerate()
                .map(|(i, id)| VectorSearchHit {
                    memory_id: *id,
                    #[allow(clippy::cast_precision_loss)]
                    score: 0.9 - (i as f32 * 0.05),
                })
                .collect())
        }
        async fn collection_status(
            &self,
            collection_name: &str,
        ) -> Result<VectorCollectionStatus, ApplicationError> {
            Ok(VectorCollectionStatus {
                collection_name: collection_name.to_owned(),
                exists: true,
                points_count: Some(self.0.len() as u64),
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

    struct StubMemoryRepo(HashMap<MemoryId, MemoryRecord>);
    #[async_trait]
    impl MemoryRepository for StubMemoryRepo {
        async fn insert(&self, _memory: &MemoryRecord) -> Result<(), ApplicationError> {
            Ok(())
        }
        async fn find_by_id(&self, id: MemoryId) -> Result<Option<MemoryRecord>, ApplicationError> {
            Ok(self.0.get(&id).cloned())
        }
        async fn list_recent(
            &self,
            _t: Option<MemoryType>,
            _l: u32,
            _o: u32,
        ) -> Result<Vec<MemoryRecord>, ApplicationError> {
            Ok(Vec::new())
        }
        async fn list_page(&self, _q: ListMemoriesQuery) -> Result<MemoryPage, ApplicationError> {
            Ok(MemoryPage {
                items: Vec::new(),
                total: 0,
                limit: 10,
                offset: 0,
            })
        }
        async fn delete(&self, _id: MemoryId) -> Result<bool, ApplicationError> {
            Ok(false)
        }
    }

    #[tokio::test]
    async fn context_assembly_enforces_token_budget_detects_overlaps_and_preserves_provenance() {
        let m1 = make_memory("Rust handles PALLAVI API and Qdrant orchestration.", 0.9, 1);
        let m2_dup = make_memory("Rust handles PALLAVI API and Qdrant orchestration", 0.7, 2);
        let m3_long = make_memory(&"word ".repeat(300), 0.8, 1);

        let ids = vec![m1.id, m2_dup.id, m3_long.id];
        let mut map = HashMap::new();
        map.insert(m1.id, m1.clone());
        map.insert(m2_dup.id, m2_dup.clone());
        map.insert(m3_long.id, m3_long.clone());

        let search = Arc::new(SearchMemoriesUseCase::new(
            Arc::new(StubEmbeddings),
            Arc::new(StubVectorStore(ids)),
            Arc::new(StubMemoryRepo(map)),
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
        ));

        let policy = ContextAssemblyPolicy {
            reserved_system_tokens: 20,
            reserved_query_tokens: 10,
            ..ContextAssemblyPolicy::default()
        };
        let uc = AssembleContextUseCase::new(
            search,
            Arc::new(ConservativeEstimatedTokenCounter),
            policy,
            60,
        );

        let res = uc
            .execute(AssembleContextInput {
                query: "How does PALLAVI orchestrate?".to_owned(),
                max_memories: Some(10),
                token_budget: Some(160),
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: None,
                include_historical: false,
                as_of: None,
            })
            .await
            .unwrap();

        assert_eq!(res.token_count_method, TokenCountMethod::Estimated);
        assert!(res.token_count <= res.available_memory_budget);
        assert_eq!(res.selected_memories.len(), 1);
        assert_eq!(res.selected_memories[0].memory.id, m1.id);
        assert!(res.assembled_context.contains(&m1.id.to_string()));
        assert_eq!(res.overlap_suggestions.len(), 1);
        assert_eq!(res.overlap_suggestions[0].memory_id, m2_dup.id);
        assert_eq!(res.overlap_suggestions[0].overlaps_with_memory_id, m1.id);
        assert!(
            res.excluded_candidates
                .iter()
                .any(|e| e.memory_id == m3_long.id && e.reason == "exceeds_token_budget")
        );
    }

    struct CountingReranker {
        observed_counts: Arc<Mutex<Vec<usize>>>,
        fail: bool,
    }

    #[async_trait]
    impl RerankProvider for CountingReranker {
        async fn rerank(
            &self,
            query: &str,
            candidates: Vec<RerankCandidate>,
            top_n: usize,
        ) -> Result<Vec<RerankResult>, ApplicationError> {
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
        ) -> Result<RerankOutput, ApplicationError> {
            self.observed_counts.lock().unwrap().push(candidates.len());
            if self.fail {
                return Err(ApplicationError::ExternalService(
                    "reranker temporarily unavailable".to_owned(),
                ));
            }
            let mut results: Vec<RerankResult> = candidates
                .into_iter()
                .enumerate()
                .map(|(idx, c)| RerankResult {
                    id: c.id,
                    #[allow(clippy::cast_precision_loss)]
                    score: 0.9 - (idx as f32 * 0.02),
                })
                .collect();
            results.truncate(top_n);
            Ok(RerankOutput {
                model: "BAAI/bge-reranker-v2-m3".to_owned(),
                model_revision: Some("rev-test".to_owned()),
                results,
                metadata: json!({"device": "cpu"}),
            })
        }
    }

    fn build_many_memories(count: usize) -> (Vec<MemoryId>, HashMap<MemoryId, MemoryRecord>) {
        let mut ids = Vec::with_capacity(count);
        let mut map = HashMap::with_capacity(count);
        for i in 0..count {
            let mem = make_memory(
                &format!("Unique fact number {i} for PALLAVI retrieval."),
                0.8,
                1,
            );
            ids.push(mem.id);
            map.insert(mem.id, mem);
        }
        (ids, map)
    }

    #[tokio::test]
    async fn context_assembly_enforces_rerank_candidate_limit_and_fallbacks() {
        let (ids, map) = build_many_memories(24);
        let spec = VectorCollectionSpec {
            collection_name: "pallavi_memories".to_owned(),
            dense_vector_name: "dense".to_owned(),
            dense_dimension: 4,
            distance: VectorDistanceMetric::Cosine,
            sparse_vector_name: "sparse".to_owned(),
            on_disk_payload: true,
            sparse_use_idf: false,
        };
        let vector_store = Arc::new(StubVectorStore(ids));
        let repo = Arc::new(StubMemoryRepo(map));

        // 1. Configured limit 10 with max_memories=5 sends at most 10 (not 20) and returns 5.
        for (cap, max_mem) in [(10_u32, 5_usize), (4_u32, 6_usize)] {
            let counts = Arc::new(Mutex::new(Vec::new()));
            let search = Arc::new(
                SearchMemoriesUseCase::new(
                    Arc::new(StubEmbeddings),
                    vector_store.clone(),
                    repo.clone(),
                    spec.clone(),
                    60,
                )
                .with_reranker(
                    Arc::new(CountingReranker {
                        observed_counts: counts.clone(),
                        fail: false,
                    }),
                    true,
                    cap,
                ),
            );
            let uc = AssembleContextUseCase::new(
                search,
                Arc::new(ConservativeEstimatedTokenCounter),
                ContextAssemblyPolicy::default(),
                60,
            );
            let res = uc
                .execute(AssembleContextInput {
                    query: "PALLAVI retrieval facts".to_owned(),
                    max_memories: Some(u32::try_from(max_mem).unwrap()),
                    token_budget: Some(4000),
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
            assert_eq!(res.selected_memories.len(), max_mem);
            assert_eq!(res.ranking_source, "cross_encoder_reranked");
        }
    }

    #[tokio::test]
    async fn context_assembly_preserves_rrf_fallback_and_handles_empty_shortlists() {
        let (ids, map) = build_many_memories(8);
        let spec = VectorCollectionSpec {
            collection_name: "pallavi_memories".to_owned(),
            dense_vector_name: "dense".to_owned(),
            dense_dimension: 4,
            distance: VectorDistanceMetric::Cosine,
            sparse_vector_name: "sparse".to_owned(),
            on_disk_payload: true,
            sparse_use_idf: false,
        };
        let vector_store = Arc::new(StubVectorStore(ids));
        let repo = Arc::new(StubMemoryRepo(map));

        let fb_counts = Arc::new(Mutex::new(Vec::new()));
        let search_fb = Arc::new(
            SearchMemoriesUseCase::new(
                Arc::new(StubEmbeddings),
                vector_store,
                repo.clone(),
                spec.clone(),
                60,
            )
            .with_reranker(
                Arc::new(CountingReranker {
                    observed_counts: fb_counts.clone(),
                    fail: true,
                }),
                true,
                10,
            ),
        );
        let uc_fb = AssembleContextUseCase::new(
            search_fb,
            Arc::new(ConservativeEstimatedTokenCounter),
            ContextAssemblyPolicy::default(),
            60,
        );
        let res_fb = uc_fb
            .execute(AssembleContextInput {
                query: "PALLAVI retrieval facts".to_owned(),
                max_memories: Some(5),
                token_budget: Some(4000),
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: Some(true),
                include_historical: false,
                as_of: None,
            })
            .await
            .unwrap();
        assert_eq!(res_fb.ranking_source, "hybrid_rrf_fallback");
        assert_eq!(res_fb.selected_memories.len(), 5);

        let empty_counts = Arc::new(Mutex::new(Vec::new()));
        let search_empty = Arc::new(
            SearchMemoriesUseCase::new(
                Arc::new(StubEmbeddings),
                Arc::new(StubVectorStore(vec![])),
                repo,
                spec,
                60,
            )
            .with_reranker(
                Arc::new(CountingReranker {
                    observed_counts: empty_counts.clone(),
                    fail: false,
                }),
                true,
                10,
            ),
        );
        let uc_empty = AssembleContextUseCase::new(
            search_empty,
            Arc::new(ConservativeEstimatedTokenCounter),
            ContextAssemblyPolicy::default(),
            60,
        );
        let res_empty = uc_empty
            .execute(AssembleContextInput {
                query: "no vectors".to_owned(),
                max_memories: Some(5),
                token_budget: Some(2000),
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: None,
                include_historical: false,
                as_of: None,
            })
            .await
            .unwrap();
        assert!(res_empty.selected_memories.is_empty());
        assert_eq!(res_empty.token_count, 0);
        assert!(empty_counts.lock().unwrap().is_empty());
    }
}
