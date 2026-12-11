use std::cmp::Ordering;
use std::collections::HashSet;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::candidate::normalize_dedup_key;
use crate::error::DomainError;
use crate::memory::{MemoryId, MemoryLifecycleStatus, MemoryRecord, MemoryType};

/// Conservative relationship classification produced when comparing two stored memories.
///
/// PALLAVI treats detection strictly as read-only evidence generation for user/agent review
/// and never infers factual truth or contradictions solely from vector similarity scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryComparisonClassification {
    ExactDuplicate,
    SemanticDuplicate,
    PotentialDuplicate,
    PotentialConflict,
    HistoricalChange,
    RelatedInformation,
    InsufficientEvidence,
    Unrelated,
}

impl MemoryComparisonClassification {
    /// Canonical lowercase identifier for HTTP/JSON responses and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExactDuplicate => "exact_duplicate",
            Self::SemanticDuplicate => "semantic_duplicate",
            Self::PotentialDuplicate => "potential_duplicate",
            Self::PotentialConflict => "potential_conflict",
            Self::HistoricalChange => "historical_change",
            Self::RelatedInformation => "related_information",
            Self::InsufficientEvidence => "insufficient_evidence",
            Self::Unrelated => "unrelated",
        }
    }

    /// Returns the deterministic review priority (lower sorts first in human-review queues).
    #[must_use]
    pub const fn review_priority(self) -> u8 {
        match self {
            Self::PotentialConflict => 0,
            Self::ExactDuplicate => 1,
            Self::SemanticDuplicate => 2,
            Self::PotentialDuplicate => 3,
            Self::HistoricalChange => 4,
            Self::InsufficientEvidence => 5,
            Self::RelatedInformation => 6,
            Self::Unrelated => 7,
        }
    }
}

impl FromStr for MemoryComparisonClassification {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "exact_duplicate" => Ok(Self::ExactDuplicate),
            "semantic_duplicate" => Ok(Self::SemanticDuplicate),
            "potential_duplicate" => Ok(Self::PotentialDuplicate),
            "potential_conflict" => Ok(Self::PotentialConflict),
            "historical_change" => Ok(Self::HistoricalChange),
            "related_information" => Ok(Self::RelatedInformation),
            "insufficient_evidence" => Ok(Self::InsufficientEvidence),
            "unrelated" => Ok(Self::Unrelated),
            other => Err(DomainError::Validation(format!(
                "unsupported comparison classification '{other}'"
            ))),
        }
    }
}

/// Qualitative confidence reflecting actual deterministic and temporal evidence available.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisConfidence {
    High,
    Medium,
    Low,
    Uncertain,
}

impl AnalysisConfidence {
    /// Canonical lowercase confidence label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::High => "high",
            Self::Medium => "medium",
            Self::Low => "low",
            Self::Uncertain => "uncertain",
        }
    }
}

impl FromStr for AnalysisConfidence {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "high" => Ok(Self::High),
            "medium" => Ok(Self::Medium),
            "low" => Ok(Self::Low),
            "uncertain" => Ok(Self::Uncertain),
            other => Err(DomainError::Validation(format!(
                "unsupported analysis confidence '{other}'"
            ))),
        }
    }
}

/// Deterministic comparison of valid-time windows and lifecycle states without inventing dates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalRelationship {
    SamePeriod,
    OverlappingPeriods,
    DisjointPeriods,
    LineageSuperseded,
    HistoricalArchived,
    Unknown,
}

impl TemporalRelationship {
    /// Canonical lowercase temporal relationship label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SamePeriod => "same_period",
            Self::OverlappingPeriods => "overlapping_periods",
            Self::DisjointPeriods => "disjoint_periods",
            Self::LineageSuperseded => "lineage_superseded",
            Self::HistoricalArchived => "historical_archived",
            Self::Unknown => "unknown",
        }
    }
}

impl FromStr for TemporalRelationship {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "same_period" => Ok(Self::SamePeriod),
            "overlapping_periods" => Ok(Self::OverlappingPeriods),
            "disjoint_periods" => Ok(Self::DisjointPeriods),
            "lineage_superseded" => Ok(Self::LineageSuperseded),
            "historical_archived" => Ok(Self::HistoricalArchived),
            "unknown" => Ok(Self::Unknown),
            other => Err(DomainError::Validation(format!(
                "unsupported temporal relationship '{other}'"
            ))),
        }
    }
}

/// Non-destructive follow-up suggestion surfaced for human or future agent review.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecommendedReviewAction {
    ConfirmDuplicate,
    CreateNewVersion,
    PreserveBoth,
    ArchiveCandidate,
    Review,
    Dismiss,
    NoAction,
}

impl RecommendedReviewAction {
    /// Canonical lowercase review recommendation label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConfirmDuplicate => "confirm_duplicate",
            Self::CreateNewVersion => "create_new_version",
            Self::PreserveBoth => "preserve_both",
            Self::ArchiveCandidate => "archive_candidate",
            Self::Review => "review",
            Self::Dismiss => "dismiss",
            Self::NoAction => "no_action",
        }
    }
}

impl FromStr for RecommendedReviewAction {
    type Err = DomainError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "confirm_duplicate" => Ok(Self::ConfirmDuplicate),
            "create_new_version" => Ok(Self::CreateNewVersion),
            "preserve_both" => Ok(Self::PreserveBoth),
            "archive_candidate" => Ok(Self::ArchiveCandidate),
            "review" => Ok(Self::Review),
            "dismiss" => Ok(Self::Dismiss),
            "no_action" => Ok(Self::NoAction),
            other => Err(DomainError::Validation(format!(
                "unsupported recommended action '{other}'"
            ))),
        }
    }
}

/// Structured category explaining how an analysis item was derived.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceKind {
    ExactNormalizedText,
    LexicalTokenOverlap,
    SemanticRetrievalScore,
    CrossEncoderRelevance,
    SharedEntities,
    SharedTags,
    MatchedSubjectAttribute,
    DifferentFacetValues,
    SameSubjectDifferentContext,
    TemporalOverlapOrDisjoint,
    LineageRelationship,
    LifecycleState,
    ModelLimitationNotice,
}

impl EvidenceKind {
    /// Canonical lowercase evidence category label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExactNormalizedText => "exact_normalized_text",
            Self::LexicalTokenOverlap => "lexical_token_overlap",
            Self::SemanticRetrievalScore => "semantic_retrieval_score",
            Self::CrossEncoderRelevance => "cross_encoder_relevance",
            Self::SharedEntities => "shared_entities",
            Self::SharedTags => "shared_tags",
            Self::MatchedSubjectAttribute => "matched_subject_attribute",
            Self::DifferentFacetValues => "different_facet_values",
            Self::SameSubjectDifferentContext => "same_subject_different_context",
            Self::TemporalOverlapOrDisjoint => "temporal_overlap_or_disjoint",
            Self::LineageRelationship => "lineage_relationship",
            Self::LifecycleState => "lifecycle_state",
            Self::ModelLimitationNotice => "model_limitation_notice",
        }
    }
}

/// Auditable evidence entry attached to a candidate comparison result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisEvidence {
    pub kind: EvidenceKind,
    pub summary: String,
    pub score: Option<f64>,
    pub details: Value,
}

/// Retrieval-stage signals observed during candidate generation (optional for pure unit calls).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct PairRetrievalSignals {
    pub rrf_score: Option<f64>,
    pub dense_score: Option<f32>,
    pub sparse_score: Option<f32>,
    pub rerank_score: Option<f32>,
    pub retrieved_via_historical_store: bool,
}

/// Complete non-destructive comparison outcome between a target memory and one candidate memory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryPairAnalysis {
    pub candidate_memory_id: MemoryId,
    pub candidate_lifecycle_status: MemoryLifecycleStatus,
    pub candidate_lineage_id: MemoryId,
    pub candidate_version: i32,
    pub candidate_memory_type: MemoryType,
    pub candidate_source: String,
    pub candidate_recorded_at: DateTime<Utc>,
    pub candidate_valid_from: Option<DateTime<Utc>>,
    pub candidate_valid_until: Option<DateTime<Utc>>,
    pub candidate_content_preview: String,
    pub classification: MemoryComparisonClassification,
    pub confidence: AnalysisConfidence,
    pub reason: String,
    pub temporal_relationship: TemporalRelationship,
    pub recommended_action: RecommendedReviewAction,
    pub retrieval_signals: PairRetrievalSignals,
    pub lexical_similarity: f64,
    pub shared_entities: Vec<String>,
    pub shared_tags: Vec<String>,
    pub evidence: Vec<AnalysisEvidence>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextTemporalCue {
    None,
    Past,
    CurrentAssertion,
    TransitionShift,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ClaimProfile {
    subject: String,
    attribute_family: String,
    attribute_scope: Option<String>,
    value: String,
    negated: bool,
    temporal_cue: TextTemporalCue,
}

impl ClaimProfile {
    fn scoped_attribute(&self) -> String {
        match &self.attribute_scope {
            Some(scope) if !scope.is_empty() => format!("{}:{scope}", self.attribute_family),
            _ => self.attribute_family.clone(),
        }
    }
}

/// Analyzes one target memory against one candidate memory conservatively without mutating records.
pub fn analyze_memory_pair(
    target: &MemoryRecord,
    candidate: &MemoryRecord,
    signals: PairRetrievalSignals,
) -> MemoryPairAnalysis {
    let target_raw = target.content.as_str();
    let cand_raw = candidate.content.as_str();

    let norm_key_eq = normalize_dedup_key(target_raw) == normalize_dedup_key(cand_raw);
    let norm_cmp_eq = normalize_for_comparison(target_raw) == normalize_for_comparison(cand_raw);
    let exact_match = norm_key_eq || norm_cmp_eq;

    let lexical_similarity = compute_lexical_jaccard(target_raw, cand_raw);
    let target_entities = extract_metadata_labels(&target.metadata, "entities", false);
    let cand_entities = extract_metadata_labels(&candidate.metadata, "entities", false);
    let shared_entities = intersect_case_insensitive(&target_entities, &cand_entities);

    let target_tags = extract_metadata_labels(&target.metadata, "tags", true);
    let cand_tags = extract_metadata_labels(&candidate.metadata, "tags", true);
    let shared_tags = intersect_case_insensitive(&target_tags, &cand_tags);

    let temporal_relationship = determine_temporal_relationship(target, candidate);
    let mut evidence = build_base_evidence(
        target,
        candidate,
        signals,
        lexical_similarity,
        &shared_entities,
        &shared_tags,
        temporal_relationship,
        exact_match,
        norm_key_eq,
    );

    let outcome = if temporal_relationship == TemporalRelationship::LineageSuperseded {
        PairOutcome {
            classification: MemoryComparisonClassification::HistoricalChange,
            confidence: AnalysisConfidence::High,
            reason: "Records already belong to the same versioned memory lineage.".to_owned(),
            recommended_action: RecommendedReviewAction::PreserveBoth,
        }
    } else if exact_match {
        classify_exact_match(target, candidate, temporal_relationship, norm_key_eq)
    } else if let Some(claim_outcome) = classify_claim_profiles(
        target,
        candidate,
        temporal_relationship,
        lexical_similarity,
        &shared_entities,
        &mut evidence,
    ) {
        claim_outcome
    } else if let Some(meta_outcome) =
        classify_structured_metadata(target, candidate, temporal_relationship, &mut evidence)
    {
        meta_outcome
    } else {
        classify_lexical_semantic_fallback(
            target_raw,
            cand_raw,
            signals,
            temporal_relationship,
            lexical_similarity,
            &shared_entities,
            &shared_tags,
        )
    };

    build_analysis(
        candidate,
        signals,
        lexical_similarity,
        shared_entities,
        shared_tags,
        temporal_relationship,
        outcome.classification,
        outcome.confidence,
        &outcome.reason,
        outcome.recommended_action,
        evidence,
    )
}

struct PairOutcome {
    classification: MemoryComparisonClassification,
    confidence: AnalysisConfidence,
    reason: String,
    recommended_action: RecommendedReviewAction,
}

fn classify_exact_match(
    target: &MemoryRecord,
    candidate: &MemoryRecord,
    temporal_relationship: TemporalRelationship,
    norm_key_eq: bool,
) -> PairOutcome {
    if temporal_relationship == TemporalRelationship::DisjointPeriods {
        return PairOutcome {
            classification: MemoryComparisonClassification::HistoricalChange,
            confidence: AnalysisConfidence::High,
            reason: "Normalized content matches, but explicit valid-time windows are disjoint."
                .to_owned(),
            recommended_action: RecommendedReviewAction::PreserveBoth,
        };
    }
    if candidate.is_historical() || target.is_historical() {
        return PairOutcome {
            classification: MemoryComparisonClassification::PotentialDuplicate,
            confidence: AnalysisConfidence::Medium,
            reason: "Normalized content matches an existing historical or archived memory."
                .to_owned(),
            recommended_action: RecommendedReviewAction::PreserveBoth,
        };
    }
    let reason = if norm_key_eq {
        "Exact or whitespace/case-normalized duplicate content within active lifecycle."
    } else {
        "Normalized content matches after punctuation/whitespace normalization."
    };
    PairOutcome {
        classification: MemoryComparisonClassification::ExactDuplicate,
        confidence: AnalysisConfidence::High,
        reason: reason.to_owned(),
        recommended_action: RecommendedReviewAction::ConfirmDuplicate,
    }
}

fn classify_claim_profiles(
    target: &MemoryRecord,
    candidate: &MemoryRecord,
    temporal_relationship: TemporalRelationship,
    lexical_similarity: f64,
    shared_entities: &[String],
    evidence: &mut Vec<AnalysisEvidence>,
) -> Option<PairOutcome> {
    let tc = extract_claim_profile(target.content.as_str())?;
    let cc = extract_claim_profile(candidate.content.as_str())?;
    if tc.subject != cc.subject {
        return None;
    }
    if tc.attribute_family != cc.attribute_family {
        if !shared_entities.is_empty() || lexical_similarity >= 0.20 {
            return Some(PairOutcome {
                classification: MemoryComparisonClassification::RelatedInformation,
                confidence: AnalysisConfidence::Medium,
                reason: "Compatible facts covering distinct attributes of the same subject."
                    .to_owned(),
                recommended_action: RecommendedReviewAction::PreserveBoth,
            });
        }
        return None;
    }

    if tc.attribute_scope != cc.attribute_scope {
        evidence.push(AnalysisEvidence {
            kind: EvidenceKind::SameSubjectDifferentContext,
            summary: format!(
                "Same subject '{}' and attribute family '{}' apply to different contexts ('{}' vs '{}').",
                tc.subject,
                tc.attribute_family,
                tc.attribute_scope.as_deref().unwrap_or("general"),
                cc.attribute_scope.as_deref().unwrap_or("general"),
            ),
            score: None,
            details: json!({
                "subject": tc.subject,
                "attribute_family": tc.attribute_family,
                "target_scope": tc.attribute_scope,
                "candidate_scope": cc.attribute_scope,
            }),
        });
        return Some(PairOutcome {
            classification: MemoryComparisonClassification::RelatedInformation,
            confidence: AnalysisConfidence::Medium,
            reason: "Compatible statements for different contexts or scopes rather than a contradiction."
                .to_owned(),
            recommended_action: RecommendedReviewAction::PreserveBoth,
        });
    }

    if tc.value == cc.value && tc.negated == cc.negated {
        return Some(classify_equivalent_claim(
            &tc,
            &cc,
            temporal_relationship,
            lexical_similarity,
            evidence,
        ));
    }

    evidence.push(AnalysisEvidence {
        kind: EvidenceKind::DifferentFacetValues,
        summary: format!(
            "Same subject '{}' and attribute '{}' with different values/polarity.",
            tc.subject,
            tc.scoped_attribute(),
        ),
        score: None,
        details: json!({
            "subject": tc.subject,
            "attribute": tc.scoped_attribute(),
            "target_negated": tc.negated,
            "candidate_negated": cc.negated,
            "target_temporal_cue": format!("{:?}", tc.temporal_cue),
            "candidate_temporal_cue": format!("{:?}", cc.temporal_cue),
        }),
    });

    Some(classify_incompatible_attribute_values(
        target,
        candidate,
        &tc,
        &cc,
        temporal_relationship,
        evidence,
    ))
}

fn classify_equivalent_claim(
    tc: &ClaimProfile,
    cc: &ClaimProfile,
    temporal_relationship: TemporalRelationship,
    lexical_similarity: f64,
    evidence: &mut Vec<AnalysisEvidence>,
) -> PairOutcome {
    evidence.push(AnalysisEvidence {
        kind: EvidenceKind::MatchedSubjectAttribute,
        summary: format!(
            "Both memories express equivalent '{}' claim with value '{}'.",
            tc.scoped_attribute(),
            tc.value
        ),
        score: Some(lexical_similarity),
        details: json!({
            "subject": tc.subject,
            "attribute": tc.scoped_attribute(),
            "value": tc.value,
        }),
    });
    if temporal_relationship == TemporalRelationship::DisjointPeriods {
        return PairOutcome {
            classification: MemoryComparisonClassification::HistoricalChange,
            confidence: AnalysisConfidence::High,
            reason: "Equivalent claim appears in disjoint valid-time periods.".to_owned(),
            recommended_action: RecommendedReviewAction::PreserveBoth,
        };
    }
    let confidence = if tc.temporal_cue == cc.temporal_cue {
        AnalysisConfidence::Medium
    } else {
        AnalysisConfidence::Low
    };
    PairOutcome {
        classification: MemoryComparisonClassification::SemanticDuplicate,
        confidence,
        reason: "Different phrasing expresses the same subject, attribute, and value.".to_owned(),
        recommended_action: RecommendedReviewAction::Review,
    }
}

fn classify_structured_metadata(
    target: &MemoryRecord,
    candidate: &MemoryRecord,
    temporal_relationship: TemporalRelationship,
    evidence: &mut Vec<AnalysisEvidence>,
) -> Option<PairOutcome> {
    let (key, val_a, val_b) = conflicting_structured_metadata(target, candidate)?;
    evidence.push(AnalysisEvidence {
        kind: EvidenceKind::DifferentFacetValues,
        summary: format!("Structured metadata attribute '{key}' differs across records."),
        score: None,
        details: json!({ "attribute": key, "target_value": val_a, "candidate_value": val_b }),
    });
    if temporal_relationship == TemporalRelationship::DisjointPeriods
        || candidate.is_historical()
        || target.is_historical()
    {
        return Some(PairOutcome {
            classification: MemoryComparisonClassification::HistoricalChange,
            confidence: AnalysisConfidence::Medium,
            reason: "Structured attribute differs across historical or disjoint temporal state."
                .to_owned(),
            recommended_action: RecommendedReviewAction::PreserveBoth,
        });
    }
    Some(PairOutcome {
        classification: MemoryComparisonClassification::PotentialConflict,
        confidence: AnalysisConfidence::Medium,
        reason: "Structured metadata attribute carries differing values; review whether a new version is needed."
            .to_owned(),
        recommended_action: RecommendedReviewAction::Review,
    })
}

fn classify_lexical_semantic_fallback(
    target_raw: &str,
    cand_raw: &str,
    signals: PairRetrievalSignals,
    temporal_relationship: TemporalRelationship,
    lexical_similarity: f64,
    shared_entities: &[String],
    shared_tags: &[String],
) -> PairOutcome {
    let semantic_high = signals.dense_score.is_some_and(|s| s >= 0.78);
    let semantic_moderate = signals.dense_score.is_some_and(|s| s >= 0.55);
    let differing_distinguishing_tokens =
        has_differing_distinguishing_tokens(target_raw, cand_raw, shared_entities);

    if lexical_similarity >= 0.72 && !differing_distinguishing_tokens {
        if temporal_relationship == TemporalRelationship::DisjointPeriods {
            return PairOutcome {
                classification: MemoryComparisonClassification::HistoricalChange,
                confidence: AnalysisConfidence::Medium,
                reason: "High lexical similarity spans disjoint valid-time windows.".to_owned(),
                recommended_action: RecommendedReviewAction::PreserveBoth,
            };
        }
        return PairOutcome {
            classification: MemoryComparisonClassification::SemanticDuplicate,
            confidence: AnalysisConfidence::Medium,
            reason: "Very high lexical overlap with matching distinguishing tokens and compatible timeline."
                .to_owned(),
            recommended_action: RecommendedReviewAction::Review,
        };
    }

    if lexical_similarity >= 0.50
        && !differing_distinguishing_tokens
        && (!shared_entities.is_empty() || semantic_high)
    {
        return PairOutcome {
            classification: MemoryComparisonClassification::PotentialDuplicate,
            confidence: AnalysisConfidence::Low,
            reason: "Substantial lexical and entity overlap detected; manual review recommended before consolidating."
                .to_owned(),
            recommended_action: RecommendedReviewAction::Review,
        };
    }

    if !shared_entities.is_empty()
        || !shared_tags.is_empty()
        || (lexical_similarity >= 0.25 && semantic_moderate)
    {
        return PairOutcome {
            classification: MemoryComparisonClassification::RelatedInformation,
            confidence: AnalysisConfidence::Medium,
            reason:
                "Shared topic, entities, or tags without evidence of duplication or contradiction."
                    .to_owned(),
            recommended_action: RecommendedReviewAction::PreserveBoth,
        };
    }

    if semantic_high || lexical_similarity >= 0.30 {
        return PairOutcome {
            classification: MemoryComparisonClassification::InsufficientEvidence,
            confidence: AnalysisConfidence::Uncertain,
            reason: "Semantic or partial lexical similarity without deterministic attribute/NLI evidence."
                .to_owned(),
            recommended_action: RecommendedReviewAction::Review,
        };
    }

    PairOutcome {
        classification: MemoryComparisonClassification::Unrelated,
        confidence: AnalysisConfidence::Low,
        reason: "No meaningful lexical, entity, attribute, or high semantic overlap found."
            .to_owned(),
        recommended_action: RecommendedReviewAction::NoAction,
    }
}

fn classify_incompatible_attribute_values(
    target: &MemoryRecord,
    candidate: &MemoryRecord,
    tc: &ClaimProfile,
    cc: &ClaimProfile,
    temporal_relationship: TemporalRelationship,
    evidence: &mut Vec<AnalysisEvidence>,
) -> PairOutcome {
    if temporal_relationship == TemporalRelationship::DisjointPeriods {
        return PairOutcome {
            classification: MemoryComparisonClassification::HistoricalChange,
            confidence: AnalysisConfidence::High,
            reason: "Different attribute values occur in explicitly disjoint valid-time periods."
                .to_owned(),
            recommended_action: RecommendedReviewAction::PreserveBoth,
        };
    }

    if candidate.is_historical() || target.is_historical() {
        return PairOutcome {
            classification: MemoryComparisonClassification::HistoricalChange,
            confidence: AnalysisConfidence::Medium,
            reason: "Different attribute values compare an active memory with a superseded or archived memory."
                .to_owned(),
            recommended_action: RecommendedReviewAction::PreserveBoth,
        };
    }

    let one_is_past_cue = (tc.temporal_cue == TextTemporalCue::Past
        && cc.temporal_cue != TextTemporalCue::Past)
        || (cc.temporal_cue == TextTemporalCue::Past && tc.temporal_cue != TextTemporalCue::Past);
    if one_is_past_cue {
        evidence.push(AnalysisEvidence {
            kind: EvidenceKind::TemporalOverlapOrDisjoint,
            summary: "One memory contains an explicit past-tense/historical marker (e.g., 'used to', 'previously', 'formerly').".to_owned(),
            score: None,
            details: json!({
                "explicit_valid_dates_present": target.valid_from.is_some()
                    || target.valid_until.is_some()
                    || candidate.valid_from.is_some()
                    || candidate.valid_until.is_some(),
            }),
        });
        return PairOutcome {
            classification: MemoryComparisonClassification::HistoricalChange,
            confidence: AnalysisConfidence::Medium,
            reason: "Past-tense phrasing suggests a historical state versus a current fact; exact validity dates should be verified."
                .to_owned(),
            recommended_action: RecommendedReviewAction::CreateNewVersion,
        };
    }

    // Explicit preference transition ("I prefer Python..." followed later by "I now prefer Rust...")
    // when at most one carries a TransitionShift cue on a preference attribute.
    let target_is_shift = tc.temporal_cue == TextTemporalCue::TransitionShift
        && cc.temporal_cue == TextTemporalCue::None
        && target.recorded_at >= candidate.recorded_at;
    let cand_is_shift = cc.temporal_cue == TextTemporalCue::TransitionShift
        && tc.temporal_cue == TextTemporalCue::None
        && candidate.recorded_at >= target.recorded_at;
    if tc.attribute_family == "preference" && (target_is_shift || cand_is_shift) {
        evidence.push(AnalysisEvidence {
            kind: EvidenceKind::TemporalOverlapOrDisjoint,
            summary: "Newer preference includes transition marker ('now') without explicit valid_from/valid_until dates; treated as candidate preference change."
                .to_owned(),
            score: None,
            details: json!({
                "target_recorded_at": target.recorded_at,
                "candidate_recorded_at": candidate.recorded_at,
                "temporal_relationship": temporal_relationship,
            }),
        });
        return PairOutcome {
            classification: MemoryComparisonClassification::HistoricalChange,
            confidence: AnalysisConfidence::Medium,
            reason: "Temporal preference transition marker ('now') indicates a possible evolution; explicit dates are missing so review/versioning is recommended."
                .to_owned(),
            recommended_action: RecommendedReviewAction::CreateNewVersion,
        };
    }

    let (confidence, temporal_note) = match temporal_relationship {
        TemporalRelationship::SamePeriod | TemporalRelationship::OverlappingPeriods => (
            AnalysisConfidence::Medium,
            "Explicit valid-time periods overlap.",
        ),
        TemporalRelationship::Unknown => (
            AnalysisConfidence::Uncertain,
            "Valid-time dates are unknown; this may reflect either an unversioned change over time or an active conflict.",
        ),
        _ => (AnalysisConfidence::Medium, "Potential value mismatch."),
    };

    PairOutcome {
        classification: MemoryComparisonClassification::PotentialConflict,
        confidence,
        reason: format!(
            "Same {} topic ('{}') with different stated values. {temporal_note}",
            tc.attribute_family,
            tc.scoped_attribute()
        ),
        recommended_action: if target.is_active() && candidate.is_active() {
            RecommendedReviewAction::Review
        } else {
            RecommendedReviewAction::PreserveBoth
        },
    }
}

/// Computes deterministic temporal relationship without fabricating unknown dates.
#[must_use]
pub fn determine_temporal_relationship(
    target: &MemoryRecord,
    candidate: &MemoryRecord,
) -> TemporalRelationship {
    if target.id != candidate.id
        && (target.lineage_id == candidate.lineage_id
            || target.supersedes_memory_id == Some(candidate.id)
            || candidate.supersedes_memory_id == Some(target.id)
            || target.superseded_by_memory_id == Some(candidate.id)
            || candidate.superseded_by_memory_id == Some(target.id))
    {
        return TemporalRelationship::LineageSuperseded;
    }

    if let (Some(a_from), Some(a_until), Some(b_from), Some(b_until)) = (
        target.valid_from,
        target.valid_until,
        candidate.valid_from,
        candidate.valid_until,
    ) {
        if a_from == b_from && a_until == b_until {
            return TemporalRelationship::SamePeriod;
        }
        if a_until <= b_from || b_until <= a_from {
            return TemporalRelationship::DisjointPeriods;
        }
        return TemporalRelationship::OverlappingPeriods;
    }

    // Half-bounded disjoint check: e.g. A ended strictly before/at B started, or vice versa.
    if let (Some(a_until), Some(b_from)) = (target.valid_until, candidate.valid_from)
        && a_until <= b_from
    {
        return TemporalRelationship::DisjointPeriods;
    }
    if let (Some(b_until), Some(a_from)) = (candidate.valid_until, target.valid_from)
        && b_until <= a_from
    {
        return TemporalRelationship::DisjointPeriods;
    }

    if target.valid_from.is_some()
        && candidate.valid_from.is_some()
        && target.valid_until.is_none()
        && candidate.valid_until.is_none()
    {
        // Two open-ended valid periods overlap from the later valid_from onward.
        if target.valid_from == candidate.valid_from {
            return TemporalRelationship::SamePeriod;
        }
        return TemporalRelationship::OverlappingPeriods;
    }

    if candidate.is_historical() || target.is_historical() {
        return TemporalRelationship::HistoricalArchived;
    }

    TemporalRelationship::Unknown
}

#[allow(clippy::too_many_arguments)]
fn build_base_evidence(
    target: &MemoryRecord,
    candidate: &MemoryRecord,
    signals: PairRetrievalSignals,
    lexical_similarity: f64,
    shared_entities: &[String],
    shared_tags: &[String],
    temporal_relationship: TemporalRelationship,
    exact_match: bool,
    norm_key_eq: bool,
) -> Vec<AnalysisEvidence> {
    let mut evidence = Vec::new();
    if exact_match {
        evidence.push(AnalysisEvidence {
            kind: EvidenceKind::ExactNormalizedText,
            summary: if norm_key_eq {
                "Normalized lowercase/whitespace content is identical.".to_owned()
            } else {
                "Content is identical after whitespace, case, and trailing punctuation normalization."
                    .to_owned()
            },
            score: Some(1.0),
            details: json!({
                "raw_identical": target.content.as_str() == candidate.content.as_str(),
                "whitespace_case_identical": norm_key_eq,
            }),
        });
    }

    evidence.push(AnalysisEvidence {
        kind: EvidenceKind::LexicalTokenOverlap,
        summary: format!("Meaningful-token Jaccard overlap is {lexical_similarity:.3}."),
        score: Some(lexical_similarity),
        details: json!({ "jaccard": lexical_similarity }),
    });

    if signals.dense_score.is_some()
        || signals.sparse_score.is_some()
        || signals.rrf_score.is_some()
    {
        evidence.push(AnalysisEvidence {
            kind: EvidenceKind::SemanticRetrievalScore,
            summary: "Candidate surfaced via M03 hybrid Qdrant retrieval.".to_owned(),
            score: signals.dense_score.map(f64::from).or(signals.rrf_score),
            details: json!({
                "dense_score": signals.dense_score,
                "sparse_score": signals.sparse_score,
                "rrf_score": signals.rrf_score,
                "retrieved_via_historical_store": signals.retrieved_via_historical_store,
            }),
        });
    }

    if let Some(rerank) = signals.rerank_score {
        evidence.push(AnalysisEvidence {
            kind: EvidenceKind::CrossEncoderRelevance,
            summary: format!("M04 cross-encoder relevance score is {rerank:.4}."),
            score: Some(f64::from(rerank)),
            details: json!({ "rerank_score": rerank }),
        });
    }

    if !shared_entities.is_empty() {
        evidence.push(AnalysisEvidence {
            kind: EvidenceKind::SharedEntities,
            summary: format!("Shared metadata entities: {}", shared_entities.join(", ")),
            score: None,
            details: json!({ "entities": shared_entities }),
        });
    }

    if !shared_tags.is_empty() {
        evidence.push(AnalysisEvidence {
            kind: EvidenceKind::SharedTags,
            summary: format!("Shared metadata tags: {}", shared_tags.join(", ")),
            score: None,
            details: json!({ "tags": shared_tags }),
        });
    }

    evidence.push(AnalysisEvidence {
        kind: EvidenceKind::LifecycleState,
        summary: format!(
            "Target lifecycle='{}' (v{}), candidate lifecycle='{}' (v{}).",
            target.lifecycle_status, target.version, candidate.lifecycle_status, candidate.version
        ),
        score: None,
        details: json!({
            "target_lifecycle": target.lifecycle_status.as_str(),
            "target_version": target.version,
            "candidate_lifecycle": candidate.lifecycle_status.as_str(),
            "candidate_version": candidate.version,
            "temporal_relationship": temporal_relationship,
        }),
    });

    if signals.dense_score.is_some() || signals.rerank_score.is_some() {
        evidence.push(AnalysisEvidence {
            kind: EvidenceKind::ModelLimitationNotice,
            summary: "BGE-M3 similarity and BGE-Reranker scores measure topical relevance rather than NLI factual contradiction."
                .to_owned(),
            score: None,
            details: json!({ "nli_model_configured": false }),
        });
    }

    evidence
}

#[allow(clippy::too_many_arguments)]
fn build_analysis(
    candidate: &MemoryRecord,
    signals: PairRetrievalSignals,
    lexical_similarity: f64,
    shared_entities: Vec<String>,
    shared_tags: Vec<String>,
    temporal_relationship: TemporalRelationship,
    classification: MemoryComparisonClassification,
    confidence: AnalysisConfidence,
    reason: &str,
    recommended_action: RecommendedReviewAction,
    evidence: Vec<AnalysisEvidence>,
) -> MemoryPairAnalysis {
    MemoryPairAnalysis {
        candidate_memory_id: candidate.id,
        candidate_lifecycle_status: candidate.lifecycle_status,
        candidate_lineage_id: candidate.lineage_id,
        candidate_version: candidate.version,
        candidate_memory_type: candidate.memory_type,
        candidate_source: candidate.source.clone(),
        candidate_recorded_at: candidate.recorded_at,
        candidate_valid_from: candidate.valid_from,
        candidate_valid_until: candidate.valid_until,
        candidate_content_preview: truncate_preview(candidate.content.as_str(), 180),
        classification,
        confidence,
        reason: reason.to_owned(),
        temporal_relationship,
        recommended_action,
        retrieval_signals: signals,
        lexical_similarity,
        shared_entities,
        shared_tags,
        evidence,
    }
}

/// Normalizes text for conservative equality checks (lowercase, single spaces, trimmed sentence punctuation).
#[must_use]
pub fn normalize_for_comparison(content: &str) -> String {
    normalize_dedup_key(content)
        .trim_end_matches(['.', '!', '?', ';'])
        .trim()
        .to_owned()
}

fn truncate_preview(content: &str, max_chars: usize) -> String {
    let trimmed = content.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_owned()
    } else {
        let mut out: String = trimmed.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

fn compute_lexical_jaccard(a: &str, b: &str) -> f64 {
    let ta = tokenize_meaningful(a);
    let tb = tokenize_meaningful(b);
    if ta.is_empty() && tb.is_empty() {
        return 1.0;
    }
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let inter = ta.intersection(&tb).count();
    let union = ta.union(&tb).count();
    if union == 0 {
        0.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        {
            inter as f64 / union as f64
        }
    }
}

fn tokenize_meaningful(text: &str) -> HashSet<String> {
    const STOPWORDS: &[&str] = &[
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "he",
        "her", "hers", "his", "i", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or",
        "our", "she", "so", "that", "the", "their", "them", "they", "this", "to", "us", "was",
        "we", "were", "with", "you", "your",
    ];
    text.split(|c: char| !c.is_alphanumeric())
        .map(str::to_ascii_lowercase)
        .filter(|tok| tok.len() >= 2 && !STOPWORDS.contains(&tok.as_str()))
        .collect()
}

fn has_differing_distinguishing_tokens(a: &str, b: &str, shared_entities: &[String]) -> bool {
    let shared_lower: HashSet<String> = shared_entities
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let nums_a = extract_numeric_tokens(a);
    let nums_b = extract_numeric_tokens(b);
    if nums_a != nums_b {
        return true;
    }
    let neg_a = contains_negation_token(a);
    let neg_b = contains_negation_token(b);
    if neg_a != neg_b {
        return true;
    }
    let ta = tokenize_meaningful(a);
    let tb = tokenize_meaningful(b);
    let only_a: Vec<&String> = ta
        .difference(&tb)
        .filter(|tok| !shared_lower.contains(*tok))
        .collect();
    let only_b: Vec<&String> = tb
        .difference(&ta)
        .filter(|tok| !shared_lower.contains(*tok))
        .collect();
    // If both sentences have symmetric short differing nouns (e.g., Monday vs Tuesday, CityA vs CityB)
    // when total tokens are small, treat as differing rather than semantic duplicate.
    !only_a.is_empty()
        && !only_b.is_empty()
        && (only_a.len() == only_b.len() && only_a.len() <= 2 && ta.len() <= 8)
}

fn extract_numeric_tokens(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|tok| !tok.is_empty() && tok.chars().all(|c| c.is_ascii_digit()))
        .map(str::to_owned)
        .collect()
}

fn contains_negation_token(text: &str) -> bool {
    text.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .any(|raw| {
            matches!(
                raw.to_ascii_lowercase().as_str(),
                "not"
                    | "never"
                    | "no"
                    | "don't"
                    | "doesn't"
                    | "didn't"
                    | "isn't"
                    | "aren't"
                    | "won't"
                    | "cannot"
                    | "can't"
            )
        })
}

fn extract_metadata_labels(metadata: &Value, key: &str, lowercase: bool) -> Vec<String> {
    let Some(arr) = metadata.get(key).and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(Value::as_str)
        .map(|s| {
            let trimmed = s.trim();
            if lowercase {
                trimmed.to_ascii_lowercase()
            } else {
                trimmed.to_owned()
            }
        })
        .filter(|s| !s.is_empty())
        .collect()
}

fn intersect_case_insensitive(a: &[String], b: &[String]) -> Vec<String> {
    let b_set: HashSet<String> = b.iter().map(|s| s.to_ascii_lowercase()).collect();
    let mut seen = HashSet::new();
    let mut shared = Vec::new();
    for item in a {
        let lower = item.to_ascii_lowercase();
        if b_set.contains(&lower) && seen.insert(lower) {
            shared.push(item.clone());
        }
    }
    shared
}

fn conflicting_structured_metadata(
    target: &MemoryRecord,
    candidate: &MemoryRecord,
) -> Option<(String, String, String)> {
    const IGNORED_KEYS: &[&str] = &["entities", "tags", "extracted_by", "source_kind"];
    let obj_a = target.metadata.as_object()?;
    let obj_b = candidate.metadata.as_object()?;
    for (key, val_a) in obj_a {
        if IGNORED_KEYS.contains(&key.as_str()) {
            continue;
        }
        let Some(str_a) = val_a.as_str().map(normalize_for_comparison) else {
            continue;
        };
        if str_a.is_empty() {
            continue;
        }
        if let Some(str_b) = obj_b
            .get(key)
            .and_then(Value::as_str)
            .map(normalize_for_comparison)
            && !str_b.is_empty()
            && str_a != str_b
        {
            return Some((key.clone(), str_a, str_b));
        }
    }
    None
}

/// Deterministically extracts `(subject, attribute_family, optional_scope, value)` for conservative comparison.
fn extract_claim_profile(content: &str) -> Option<ClaimProfile> {
    let normalized = normalize_for_comparison(content);
    let (subject, rest) = parse_subject_and_predicate(&normalized)?;
    let (negated, rest) = strip_negation_prefix(&rest);
    let (temporal_cue, body) = detect_and_strip_temporal_cue(&rest);

    // 1. Preference patterns
    if let Some((value, scope)) =
        strip_prefix_and_for(&body, "prefer ").or_else(|| strip_prefix_and_for(&body, "like "))
    {
        return Some(ClaimProfile {
            subject,
            attribute_family: "preference".to_owned(),
            attribute_scope: scope.as_deref().map(canonicalize_scope),
            value: clean_value(&value),
            negated,
            temporal_cue,
        });
    }
    if let Some((scope_part, value)) = strip_favorite_pattern(&body) {
        return Some(ClaimProfile {
            subject,
            attribute_family: "preference".to_owned(),
            attribute_scope: scope_part.map(|s| canonicalize_scope(&s)),
            value: clean_value(&value),
            negated,
            temporal_cue,
        });
    }

    // 2. Tool / usage patterns ("use X for Y")
    if let Some((value, scope)) = strip_prefix_and_for(&body, "use ") {
        return Some(ClaimProfile {
            subject,
            attribute_family: "usage".to_owned(),
            attribute_scope: scope.as_deref().map(canonicalize_scope),
            value: clean_value(&value),
            negated,
            temporal_cue,
        });
    }

    // 3. Residence / location patterns
    for prefix in [
        "live in ",
        "lives in ",
        "lived in ",
        "am based in ",
        "is based in ",
        "based in ",
        "moved to ",
    ] {
        if let Some(val) = body.strip_prefix(prefix) {
            return Some(ClaimProfile {
                subject,
                attribute_family: "residence".to_owned(),
                attribute_scope: None,
                value: clean_value(val),
                negated,
                temporal_cue,
            });
        }
    }

    // 4. Role / occupation patterns
    for prefix in [
        "current role is ",
        "role is ",
        "work as ",
        "works as ",
        "worked as ",
    ] {
        if let Some(val) = body.strip_prefix(prefix) {
            return Some(ClaimProfile {
                subject,
                attribute_family: "role".to_owned(),
                attribute_scope: None,
                value: clean_value(val),
                negated,
                temporal_cue,
            });
        }
    }

    // Explicit "am/is a <role>" vs general "am/is <predicate>"
    for prefix in ["am ", "is ", "was "] {
        if let Some(val) = body.strip_prefix(prefix) {
            let clean = clean_value(val);
            if !clean.is_empty() {
                let family = if is_known_role_value(&clean) {
                    "role"
                } else {
                    "state"
                };
                return Some(ClaimProfile {
                    subject,
                    attribute_family: family.to_owned(),
                    attribute_scope: None,
                    value: clean,
                    negated,
                    temporal_cue,
                });
            }
        }
    }

    None
}

fn parse_subject_and_predicate(normalized: &str) -> Option<(String, String)> {
    for prefix in ["i ", "my "] {
        if let Some(rest) = normalized.strip_prefix(prefix) {
            return Some(("self".to_owned(), rest.trim().to_owned()));
        }
    }
    for prefix in ["the user's ", "user's ", "the user ", "user "] {
        if let Some(rest) = normalized.strip_prefix(prefix) {
            return Some(("self".to_owned(), rest.trim().to_owned()));
        }
    }
    // Single-word named third-person subject followed by copula/verb (keeps Alice vs user distinct)
    let words: Vec<&str> = normalized.split_whitespace().collect();
    if words.len() >= 3
        && matches!(
            words[1],
            "is" | "was" | "lives" | "lived" | "works" | "worked" | "prefers" | "uses"
        )
    {
        let subject = words[0].trim_end_matches("'s").to_owned();
        let rest = words[1..].join(" ");
        return Some((subject, rest));
    }
    None
}

fn strip_negation_prefix(rest: &str) -> (bool, String) {
    for prefix in ["do not ", "don't ", "does not ", "doesn't ", "never "] {
        if let Some(tail) = rest.strip_prefix(prefix) {
            return (true, tail.trim().to_owned());
        }
    }
    for marker in ["am not ", "is not ", "was not "] {
        if let Some(tail) = rest.strip_prefix(marker) {
            let verb = marker.split_whitespace().next().unwrap_or("is");
            return (true, format!("{verb} {}", tail.trim()));
        }
    }
    (false, rest.to_owned())
}

fn detect_and_strip_temporal_cue(rest: &str) -> (TextTemporalCue, String) {
    let mut cue = TextTemporalCue::None;
    let mut out = rest.to_owned();

    for past in [
        "used to ",
        "previously ",
        "formerly ",
        "in the past ",
        "no longer ",
    ] {
        if let Some(stripped) = out.strip_prefix(past) {
            cue = TextTemporalCue::Past;
            out = stripped.trim().to_owned();
        }
    }
    if out.starts_with("was ") {
        cue = TextTemporalCue::Past;
    }

    if cue == TextTemporalCue::None {
        for shift in ["now ", "as of now "] {
            if let Some(stripped) = out.strip_prefix(shift) {
                cue = TextTemporalCue::TransitionShift;
                out = stripped.trim().to_owned();
            }
        }
    }

    if cue == TextTemporalCue::None {
        for curr in ["currently ", "at present "] {
            if let Some(stripped) = out.strip_prefix(curr) {
                cue = TextTemporalCue::CurrentAssertion;
                out = stripped.trim().to_owned();
            } else if out.contains(" currently ") {
                cue = TextTemporalCue::CurrentAssertion;
                out = out.replacen(" currently ", " ", 1);
            }
        }
        if out.starts_with("current ") {
            cue = TextTemporalCue::CurrentAssertion;
        }
    }

    (cue, out.trim().to_owned())
}

fn strip_prefix_and_for(body: &str, prefix: &str) -> Option<(String, Option<String>)> {
    let tail = body.strip_prefix(prefix)?;
    if let Some((val, scope)) = tail.split_once(" for ") {
        Some((val.trim().to_owned(), Some(scope.trim().to_owned())))
    } else {
        Some((tail.trim().to_owned(), None))
    }
}

fn strip_favorite_pattern(body: &str) -> Option<(Option<String>, String)> {
    let tail = body.strip_prefix("favorite ")?;
    let (lhs, rhs) = tail.split_once(" is ")?;
    let lhs_trimmed = lhs.trim();
    let scope = if lhs_trimmed.is_empty() {
        None
    } else {
        Some(lhs_trimmed.to_owned())
    };
    Some((scope, rhs.trim().to_owned()))
}

fn canonicalize_scope(scope: &str) -> String {
    let joined = scope
        .trim()
        .replace("programming language", "")
        .replace("language", "")
        .replace("services", "development")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("_");
    let mut trimmed: &str = &joined;
    for prefix in ["for_", "in_", "of_", "to_"] {
        if let Some(stripped) = trimmed.strip_prefix(prefix) {
            trimmed = stripped;
            break;
        }
    }
    if trimmed.is_empty() {
        "general".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn clean_value(raw: &str) -> String {
    let mut trimmed = raw.trim();
    for article in ["a ", "an ", "the "] {
        if let Some(stripped) = trimmed.strip_prefix(article) {
            trimmed = stripped;
            break;
        }
    }
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_known_role_value(val: &str) -> bool {
    matches!(
        val,
        "student"
            | "employee"
            | "engineer"
            | "software engineer"
            | "architect"
            | "researcher"
            | "developer"
    )
}

/// Deterministic sort order for analysis outputs (conflicts & duplicates first, unrelated last).
pub fn sort_pair_analyses(analyses: &mut [MemoryPairAnalysis]) {
    analyses.sort_by(|a, b| {
        a.classification
            .review_priority()
            .cmp(&b.classification.review_priority())
            .then_with(|| {
                b.retrieval_signals
                    .dense_score
                    .partial_cmp(&a.retrieval_signals.dense_score)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| {
                b.lexical_similarity
                    .partial_cmp(&a.lexical_similarity)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| {
                a.candidate_memory_id
                    .as_uuid()
                    .cmp(&b.candidate_memory_id.as_uuid())
            })
    });
}

/// Summary counts broken down by classification for quick inspection without scanning every item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AnalysisClassificationSummary {
    pub exact_duplicates: usize,
    pub semantic_duplicates: usize,
    pub potential_duplicates: usize,
    pub potential_conflicts: usize,
    pub historical_changes: usize,
    pub related_information: usize,
    pub insufficient_evidence: usize,
    pub unrelated: usize,
}

impl AnalysisClassificationSummary {
    /// Aggregates classification counts from a slice of pair analyses.
    #[must_use]
    pub fn from_analyses(items: &[MemoryPairAnalysis]) -> Self {
        let mut out = Self::default();
        for item in items {
            match item.classification {
                MemoryComparisonClassification::ExactDuplicate => out.exact_duplicates += 1,
                MemoryComparisonClassification::SemanticDuplicate => out.semantic_duplicates += 1,
                MemoryComparisonClassification::PotentialDuplicate => out.potential_duplicates += 1,
                MemoryComparisonClassification::PotentialConflict => out.potential_conflicts += 1,
                MemoryComparisonClassification::HistoricalChange => out.historical_changes += 1,
                MemoryComparisonClassification::RelatedInformation => out.related_information += 1,
                MemoryComparisonClassification::InsufficientEvidence => {
                    out.insufficient_evidence += 1;
                }
                MemoryComparisonClassification::Unrelated => out.unrelated += 1,
            }
        }
        out
    }
}

/// Helper to summarize shared metadata keys or detect duplicate candidate IDs cleanly.
#[must_use]
pub fn deduplicate_candidate_records(records: Vec<MemoryRecord>) -> Vec<MemoryRecord> {
    let mut seen: HashSet<MemoryId> = HashSet::with_capacity(records.len());
    let mut out = Vec::with_capacity(records.len());
    for record in records {
        if seen.insert(record.id) {
            out.push(record);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use chrono::Duration as ChronoDuration;
    use serde_json::json;

    use super::*;
    use crate::memory::{NewMemoryRecord, NewVersionInput};

    fn make_memory(content: &str, memory_type: MemoryType) -> MemoryRecord {
        MemoryRecord::new(NewMemoryRecord {
            memory_type,
            content: content.to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.7,
            confidence: 0.9,
            metadata: json!({}),
        })
        .unwrap()
    }

    #[test]
    fn detects_exact_and_normalized_duplicates() {
        let m1 = make_memory(
            "I prefer Rust for backend development.",
            MemoryType::Preference,
        );
        let m2_exact = make_memory(
            "I prefer Rust for backend development.",
            MemoryType::Preference,
        );
        let m3_norm = make_memory(
            "  i prefer   rust for backend development ",
            MemoryType::Preference,
        );

        let exact_res = analyze_memory_pair(&m1, &m2_exact, PairRetrievalSignals::default());
        assert_eq!(
            exact_res.classification,
            MemoryComparisonClassification::ExactDuplicate
        );
        assert_eq!(exact_res.confidence, AnalysisConfidence::High);
        assert_eq!(
            exact_res.recommended_action,
            RecommendedReviewAction::ConfirmDuplicate
        );

        let norm_res = analyze_memory_pair(&m1, &m3_norm, PairRetrievalSignals::default());
        assert_eq!(
            norm_res.classification,
            MemoryComparisonClassification::ExactDuplicate
        );
        assert_eq!(norm_res.confidence, AnalysisConfidence::High);
        assert!(
            norm_res
                .evidence
                .iter()
                .any(|e| e.kind == EvidenceKind::ExactNormalizedText)
        );
    }

    #[test]
    fn normalized_text_with_disjoint_valid_times_is_historical_change_not_duplicate() {
        let past_from = Utc::now() - ChronoDuration::days(60);
        let past_until = Utc::now() - ChronoDuration::days(30);
        let curr_from = Utc::now() - ChronoDuration::days(10);

        let m_old = make_memory("User lives in Chennai.", MemoryType::Fact)
            .with_valid_time(Some(past_from), Some(past_until))
            .unwrap();
        let m_new = make_memory("User lives in Chennai.", MemoryType::Fact)
            .with_valid_time(Some(curr_from), None)
            .unwrap();

        let res = analyze_memory_pair(&m_new, &m_old, PairRetrievalSignals::default());
        assert_eq!(
            res.temporal_relationship,
            TemporalRelationship::DisjointPeriods
        );
        assert_eq!(
            res.classification,
            MemoryComparisonClassification::HistoricalChange
        );
        assert_eq!(
            res.recommended_action,
            RecommendedReviewAction::PreserveBoth
        );
    }

    #[test]
    fn detects_semantic_duplicate_from_equivalent_claim_without_mutating() {
        let a = make_memory(
            "My favorite programming language for backend development is Rust.",
            MemoryType::Preference,
        );
        let b = make_memory(
            "I prefer Rust for backend development.",
            MemoryType::Preference,
        );
        let res = analyze_memory_pair(
            &a,
            &b,
            PairRetrievalSignals {
                dense_score: Some(0.91),
                ..Default::default()
            },
        );
        assert_eq!(
            res.classification,
            MemoryComparisonClassification::SemanticDuplicate
        );
        assert_ne!(res.confidence, AnalysisConfidence::High);
    }

    #[test]
    fn distinguishes_compatible_context_usage_from_conflict() {
        let rust_backend = make_memory("I use Rust for backend development.", MemoryType::Fact);
        let python_ml = make_memory("I use Python for machine learning.", MemoryType::Fact);

        let res = analyze_memory_pair(
            &rust_backend,
            &python_ml,
            PairRetrievalSignals {
                dense_score: Some(0.84),
                ..Default::default()
            },
        );
        assert_eq!(
            res.classification,
            MemoryComparisonClassification::RelatedInformation
        );
        assert_eq!(
            res.recommended_action,
            RecommendedReviewAction::PreserveBoth
        );
        assert!(
            res.evidence
                .iter()
                .any(|e| e.kind == EvidenceKind::SameSubjectDifferentContext)
        );
    }

    #[test]
    fn detects_potential_conflicts_with_honest_unknown_temporal_uncertainty() {
        let city_a = make_memory("User lives in City A.", MemoryType::Fact);
        let city_b = make_memory("User currently lives in City B.", MemoryType::Fact);
        let city_res = analyze_memory_pair(&city_b, &city_a, PairRetrievalSignals::default());
        assert_eq!(
            city_res.classification,
            MemoryComparisonClassification::PotentialConflict
        );
        assert_eq!(
            city_res.temporal_relationship,
            TemporalRelationship::Unknown
        );
        assert_eq!(city_res.confidence, AnalysisConfidence::Uncertain);

        let role_student = make_memory("User's current role is student.", MemoryType::Fact);
        let role_employee = make_memory("User's current role is employee.", MemoryType::Fact);
        let role_res = analyze_memory_pair(
            &role_employee,
            &role_student,
            PairRetrievalSignals::default(),
        );
        assert_eq!(
            role_res.classification,
            MemoryComparisonClassification::PotentialConflict
        );
    }

    #[test]
    fn detects_temporal_preference_change_and_lineage_history_accurately() {
        let mut old_pref = make_memory(
            "I prefer Python for backend development.",
            MemoryType::Preference,
        );
        old_pref.recorded_at = Utc::now() - ChronoDuration::days(5);

        let mut new_pref = make_memory(
            "I now prefer Rust for backend development.",
            MemoryType::Preference,
        );
        new_pref.recorded_at = Utc::now();

        let change_res = analyze_memory_pair(&new_pref, &old_pref, PairRetrievalSignals::default());
        assert_eq!(
            change_res.classification,
            MemoryComparisonClassification::HistoricalChange
        );
        assert_eq!(
            change_res.temporal_relationship,
            TemporalRelationship::Unknown
        );
        assert_eq!(
            change_res.recommended_action,
            RecommendedReviewAction::CreateNewVersion
        );

        // Already superseded lineage pair:
        let active_v2 = old_pref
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
                supersession_reason: Some("preference changed".to_owned()),
            })
            .unwrap();
        let lineage_res =
            analyze_memory_pair(&active_v2, &old_pref, PairRetrievalSignals::default());
        assert_eq!(
            lineage_res.temporal_relationship,
            TemporalRelationship::LineageSuperseded
        );
        assert_eq!(
            lineage_res.classification,
            MemoryComparisonClassification::HistoricalChange
        );
        assert_eq!(lineage_res.confidence, AnalysisConfidence::High);
    }

    #[test]
    fn high_dense_similarity_alone_without_evidence_yields_insufficient_evidence_and_unrelated_separates()
     {
        let target = make_memory("Architecture uses transactional outbox.", MemoryType::Fact);
        let opaque = make_memory(
            "Vector storage indexing pipeline runs asynchronously.",
            MemoryType::Fact,
        );

        let ambiguous = analyze_memory_pair(
            &target,
            &opaque,
            PairRetrievalSignals {
                dense_score: Some(0.86),
                ..Default::default()
            },
        );
        assert_eq!(
            ambiguous.classification,
            MemoryComparisonClassification::InsufficientEvidence
        );
        assert_eq!(ambiguous.confidence, AnalysisConfidence::Uncertain);
        assert!(
            ambiguous
                .evidence
                .iter()
                .any(|e| e.kind == EvidenceKind::ModelLimitationNotice)
        );

        let unrelated_a = make_memory(
            "I enjoy classical piano recordings.",
            MemoryType::Preference,
        );
        let unrelated_b = make_memory(
            "Docker Compose orchestrates PostgreSQL locally.",
            MemoryType::Fact,
        );
        let unrelated = analyze_memory_pair(
            &unrelated_a,
            &unrelated_b,
            PairRetrievalSignals {
                dense_score: Some(0.22),
                ..Default::default()
            },
        );
        assert_eq!(
            unrelated.classification,
            MemoryComparisonClassification::Unrelated
        );
        assert_eq!(
            unrelated.recommended_action,
            RecommendedReviewAction::NoAction
        );
    }

    #[test]
    fn distinguishes_user_facts_from_other_people() {
        let user_city = make_memory("I live in Chennai.", MemoryType::Fact);
        let alice_city = make_memory("Alice lives in London.", MemoryType::Fact);
        let res = analyze_memory_pair(&user_city, &alice_city, PairRetrievalSignals::default());
        assert_ne!(
            res.classification,
            MemoryComparisonClassification::PotentialConflict
        );
    }
}
