use std::str::FromStr;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use pallavi_application::{
    ApplicationError, DependencyCheckResult, DependencyHealthState, DependencyProbe,
    SparseVectorData, VectorCollectionSpec, VectorCollectionStatus, VectorDistanceMetric,
    VectorFilter, VectorSearchHit, VectorSearchQuery, VectorStore, VectorUpsertPoint,
};
use pallavi_domain::MemoryId;
use qdrant_client::Payload;
use qdrant_client::Qdrant;
use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::{
    Condition, CreateCollectionBuilder, CreateFieldIndexCollectionBuilder, DeletePointsBuilder,
    Distance, FieldType, Filter, Fusion, Modifier, NamedVectors, PointId, PointStruct,
    PointsIdsList, PrefetchQueryBuilder, Query, QueryPointsBuilder, ScrollPointsBuilder,
    SparseIndexConfigBuilder, SparseVectorParamsBuilder, SparseVectorsConfigBuilder,
    UpsertPointsBuilder, Vector, VectorInput, VectorParamsBuilder, VectorsConfigBuilder,
};
use serde_json::Value;
use uuid::Uuid;

use crate::config::QdrantConfig;

/// Adapter wrapping the official Qdrant Rust gRPC client (`qdrant-client`).
#[derive(Clone)]
pub struct QdrantVectorStore {
    client: Qdrant,
    timeout: Duration,
    default_collection: VectorCollectionSpec,
}

impl QdrantVectorStore {
    /// Builds a lazy Qdrant client from validated configuration.
    pub fn from_config(config: &QdrantConfig) -> Result<Self, ApplicationError> {
        let mut builder = Qdrant::from_url(&config.url)
            .timeout(config.timeout)
            .connect_timeout(config.timeout)
            .skip_compatibility_check();

        if let Some(api_key) = &config.api_key {
            builder = builder.api_key(api_key.expose().to_owned());
        }

        let client = builder.build().map_err(|err| {
            tracing::error!(error = %err, "failed to construct Qdrant client");
            ApplicationError::Configuration("invalid Qdrant client configuration".to_owned())
        })?;

        Ok(Self {
            client,
            timeout: config.timeout,
            default_collection: config.collection_spec.clone(),
        })
    }

    /// Initializes the configured collection if it does not already exist.
    pub async fn ensure_default_collection(&self) -> Result<bool, ApplicationError> {
        self.ensure_collection(&self.default_collection).await
    }

    /// Executes a gRPC health check against Qdrant within the configured timeout.
    pub async fn health_check(&self) -> Result<String, ApplicationError> {
        let reply = tokio::time::timeout(self.timeout, self.client.health_check())
            .await
            .map_err(|_| ApplicationError::VectorStore("Qdrant health check timed out".to_owned()))?
            .map_err(|err| {
                tracing::warn!(error = %err, "Qdrant health check failed");
                ApplicationError::VectorStore("Qdrant health check failed".to_owned())
            })?;

        Ok(format!("connected (v{})", reply.version))
    }
}

/// Readiness probe backed by [`QdrantVectorStore`].
pub struct QdrantHealthProbe {
    store: QdrantVectorStore,
}

impl QdrantHealthProbe {
    pub fn new(store: QdrantVectorStore) -> Self {
        Self { store }
    }
}

#[async_trait]
impl DependencyProbe for QdrantHealthProbe {
    fn name(&self) -> &'static str {
        "qdrant"
    }

    async fn check_health(&self) -> DependencyCheckResult {
        let started = Instant::now();
        let res = self.store.health_check().await;
        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

        match res {
            Ok(detail) => DependencyCheckResult {
                name: self.name().to_owned(),
                state: DependencyHealthState::Up,
                latency_ms,
                detail,
            },
            Err(err) => DependencyCheckResult {
                name: self.name().to_owned(),
                state: DependencyHealthState::Down,
                latency_ms,
                detail: err.to_string(),
            },
        }
    }
}

#[async_trait]
impl VectorStore for QdrantVectorStore {
    async fn ensure_collection(
        &self,
        spec: &VectorCollectionSpec,
    ) -> Result<bool, ApplicationError> {
        spec.validate()?;

        let exists = tokio::time::timeout(
            self.timeout,
            self.client.collection_exists(&spec.collection_name),
        )
        .await
        .map_err(|_| ApplicationError::VectorStore("Qdrant collection check timed out".to_owned()))?
        .map_err(|err| {
            tracing::error!(error = %err, collection = %spec.collection_name, "failed checking Qdrant collection");
            ApplicationError::VectorStore("failed to inspect Qdrant collection".to_owned())
        })?;

        if exists {
            return Ok(false);
        }

        let distance = match spec.distance {
            VectorDistanceMetric::Cosine => Distance::Cosine,
            VectorDistanceMetric::Dot => Distance::Dot,
            VectorDistanceMetric::Euclid => Distance::Euclid,
        };

        let mut vectors_config = VectorsConfigBuilder::default();
        vectors_config.add_named_vector_params(
            &spec.dense_vector_name,
            VectorParamsBuilder::new(spec.dense_dimension, distance),
        );

        let mut sparse_params =
            SparseVectorParamsBuilder::default().index(SparseIndexConfigBuilder::default());
        if spec.sparse_use_idf {
            sparse_params = sparse_params.modifier(Modifier::Idf);
        }

        let mut sparse_vectors_config = SparseVectorsConfigBuilder::default();
        sparse_vectors_config.add_named_vector_params(&spec.sparse_vector_name, sparse_params);

        let request = CreateCollectionBuilder::new(&spec.collection_name)
            .vectors_config(vectors_config)
            .sparse_vectors_config(sparse_vectors_config)
            .on_disk_payload(spec.on_disk_payload);

        tokio::time::timeout(self.timeout, self.client.create_collection(request))
            .await
            .map_err(|_| {
                ApplicationError::VectorStore("Qdrant create_collection timed out".to_owned())
            })?
            .map_err(|err| {
                tracing::error!(error = %err, collection = %spec.collection_name, "failed creating Qdrant collection");
                ApplicationError::VectorStore("failed to create Qdrant collection".to_owned())
            })?;

        for field in ["memory_type", "source", "tags"] {
            let idx_req = CreateFieldIndexCollectionBuilder::new(
                &spec.collection_name,
                field,
                FieldType::Keyword,
            );
            if let Err(err) =
                tokio::time::timeout(self.timeout, self.client.create_field_index(idx_req)).await
            {
                tracing::warn!(error = %err, field, "timed out creating Qdrant payload index");
            }
        }

        tracing::info!(
            collection = %spec.collection_name,
            dense_dim = spec.dense_dimension,
            dense_name = %spec.dense_vector_name,
            sparse_name = %spec.sparse_vector_name,
            "created Qdrant hybrid collection"
        );

        Ok(true)
    }

    async fn upsert_points(
        &self,
        collection_name: &str,
        points: Vec<VectorUpsertPoint>,
    ) -> Result<(), ApplicationError> {
        if points.is_empty() {
            return Ok(());
        }

        let mut qdrant_points = Vec::with_capacity(points.len());
        for point in points {
            let mut named_vectors = NamedVectors::default().add_vector(
                &self.default_collection.dense_vector_name,
                point.dense_vector,
            );

            if let Some(sparse) = point.sparse_vector {
                named_vectors = named_vectors.add_vector(
                    &self.default_collection.sparse_vector_name,
                    Vector::new_sparse(sparse.indices, sparse.values),
                );
            }

            let json_map: serde_json::Map<String, Value> = point.payload.into_iter().collect();
            let payload = Payload::from(json_map);

            qdrant_points.push(PointStruct::new(
                point.memory_id.to_string(),
                named_vectors,
                payload,
            ));
        }

        tokio::time::timeout(
            self.timeout,
            self.client
                .upsert_points(UpsertPointsBuilder::new(collection_name, qdrant_points).wait(true)),
        )
        .await
        .map_err(|_| ApplicationError::VectorStore("Qdrant upsert timed out".to_owned()))?
        .map_err(|err| {
            tracing::error!(error = %err, collection = %collection_name, "failed upserting points");
            ApplicationError::VectorStore("failed to upsert vectors in Qdrant".to_owned())
        })?;

        Ok(())
    }

    async fn search(
        &self,
        query: VectorSearchQuery,
    ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
        let mut builder = QueryPointsBuilder::new(&query.collection_name).limit(query.limit);

        if let Some(filter) = build_qdrant_filter(query.filter.as_ref()) {
            builder = builder.filter(filter);
        }

        if let Some(threshold) = query.score_threshold {
            builder = builder.score_threshold(threshold);
        }

        if let Some(sparse) = query.sparse_vector {
            builder = builder
                .query(Query::new_fusion(Fusion::Rrf))
                .add_prefetch(
                    PrefetchQueryBuilder::default()
                        .using(&self.default_collection.dense_vector_name)
                        .query(Query::new_nearest(query.dense_vector))
                        .limit(query.limit.saturating_mul(2).max(10)),
                )
                .add_prefetch(
                    PrefetchQueryBuilder::default()
                        .using(&self.default_collection.sparse_vector_name)
                        .query(VectorInput::new_sparse(sparse.indices, sparse.values))
                        .limit(query.limit.saturating_mul(2).max(10)),
                );
        } else {
            builder = builder
                .using(&self.default_collection.dense_vector_name)
                .query(Query::new_nearest(query.dense_vector));
        }

        let response = tokio::time::timeout(self.timeout, self.client.query(builder))
            .await
            .map_err(|_| ApplicationError::VectorStore("Qdrant search timed out".to_owned()))?
            .map_err(|err| {
                tracing::error!(error = %err, collection = %query.collection_name, "failed querying Qdrant");
                ApplicationError::VectorStore("failed to search Qdrant vectors".to_owned())
            })?;

        let mut hits = Vec::with_capacity(response.result.len());
        for scored in response.result {
            if let Some(PointId {
                point_id_options: Some(PointIdOptions::Uuid(raw_uuid)),
            }) = scored.id
            {
                let uuid = Uuid::from_str(&raw_uuid).map_err(|err| {
                    ApplicationError::VectorStore(format!(
                        "invalid UUID point ID returned by Qdrant: {err}"
                    ))
                })?;
                hits.push(VectorSearchHit {
                    memory_id: MemoryId::from_uuid(uuid),
                    score: scored.score,
                });
            }
        }

        Ok(hits)
    }

    async fn search_dense(
        &self,
        collection_name: &str,
        dense_vector: Vec<f32>,
        limit: u64,
        filter: Option<&VectorFilter>,
        score_threshold: Option<f32>,
    ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
        let mut builder = QueryPointsBuilder::new(collection_name)
            .limit(limit)
            .using(&self.default_collection.dense_vector_name)
            .query(Query::new_nearest(dense_vector));

        if let Some(q_filter) = build_qdrant_filter(filter) {
            builder = builder.filter(q_filter);
        }
        if let Some(threshold) = score_threshold {
            builder = builder.score_threshold(threshold);
        }

        self.execute_query(collection_name, builder).await
    }

    async fn search_sparse(
        &self,
        collection_name: &str,
        sparse_vector: SparseVectorData,
        limit: u64,
        filter: Option<&VectorFilter>,
        score_threshold: Option<f32>,
    ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
        let mut builder = QueryPointsBuilder::new(collection_name)
            .limit(limit)
            .using(&self.default_collection.sparse_vector_name)
            .query(VectorInput::new_sparse(
                sparse_vector.indices,
                sparse_vector.values,
            ));

        if let Some(q_filter) = build_qdrant_filter(filter) {
            builder = builder.filter(q_filter);
        }
        if let Some(threshold) = score_threshold {
            builder = builder.score_threshold(threshold);
        }

        self.execute_query(collection_name, builder).await
    }

    async fn collection_status(
        &self,
        collection_name: &str,
    ) -> Result<VectorCollectionStatus, ApplicationError> {
        let exists = tokio::time::timeout(
            self.timeout,
            self.client.collection_exists(collection_name),
        )
        .await
        .map_err(|_| ApplicationError::VectorStore("Qdrant collection check timed out".to_owned()))?
        .map_err(|err| {
            tracing::error!(error = %err, collection = %collection_name, "Qdrant check failed");
            ApplicationError::VectorStore("Qdrant collection check failed".to_owned())
        })?;

        if !exists {
            return Ok(VectorCollectionStatus {
                collection_name: collection_name.to_owned(),
                exists: false,
                points_count: None,
                detail: "collection not initialized".to_owned(),
            });
        }

        let info =
            tokio::time::timeout(self.timeout, self.client.collection_info(collection_name))
                .await
                .map_err(|_| {
                    ApplicationError::VectorStore("Qdrant collection_info timed out".to_owned())
                })?
                .map_err(|err| {
                    tracing::error!(error = %err, collection = %collection_name, "Qdrant collection_info failed");
                    ApplicationError::VectorStore("Qdrant collection_info failed".to_owned())
                })?;

        let points_count = info.result.and_then(|r| r.points_count);
        Ok(VectorCollectionStatus {
            collection_name: collection_name.to_owned(),
            exists: true,
            points_count,
            detail: "collection ready".to_owned(),
        })
    }

    async fn list_point_ids(
        &self,
        collection_name: &str,
    ) -> Result<Vec<MemoryId>, ApplicationError> {
        let mut ids = Vec::new();
        let mut offset: Option<PointId> = None;

        loop {
            let mut req = ScrollPointsBuilder::new(collection_name)
                .limit(250)
                .with_payload(false)
                .with_vectors(false);
            if let Some(next_offset) = offset.take() {
                req = req.offset(next_offset);
            }

            let resp = tokio::time::timeout(self.timeout, self.client.scroll(req))
                .await
                .map_err(|_| ApplicationError::VectorStore("Qdrant scroll timed out".to_owned()))?
                .map_err(|err| {
                    tracing::error!(error = %err, collection = %collection_name, "Qdrant scroll failed");
                    ApplicationError::VectorStore("failed listing indexed points from Qdrant".to_owned())
                })?;

            for point in resp.result {
                if let Some(PointId {
                    point_id_options: Some(PointIdOptions::Uuid(raw_uuid)),
                }) = point.id
                    && let Ok(uuid) = Uuid::from_str(&raw_uuid)
                {
                    ids.push(MemoryId::from_uuid(uuid));
                }
            }

            if let Some(next) = resp.next_page_offset {
                offset = Some(next);
            } else {
                break;
            }
        }

        Ok(ids)
    }

    async fn delete_by_memory_id(
        &self,
        collection_name: &str,
        memory_id: MemoryId,
    ) -> Result<(), ApplicationError> {
        let selector = PointsIdsList {
            ids: vec![PointId::from(memory_id.to_string())],
        };

        tokio::time::timeout(
            self.timeout,
            self.client.delete_points(
                DeletePointsBuilder::new(collection_name)
                    .points(selector)
                    .wait(true),
            ),
        )
        .await
        .map_err(|_| ApplicationError::VectorStore("Qdrant delete timed out".to_owned()))?
        .map_err(|err| {
            tracing::error!(error = %err, memory_id = %memory_id, "failed deleting Qdrant point");
            ApplicationError::VectorStore("failed to delete vector from Qdrant".to_owned())
        })?;

        Ok(())
    }
}

impl QdrantVectorStore {
    async fn execute_query(
        &self,
        collection_name: &str,
        builder: QueryPointsBuilder,
    ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
        let response = tokio::time::timeout(self.timeout, self.client.query(builder))
            .await
            .map_err(|_| ApplicationError::VectorStore("Qdrant search timed out".to_owned()))?
            .map_err(|err| {
                tracing::error!(error = %err, collection = %collection_name, "failed querying Qdrant");
                ApplicationError::VectorStore("failed to search Qdrant vectors".to_owned())
            })?;

        let mut hits = Vec::with_capacity(response.result.len());
        for scored in response.result {
            if let Some(PointId {
                point_id_options: Some(PointIdOptions::Uuid(raw_uuid)),
            }) = scored.id
            {
                let uuid = Uuid::from_str(&raw_uuid).map_err(|err| {
                    ApplicationError::VectorStore(format!(
                        "invalid UUID point ID returned by Qdrant: {err}"
                    ))
                })?;
                hits.push(VectorSearchHit {
                    memory_id: MemoryId::from_uuid(uuid),
                    score: scored.score,
                });
            }
        }

        Ok(hits)
    }
}

/// Translates domain [`VectorFilter`] fields into Qdrant payload filter conditions.
pub fn build_qdrant_filter(filter: Option<&VectorFilter>) -> Option<Filter> {
    let filter = filter?;
    let mut conditions = Vec::new();

    if let Some(memory_type) = filter.memory_type {
        conditions.push(Condition::matches(
            "memory_type",
            memory_type.as_str().to_owned(),
        ));
    }
    if let Some(source) = &filter.source {
        let trimmed = source.trim();
        if !trimmed.is_empty() {
            conditions.push(Condition::matches("source", trimmed.to_owned()));
        }
    }
    for tag in &filter.tags {
        let normalized = tag.trim().to_ascii_lowercase();
        if !normalized.is_empty() {
            conditions.push(Condition::matches("tags", normalized));
        }
    }

    if conditions.is_empty() {
        None
    } else {
        Some(Filter::must(conditions))
    }
}

#[cfg(test)]
mod tests {
    use pallavi_domain::MemoryType;

    use super::*;

    #[test]
    fn translates_metadata_filters_into_qdrant_must_conditions() {
        assert!(build_qdrant_filter(None).is_none());
        assert!(build_qdrant_filter(Some(&VectorFilter::default())).is_none());

        let filter = build_qdrant_filter(Some(&VectorFilter {
            memory_type: Some(MemoryType::Preference),
            source: Some("manual".to_owned()),
            tags: vec!["Rust".to_owned(), "Qdrant".to_owned()],
        }))
        .expect("filter should produce must conditions");

        assert_eq!(filter.must.len(), 4);
    }
}
