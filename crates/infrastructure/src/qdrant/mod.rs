use std::str::FromStr;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use qdrant_client::Payload;
use qdrant_client::Qdrant;
use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::{
    CreateCollectionBuilder, DeletePointsBuilder, Distance, Fusion, Modifier, NamedVectors,
    PointId, PointStruct, PointsIdsList, PrefetchQueryBuilder, Query, QueryPointsBuilder,
    SparseIndexConfigBuilder, SparseVectorParamsBuilder, SparseVectorsConfigBuilder,
    UpsertPointsBuilder, Vector, VectorInput, VectorParamsBuilder, VectorsConfigBuilder,
};
use sallavi_application::{
    ApplicationError, DependencyCheckResult, DependencyHealthState, DependencyProbe,
    VectorCollectionSpec, VectorDistanceMetric, VectorSearchHit, VectorSearchQuery, VectorStore,
    VectorUpsertPoint,
};
use sallavi_domain::MemoryId;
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
