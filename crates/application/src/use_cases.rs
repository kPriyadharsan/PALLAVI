use std::sync::Arc;

use chrono::{DateTime, Utc};
use sallavi_domain::{
    DomainError, MemoryId, MemoryRecord, MemorySourceId, MemoryType, NewMemoryRecord,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::ApplicationError;
use crate::ports::{
    DependencyCheckResult, DependencyHealthState, DependencyProbe, MemoryRepository,
    VectorCollectionSpec, VectorStore,
};

/// Aggregated readiness state across all required runtime dependencies.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadinessReport {
    pub ready: bool,
    pub checked_at: DateTime<Utc>,
    pub dependencies: Vec<DependencyCheckResult>,
}

/// Checks readiness across injected infrastructure probes without exposing adapter internals.
pub struct CheckReadinessUseCase {
    probes: Vec<Arc<dyn DependencyProbe>>,
}

impl CheckReadinessUseCase {
    pub fn new(probes: Vec<Arc<dyn DependencyProbe>>) -> Self {
        Self { probes }
    }

    pub async fn execute(&self) -> ReadinessReport {
        let mut results = Vec::with_capacity(self.probes.len());
        for probe in &self.probes {
            results.push(probe.check_health().await);
        }

        let ready = !results.is_empty()
            && results
                .iter()
                .all(|dep| dep.state == DependencyHealthState::Up);

        ReadinessReport {
            ready,
            checked_at: Utc::now(),
            dependencies: results,
        }
    }
}

/// Initializes and validates the configured hybrid vector collection.
pub struct EnsureVectorCollectionUseCase {
    vector_store: Arc<dyn VectorStore>,
}

impl EnsureVectorCollectionUseCase {
    pub fn new(vector_store: Arc<dyn VectorStore>) -> Self {
        Self { vector_store }
    }

    /// Returns `true` if the collection was newly created, `false` if it already existed.
    pub async fn execute(&self, spec: &VectorCollectionSpec) -> Result<bool, ApplicationError> {
        spec.validate()?;
        self.vector_store.ensure_collection(spec).await
    }
}

/// Command object for persisting a validated memory record in the authoritative store.
#[derive(Debug, Clone)]
pub struct RegisterMemoryInput {
    pub memory_type: MemoryType,
    pub content: String,
    pub source: String,
    pub source_id: Option<MemorySourceId>,
    pub importance: f32,
    pub confidence: f32,
    pub metadata: Value,
}

/// Validates and persists a new [`MemoryRecord`] via [`MemoryRepository`].
pub struct RegisterMemoryUseCase {
    repository: Arc<dyn MemoryRepository>,
}

impl RegisterMemoryUseCase {
    pub fn new(repository: Arc<dyn MemoryRepository>) -> Self {
        Self { repository }
    }

    pub async fn execute(
        &self,
        input: RegisterMemoryInput,
    ) -> Result<MemoryRecord, ApplicationError> {
        let record = MemoryRecord::new(NewMemoryRecord {
            memory_type: input.memory_type,
            content: input.content,
            source: input.source,
            source_id: input.source_id,
            importance: input.importance,
            confidence: input.confidence,
            metadata: input.metadata,
        })?;

        self.repository.insert(&record).await?;
        Ok(record)
    }
}

/// Retrieves an authoritative [`MemoryRecord`] by its identifier.
pub struct GetMemoryUseCase {
    repository: Arc<dyn MemoryRepository>,
}

impl GetMemoryUseCase {
    pub fn new(repository: Arc<dyn MemoryRepository>) -> Self {
        Self { repository }
    }

    pub async fn execute(&self, id: MemoryId) -> Result<MemoryRecord, ApplicationError> {
        self.repository.find_by_id(id).await?.ok_or_else(|| {
            ApplicationError::from(DomainError::NotFound {
                entity: "memory",
                id: id.to_string(),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use async_trait::async_trait;
    use serde_json::json;

    use super::*;
    use crate::ports::{
        VectorDistanceMetric, VectorSearchHit, VectorSearchQuery, VectorUpsertPoint,
    };

    struct StubProbe {
        name: &'static str,
        state: DependencyHealthState,
    }

    #[async_trait]
    impl DependencyProbe for StubProbe {
        fn name(&self) -> &'static str {
            self.name
        }

        async fn check_health(&self) -> DependencyCheckResult {
            DependencyCheckResult {
                name: self.name.to_owned(),
                state: self.state,
                latency_ms: 1,
                detail: if self.state == DependencyHealthState::Up {
                    "ok".to_owned()
                } else {
                    "unreachable".to_owned()
                },
            }
        }
    }

    #[derive(Default)]
    struct InMemoryRepo {
        records: Mutex<HashMap<MemoryId, MemoryRecord>>,
    }

    #[async_trait]
    impl MemoryRepository for InMemoryRepo {
        async fn insert(&self, memory: &MemoryRecord) -> Result<(), ApplicationError> {
            let mut guard = self
                .records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock poisoned".to_owned()))?;
            guard.insert(memory.id, memory.clone());
            Ok(())
        }

        async fn find_by_id(&self, id: MemoryId) -> Result<Option<MemoryRecord>, ApplicationError> {
            let guard = self
                .records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock poisoned".to_owned()))?;
            Ok(guard.get(&id).cloned())
        }

        async fn list_recent(
            &self,
            _memory_type: Option<MemoryType>,
            _limit: u32,
            _offset: u32,
        ) -> Result<Vec<MemoryRecord>, ApplicationError> {
            Ok(Vec::new())
        }

        async fn delete(&self, id: MemoryId) -> Result<bool, ApplicationError> {
            let mut guard = self
                .records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock poisoned".to_owned()))?;
            Ok(guard.remove(&id).is_some())
        }
    }

    #[derive(Default)]
    struct InMemoryVectorStore {
        collections: Mutex<Vec<String>>,
    }

    #[async_trait]
    impl VectorStore for InMemoryVectorStore {
        async fn ensure_collection(
            &self,
            spec: &VectorCollectionSpec,
        ) -> Result<bool, ApplicationError> {
            let mut guard = self
                .collections
                .lock()
                .map_err(|_| ApplicationError::VectorStore("lock poisoned".to_owned()))?;
            if guard.contains(&spec.collection_name) {
                return Ok(false);
            }
            guard.push(spec.collection_name.clone());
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
            _query: VectorSearchQuery,
        ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
            Ok(Vec::new())
        }

        async fn delete_by_memory_id(
            &self,
            _collection_name: &str,
            _memory_id: MemoryId,
        ) -> Result<(), ApplicationError> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn readiness_is_false_when_any_dependency_is_down() {
        let use_case = CheckReadinessUseCase::new(vec![
            Arc::new(StubProbe {
                name: "postgres",
                state: DependencyHealthState::Up,
            }),
            Arc::new(StubProbe {
                name: "qdrant",
                state: DependencyHealthState::Down,
            }),
        ]);

        let report = use_case.execute().await;
        assert!(!report.ready);
        assert_eq!(report.dependencies.len(), 2);
    }

    #[tokio::test]
    async fn registers_and_fetches_memory_through_repository_port() {
        let repo = Arc::new(InMemoryRepo::default());
        let register = RegisterMemoryUseCase::new(repo.clone());
        let get = GetMemoryUseCase::new(repo);

        let created = register
            .execute(RegisterMemoryInput {
                memory_type: MemoryType::Fact,
                content: "SALLAVI uses PostgreSQL as authoritative store.".to_owned(),
                source: "architecture_spec".to_owned(),
                source_id: None,
                importance: 0.9,
                confidence: 1.0,
                metadata: json!({"milestone": 1}),
            })
            .await
            .unwrap();

        let fetched = get.execute(created.id).await.unwrap();
        assert_eq!(fetched.id, created.id);
        assert_eq!(fetched.content, created.content);
    }

    #[tokio::test]
    async fn ensures_vector_collection_is_idempotent() {
        let store = Arc::new(InMemoryVectorStore::default());
        let use_case = EnsureVectorCollectionUseCase::new(store);
        let spec = VectorCollectionSpec {
            collection_name: "sallavi_memories".to_owned(),
            dense_vector_name: "dense".to_owned(),
            dense_dimension: 1024,
            distance: VectorDistanceMetric::Cosine,
            sparse_vector_name: "sparse".to_owned(),
            on_disk_payload: true,
            sparse_use_idf: false,
        };

        assert!(use_case.execute(&spec).await.unwrap());
        assert!(!use_case.execute(&spec).await.unwrap());
    }
}
