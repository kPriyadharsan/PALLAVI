use async_trait::async_trait;
use reqwest::Client;
use sallavi_application::{
    ApplicationError, EmbeddingBatchResult, EmbeddingInput, EmbeddingProvider,
};
use serde::Serialize;

use crate::config::AiWorkerConfig;

/// HTTP client bridge for future Rust -> Python AI Worker communication.
#[derive(Clone)]
pub struct HttpAiWorkerClient {
    http: Client,
    base_url: String,
    internal_token: Option<String>,
}

#[derive(Serialize)]
struct EmbedBatchPayload {
    inputs: Vec<EmbeddingInput>,
}

impl HttpAiWorkerClient {
    pub fn from_config(config: &AiWorkerConfig) -> Result<Self, ApplicationError> {
        let http = Client::builder()
            .connect_timeout(config.timeout)
            .timeout(config.timeout)
            .build()
            .map_err(|err| {
                ApplicationError::Configuration(format!("failed building HTTP client: {err}"))
            })?;

        Ok(Self {
            http,
            base_url: config.url.trim_end_matches('/').to_owned(),
            internal_token: config
                .internal_token
                .as_ref()
                .map(|token| token.expose().to_owned()),
        })
    }

    /// Probes the Python AI worker `/api/v1/health/live` endpoint.
    pub async fn check_liveness(&self) -> Result<(), ApplicationError> {
        let url = format!("{}/api/v1/health/live", self.base_url);
        let mut req = self.http.get(&url);
        if let Some(token) = &self.internal_token {
            req = req.header("x-internal-service-token", token);
        }

        let response = req.send().await.map_err(|err| {
            tracing::warn!(error = %err, "AI worker liveness request failed");
            ApplicationError::ExternalService("AI worker unreachable".to_owned())
        })?;

        if !response.status().is_success() {
            return Err(ApplicationError::ExternalService(format!(
                "AI worker returned HTTP {}",
                response.status()
            )));
        }

        Ok(())
    }
}

#[async_trait]
impl EmbeddingProvider for HttpAiWorkerClient {
    async fn embed_batch(
        &self,
        inputs: Vec<EmbeddingInput>,
    ) -> Result<EmbeddingBatchResult, ApplicationError> {
        let url = format!("{}/api/v1/embeddings", self.base_url);
        let mut req = self.http.post(&url).json(&EmbedBatchPayload { inputs });
        if let Some(token) = &self.internal_token {
            req = req.header("x-internal-service-token", token);
        }

        let response = req.send().await.map_err(|err| {
            tracing::error!(error = %err, "AI worker embed request failed");
            ApplicationError::ExternalService("AI worker request failed".to_owned())
        })?;

        if !response.status().is_success() {
            return Err(ApplicationError::ExternalService(format!(
                "AI worker embedding endpoint returned HTTP {}",
                response.status()
            )));
        }

        response
            .json::<EmbeddingBatchResult>()
            .await
            .map_err(|err| {
                tracing::error!(error = %err, "failed parsing AI worker embedding response");
                ApplicationError::ExternalService("invalid AI worker response payload".to_owned())
            })
    }
}
