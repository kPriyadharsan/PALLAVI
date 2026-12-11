use std::time::Duration;

use async_trait::async_trait;
use reqwest::{Client, StatusCode};
use sallavi_application::{
    ApplicationError, EmbeddingBatchResult, EmbeddingInput, EmbeddingProvider, ExtractionHealth,
    ExtractionProvider, ExtractionRequest, ExtractionResponse,
};
use sallavi_domain::DomainError;
use serde::{Deserialize, Serialize};

use crate::config::AiWorkerConfig;

/// HTTP client bridge for Rust -> Python AI Worker communication.
#[derive(Clone)]
pub struct HttpAiWorkerClient {
    http: Client,
    base_url: String,
    extraction_timeout: Duration,
    internal_token: Option<String>,
}

#[derive(Serialize)]
struct EmbedBatchPayload {
    inputs: Vec<EmbeddingInput>,
}

#[derive(Deserialize)]
struct WorkerErrorEnvelope {
    error: Option<WorkerErrorDetail>,
}

#[derive(Deserialize)]
struct WorkerErrorDetail {
    code: Option<String>,
    message: Option<String>,
}

impl HttpAiWorkerClient {
    pub fn from_config(config: &AiWorkerConfig) -> Result<Self, ApplicationError> {
        let http = Client::builder()
            .connect_timeout(config.timeout)
            .timeout(config.extraction_timeout)
            .build()
            .map_err(|err| {
                ApplicationError::Configuration(format!("failed building HTTP client: {err}"))
            })?;

        Ok(Self {
            http,
            base_url: config.url.trim_end_matches('/').to_owned(),
            extraction_timeout: config.extraction_timeout,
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
impl ExtractionProvider for HttpAiWorkerClient {
    async fn extract(
        &self,
        request: ExtractionRequest,
    ) -> Result<ExtractionResponse, ApplicationError> {
        let url = format!("{}/api/v1/extract", self.base_url);
        let mut req = self
            .http
            .post(&url)
            .timeout(self.extraction_timeout)
            .json(&request);
        if let Some(token) = &self.internal_token {
            req = req.header("x-internal-service-token", token);
        }

        let response = req.send().await.map_err(|err| {
            if err.is_timeout() {
                tracing::warn!(error = %err, "AI worker extraction timed out");
                return ApplicationError::ExtractionTimeout(
                    "memory extraction request timed out".to_owned(),
                );
            }
            tracing::error!(error = %err, "AI worker extraction request failed");
            ApplicationError::ExternalService("extraction service unavailable".to_owned())
        })?;

        let status = response.status();
        if status.is_success() {
            return response.json::<ExtractionResponse>().await.map_err(|err| {
                tracing::error!(error = %err, "failed parsing extraction response JSON");
                ApplicationError::InvalidExtractionResponse(
                    "unexpected JSON schema from extraction service".to_owned(),
                )
            });
        }

        let detail = response
            .json::<WorkerErrorEnvelope>()
            .await
            .ok()
            .and_then(|env| env.error)
            .map(|d| (d.code.unwrap_or_default(), d.message.unwrap_or_default()));

        let (code, message) = detail.unwrap_or_else(|| {
            (
                format!("http_{}", status.as_u16()),
                format!("extraction service returned HTTP {status}"),
            )
        });

        match status {
            StatusCode::SERVICE_UNAVAILABLE if code == "extraction_not_configured" => {
                Err(ApplicationError::ExtractionNotConfigured(message))
            }
            StatusCode::GATEWAY_TIMEOUT => Err(ApplicationError::ExtractionTimeout(message)),
            StatusCode::UNSUPPORTED_MEDIA_TYPE => {
                Err(ApplicationError::UnsupportedMediaType(message))
            }
            StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => {
                Err(ApplicationError::from(DomainError::Validation(message)))
            }
            StatusCode::BAD_GATEWAY if code == "invalid_extraction_response" => {
                Err(ApplicationError::InvalidExtractionResponse(message))
            }
            _ => Err(ApplicationError::ExternalService(message)),
        }
    }

    async fn health(&self) -> ExtractionHealth {
        let url = format!("{}/api/v1/extraction/health", self.base_url);
        let mut req = self.http.get(&url).timeout(Duration::from_secs(5));
        if let Some(token) = &self.internal_token {
            req = req.header("x-internal-service-token", token);
        }

        match req.send().await {
            Ok(resp) if resp.status().is_success() => match resp.json::<ExtractionHealth>().await {
                Ok(health) => health,
                Err(_) => ExtractionHealth {
                    configured: false,
                    available: false,
                    status: "worker_unreachable".to_owned(),
                    provider: None,
                    model: None,
                    prompt_version: None,
                    detail: "invalid health payload from extraction service".to_owned(),
                },
            },
            Ok(resp) => ExtractionHealth {
                configured: false,
                available: false,
                status: "worker_unreachable".to_owned(),
                provider: None,
                model: None,
                prompt_version: None,
                detail: format!("extraction worker returned HTTP {}", resp.status()),
            },
            Err(err) => {
                let status = if err.is_timeout() {
                    "timeout"
                } else {
                    "worker_unreachable"
                };
                ExtractionHealth {
                    configured: false,
                    available: false,
                    status: status.to_owned(),
                    provider: None,
                    model: None,
                    prompt_version: None,
                    detail: "AI worker unreachable; extraction status unverified".to_owned(),
                }
            }
        }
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
