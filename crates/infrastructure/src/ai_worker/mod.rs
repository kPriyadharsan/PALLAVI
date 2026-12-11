use std::time::Duration;

use async_trait::async_trait;
use pallavi_application::{
    ApplicationError, EmbeddingBatchResult, EmbeddingHealth, EmbeddingInput, EmbeddingProvider,
    ExtractionHealth, ExtractionProvider, ExtractionRequest, ExtractionResponse, RerankCandidate,
    RerankHealth, RerankOutput, RerankProvider, RerankResult,
};
use pallavi_domain::DomainError;
use reqwest::{Client, StatusCode};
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
    return_dense: bool,
    return_sparse: bool,
}

#[derive(Serialize)]
struct RerankHttpPayload<'a> {
    query: &'a str,
    candidates: Vec<RerankCandidate>,
    top_n: usize,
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

#[derive(Deserialize)]
struct WorkerReadinessPayload {
    status: String,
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

    async fn check_worker_readiness(&self) -> Option<ExtractionHealth> {
        let ready_url = format!("{}/api/v1/health/ready", self.base_url);
        let ready_resp = match self
            .http
            .get(&ready_url)
            .timeout(Duration::from_secs(5))
            .send()
            .await
        {
            Ok(resp) => resp,
            Err(err) => {
                let status = if err.is_timeout() && !err.is_connect() {
                    "worker_timeout"
                } else {
                    "worker_unreachable"
                };
                return Some(ExtractionHealth {
                    configured: false,
                    available: false,
                    status: status.to_owned(),
                    provider: None,
                    model: None,
                    prompt_version: None,
                    detail: "AI worker unreachable; extraction status unverified".to_owned(),
                });
            }
        };

        if !ready_resp.status().is_success() {
            return Some(ExtractionHealth {
                configured: false,
                available: false,
                status: "worker_not_ready".to_owned(),
                provider: None,
                model: None,
                prompt_version: None,
                detail: format!(
                    "AI worker reachable but not ready (HTTP {})",
                    ready_resp.status()
                ),
            });
        }

        let Ok(payload) = ready_resp.json::<WorkerReadinessPayload>().await else {
            return Some(ExtractionHealth {
                configured: false,
                available: false,
                status: "worker_not_ready".to_owned(),
                provider: None,
                model: None,
                prompt_version: None,
                detail: "AI worker returned invalid readiness payload".to_owned(),
            });
        };

        if payload.status != "ready" {
            return Some(ExtractionHealth {
                configured: false,
                available: false,
                status: "worker_not_ready".to_owned(),
                provider: None,
                model: None,
                prompt_version: None,
                detail: format!(
                    "AI worker reachable but readiness status is '{}'",
                    payload.status
                ),
            });
        }

        None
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
        if let Some(health) = self.check_worker_readiness().await {
            return health;
        }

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
                    status: "worker_error".to_owned(),
                    provider: None,
                    model: None,
                    prompt_version: None,
                    detail: "AI worker returned invalid extraction health payload".to_owned(),
                },
            },
            Ok(resp)
                if matches!(
                    resp.status(),
                    StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN
                ) =>
            {
                ExtractionHealth {
                    configured: false,
                    available: false,
                    status: "worker_auth_failed".to_owned(),
                    provider: None,
                    model: None,
                    prompt_version: None,
                    detail: format!(
                        "AI worker internal authentication failed (HTTP {})",
                        resp.status()
                    ),
                }
            }
            Ok(resp) if resp.status() == StatusCode::SERVICE_UNAVAILABLE => ExtractionHealth {
                configured: false,
                available: false,
                status: "worker_not_ready".to_owned(),
                provider: None,
                model: None,
                prompt_version: None,
                detail: format!(
                    "AI worker reachable but not ready for extraction (HTTP {})",
                    resp.status()
                ),
            },
            Ok(resp) => ExtractionHealth {
                configured: false,
                available: false,
                status: "worker_error".to_owned(),
                provider: None,
                model: None,
                prompt_version: None,
                detail: format!(
                    "AI worker extraction health returned HTTP {}",
                    resp.status()
                ),
            },
            Err(err) => {
                let status = if err.is_timeout() && !err.is_connect() {
                    "worker_timeout"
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
        let mut req = self.http.post(&url).json(&EmbedBatchPayload {
            inputs,
            return_dense: true,
            return_sparse: true,
        });
        if let Some(token) = &self.internal_token {
            req = req.header("x-internal-service-token", token);
        }

        let response = req.send().await.map_err(|err| {
            tracing::error!(error = %err, "AI worker embed request failed");
            ApplicationError::ExternalService("AI worker embedding request failed".to_owned())
        })?;

        let status = response.status();
        if status.is_success() {
            return response
                .json::<EmbeddingBatchResult>()
                .await
                .map_err(|err| {
                    tracing::error!(error = %err, "failed parsing AI worker embedding response");
                    ApplicationError::ExternalService(
                        "invalid AI worker embedding response payload".to_owned(),
                    )
                });
        }

        let detail = response
            .json::<WorkerErrorEnvelope>()
            .await
            .ok()
            .and_then(|env| env.error)
            .and_then(|d| d.message)
            .unwrap_or_else(|| format!("AI worker embedding endpoint returned HTTP {status}"));
        Err(ApplicationError::ExternalService(detail))
    }

    async fn health(&self) -> EmbeddingHealth {
        if let Some(err_health) = self.check_worker_readiness().await {
            return EmbeddingHealth {
                configured: false,
                available: false,
                status: err_health.status,
                provider: None,
                model: "BAAI/bge-m3".to_owned(),
                device: "unknown".to_owned(),
                dimension: 1024,
                model_path: None,
                detail: err_health.detail,
            };
        }

        let url = format!("{}/api/v1/embeddings/health", self.base_url);
        let mut req = self.http.get(&url).timeout(Duration::from_secs(5));
        if let Some(token) = &self.internal_token {
            req = req.header("x-internal-service-token", token);
        }

        match req.send().await {
            Ok(resp) if resp.status().is_success() => resp
                .json::<EmbeddingHealth>()
                .await
                .unwrap_or_else(|_| EmbeddingHealth {
                    configured: false,
                    available: false,
                    status: "worker_error".to_owned(),
                    provider: None,
                    model: "BAAI/bge-m3".to_owned(),
                    device: "unknown".to_owned(),
                    dimension: 1024,
                    model_path: None,
                    detail: "AI worker returned invalid embedding health payload".to_owned(),
                }),
            Ok(resp)
                if matches!(
                    resp.status(),
                    StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN
                ) =>
            {
                EmbeddingHealth {
                    configured: false,
                    available: false,
                    status: "worker_auth_failed".to_owned(),
                    provider: None,
                    model: "BAAI/bge-m3".to_owned(),
                    device: "unknown".to_owned(),
                    dimension: 1024,
                    model_path: None,
                    detail: format!(
                        "AI worker internal authentication failed (HTTP {})",
                        resp.status()
                    ),
                }
            }
            Ok(resp) => EmbeddingHealth {
                configured: false,
                available: false,
                status: "worker_error".to_owned(),
                provider: None,
                model: "BAAI/bge-m3".to_owned(),
                device: "unknown".to_owned(),
                dimension: 1024,
                model_path: None,
                detail: format!("AI worker embedding health returned HTTP {}", resp.status()),
            },
            Err(err) => {
                let status = if err.is_timeout() && !err.is_connect() {
                    "worker_timeout"
                } else {
                    "worker_unreachable"
                };
                EmbeddingHealth {
                    configured: false,
                    available: false,
                    status: status.to_owned(),
                    provider: None,
                    model: "BAAI/bge-m3".to_owned(),
                    device: "unknown".to_owned(),
                    dimension: 1024,
                    model_path: None,
                    detail: "AI worker unreachable; embedding status unverified".to_owned(),
                }
            }
        }
    }
}

#[async_trait]
impl RerankProvider for HttpAiWorkerClient {
    async fn rerank(
        &self,
        query: &str,
        candidates: Vec<RerankCandidate>,
        top_n: usize,
    ) -> Result<Vec<RerankResult>, ApplicationError> {
        let output = self.rerank_with_metadata(query, candidates, top_n).await?;
        Ok(output.results)
    }

    async fn rerank_with_metadata(
        &self,
        query: &str,
        candidates: Vec<RerankCandidate>,
        top_n: usize,
    ) -> Result<RerankOutput, ApplicationError> {
        let url = format!("{}/api/v1/rerank", self.base_url);
        let mut req = self.http.post(&url).json(&RerankHttpPayload {
            query,
            candidates,
            top_n: top_n.max(1),
        });
        if let Some(token) = &self.internal_token {
            req = req.header("x-internal-service-token", token);
        }

        let response = req.send().await.map_err(|err| {
            tracing::warn!(error = %err, "AI worker rerank request failed");
            ApplicationError::ExternalService("AI worker rerank request failed".to_owned())
        })?;

        let status = response.status();
        if status.is_success() {
            return response.json::<RerankOutput>().await.map_err(|err| {
                tracing::warn!(error = %err, "failed parsing AI worker rerank response");
                ApplicationError::ExternalService(
                    "invalid AI worker rerank response payload".to_owned(),
                )
            });
        }

        let detail = response
            .json::<WorkerErrorEnvelope>()
            .await
            .ok()
            .and_then(|env| env.error)
            .and_then(|d| d.message)
            .unwrap_or_else(|| format!("AI worker rerank endpoint returned HTTP {status}"));
        Err(ApplicationError::ExternalService(detail))
    }

    async fn health(&self) -> RerankHealth {
        if let Some(err_health) = self.check_worker_readiness().await {
            return RerankHealth {
                configured: false,
                available: false,
                status: err_health.status,
                provider: None,
                model: "BAAI/bge-reranker-v2-m3".to_owned(),
                model_revision: None,
                device: "unknown".to_owned(),
                model_path: None,
                residency_policy: "single".to_owned(),
                detail: "AI worker unreachable; reranker status unverified".to_owned(),
            };
        }

        let url = format!("{}/api/v1/reranker/health", self.base_url);
        let mut req = self.http.get(&url).timeout(Duration::from_secs(5));
        if let Some(token) = &self.internal_token {
            req = req.header("x-internal-service-token", token);
        }

        match req.send().await {
            Ok(resp) if resp.status().is_success() => resp
                .json::<RerankHealth>()
                .await
                .unwrap_or_else(|_| RerankHealth {
                    configured: false,
                    available: false,
                    status: "worker_error".to_owned(),
                    provider: None,
                    model: "BAAI/bge-reranker-v2-m3".to_owned(),
                    model_revision: None,
                    device: "unknown".to_owned(),
                    model_path: None,
                    residency_policy: "single".to_owned(),
                    detail: "AI worker returned invalid reranker health payload".to_owned(),
                }),
            Ok(resp)
                if matches!(
                    resp.status(),
                    StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN
                ) =>
            {
                RerankHealth {
                    configured: false,
                    available: false,
                    status: "worker_auth_failed".to_owned(),
                    provider: None,
                    model: "BAAI/bge-reranker-v2-m3".to_owned(),
                    model_revision: None,
                    device: "unknown".to_owned(),
                    model_path: None,
                    residency_policy: "single".to_owned(),
                    detail: format!(
                        "AI worker internal authentication failed (HTTP {})",
                        resp.status()
                    ),
                }
            }
            Ok(resp) => RerankHealth {
                configured: false,
                available: false,
                status: "worker_error".to_owned(),
                provider: None,
                model: "BAAI/bge-reranker-v2-m3".to_owned(),
                model_revision: None,
                device: "unknown".to_owned(),
                model_path: None,
                residency_policy: "single".to_owned(),
                detail: format!("AI worker reranker health returned HTTP {}", resp.status()),
            },
            Err(err) => {
                let status = if err.is_timeout() && !err.is_connect() {
                    "worker_timeout"
                } else {
                    "worker_unreachable"
                };
                RerankHealth {
                    configured: false,
                    available: false,
                    status: status.to_owned(),
                    provider: None,
                    model: "BAAI/bge-reranker-v2-m3".to_owned(),
                    model_revision: None,
                    device: "unknown".to_owned(),
                    model_path: None,
                    residency_policy: "single".to_owned(),
                    detail: "AI worker unreachable; reranker status unverified".to_owned(),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;
    use crate::config::RedactedString;

    async fn spawn_mock_worker(
        ready_status: u16,
        ready_body: String,
        extract_status: u16,
        extract_body: String,
        expected_token: Option<&'static str>,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 4096];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let req_text = String::from_utf8_lossy(&buf[..n]).into_owned();
                let first_line = req_text.lines().next().unwrap_or("");

                let (status_code, body) = if first_line.contains("/api/v1/health/ready") {
                    (ready_status, ready_body.clone())
                } else if first_line.contains("/api/v1/extraction/health") {
                    let auth_ok = expected_token.is_none_or(|tok| {
                        req_text.lines().any(|line| {
                            line.to_ascii_lowercase()
                                .starts_with(&format!("x-internal-service-token: {tok}"))
                        })
                    });
                    if auth_ok {
                        (extract_status, extract_body.clone())
                    } else {
                        (
                            401,
                            r#"{"detail":"invalid internal service credentials"}"#.to_owned(),
                        )
                    }
                } else {
                    (404, r#"{"detail":"not found"}"#.to_owned())
                };

                let reply = format!(
                    "HTTP/1.1 {status_code} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(reply.as_bytes()).await;
            }
        });

        format!("http://{addr}")
    }

    fn build_client(url: String, token: Option<&str>) -> HttpAiWorkerClient {
        HttpAiWorkerClient::from_config(&AiWorkerConfig {
            url,
            timeout: Duration::from_secs(5),
            extraction_timeout: Duration::from_secs(5),
            internal_token: token.map(RedactedString::new),
        })
        .unwrap()
    }

    #[tokio::test]
    async fn health_distinguishes_unreachable_not_ready_auth_failed_and_unconfigured() {
        // 1. Worker unavailable
        let probe = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = probe.local_addr().unwrap();
        drop(probe);
        let offline = build_client(format!("http://{closed_port}"), None);
        assert_eq!(
            ExtractionProvider::health(&offline).await.status,
            "worker_unreachable"
        );

        // 2. Worker reachable but not ready
        let not_ready_url = spawn_mock_worker(
            503,
            r#"{"status":"starting"}"#.to_owned(),
            200,
            "{}".to_owned(),
            None,
        )
        .await;
        let not_ready = build_client(not_ready_url, None);
        assert_eq!(
            ExtractionProvider::health(&not_ready).await.status,
            "worker_not_ready"
        );

        // 3. Worker ready, extraction unconfigured
        let unconf_url = spawn_mock_worker(
            200,
            r#"{"status":"ready"}"#.to_owned(),
            200,
            r#"{"configured":false,"available":false,"status":"unconfigured","provider":null,"model":null,"prompt_version":"v2","detail":"extraction provider not configured"}"#.to_owned(),
            Some("secret-token"),
        )
        .await;
        let unconf = build_client(unconf_url, Some("secret-token"));
        let h_unconf = ExtractionProvider::health(&unconf).await;
        assert_eq!(h_unconf.status, "unconfigured");
        assert!(!h_unconf.configured);
        assert!(!h_unconf.available);

        // 4. Authentication failure (reachable worker returns 401)
        let auth_fail_url = spawn_mock_worker(
            200,
            r#"{"status":"ready"}"#.to_owned(),
            200,
            "{}".to_owned(),
            Some("expected-token"),
        )
        .await;
        let auth_fail = build_client(auth_fail_url, Some("wrong-token"));
        assert_eq!(
            ExtractionProvider::health(&auth_fail).await.status,
            "worker_auth_failed"
        );

        // 5. Configured + provider unreachable
        let prov_down_url = spawn_mock_worker(
            200,
            r#"{"status":"ready"}"#.to_owned(),
            200,
            r#"{"configured":true,"available":false,"status":"unreachable","provider":"openai_compatible","model":"gpt-4o-mini","prompt_version":"v2","detail":"upstream provider unreachable"}"#.to_owned(),
            Some("secret-token"),
        )
        .await;
        let prov_down = build_client(prov_down_url, Some("secret-token"));
        let h_down = ExtractionProvider::health(&prov_down).await;
        assert_eq!(h_down.status, "unreachable");
        assert!(h_down.configured);
        assert!(!h_down.available);
    }
}
