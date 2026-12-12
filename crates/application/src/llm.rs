use std::pin::Pin;
use std::time::Duration;

use async_trait::async_trait;
use futures_core::Stream;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Provider-neutral message role sent to hosted or local LLM providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelMessageRole {
    System,
    User,
    Assistant,
    Tool,
}

/// Provider-neutral conversation turn sent inside a [`ModelRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMessage {
    pub role: ModelMessageRole,
    pub content: String,
}

/// Model inference parameters passed into a [`ModelProvider`] invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfiguration {
    pub model: String,
    pub temperature: Option<f32>,
    pub max_output_tokens: Option<u32>,
    pub timeout: Duration,
}

/// Provider-independent completion/streaming request built by the Context Compiler.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRequest {
    pub system_instruction: String,
    pub messages: Vec<ModelMessage>,
    pub config: ModelConfiguration,
}

/// Token accounting metrics reported directly by the generation provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ModelUsage {
    pub input_tokens: Option<i32>,
    pub output_tokens: Option<i32>,
    pub total_tokens: Option<i32>,
}

/// Terminal stop classification emitted by a model generation stream or unary call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFinishReason {
    Stop,
    MaxTokens,
    Safety,
    Recitation,
    Other(String),
}

impl ModelFinishReason {
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Stop => "stop",
            Self::MaxTokens => "max_tokens",
            Self::Safety => "safety",
            Self::Recitation => "recitation",
            Self::Other(raw) => raw.as_str(),
        }
    }
}

/// Normalized streaming event emitted by any [`ModelProvider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelStreamEvent {
    TextDelta(String),
    Usage(ModelUsage),
    Completed {
        finish_reason: ModelFinishReason,
        usage: Option<ModelUsage>,
    },
    UnsupportedOutput {
        kind: String,
        detail: String,
    },
}

/// Normalized non-streaming completion output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCompletion {
    pub content: String,
    pub finish_reason: ModelFinishReason,
    pub usage: Option<ModelUsage>,
    pub provider: String,
    pub model: String,
}

/// Honest provider readiness report (secrets are never exposed).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelProviderHealth {
    pub configured: bool,
    pub available: bool,
    pub status: String,
    pub provider: String,
    pub model: String,
    pub detail: String,
}

/// Structured, safe errors distinguishing configuration, auth, quota, transport, and stream failures.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ModelProviderError {
    #[error("model provider API key is not configured: {0}")]
    MissingApiKey(String),

    #[error("model provider authentication failed: {0}")]
    InvalidAuth(String),

    #[error("requested model is unavailable: {0}")]
    ModelUnavailable(String),

    #[error("model provider rate limit exceeded: {message}")]
    RateLimited {
        retry_after_secs: Option<u64>,
        message: String,
    },

    #[error("model provider quota exhausted: {0}")]
    QuotaExhausted(String),

    #[error("model provider request timed out: {0}")]
    Timeout(String),

    #[error("model provider network failure: {0}")]
    Network(String),

    #[error("invalid response from model provider: {0}")]
    InvalidResponse(String),

    #[error("model response stream interrupted before completion: {0}")]
    StreamInterrupted(String),

    #[error("model provider internal error: {0}")]
    ProviderInternal(String),

    #[error("model returned unsupported output for M07.1 ({kind}): {detail}")]
    UnsupportedOutput { kind: String, detail: String },

    #[error("model request cancelled")]
    Cancelled,
}

impl ModelProviderError {
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::MissingApiKey(_) => "provider_unconfigured",
            Self::InvalidAuth(_) => "provider_auth_failed",
            Self::ModelUnavailable(_) => "model_unavailable",
            Self::RateLimited { .. } => "rate_limited",
            Self::QuotaExhausted(_) => "quota_exhausted",
            Self::Timeout(_) => "provider_timeout",
            Self::Network(_) => "provider_network_error",
            Self::InvalidResponse(_) => "provider_invalid_response",
            Self::StreamInterrupted(_) => "stream_interrupted",
            Self::ProviderInternal(_) => "provider_internal_error",
            Self::UnsupportedOutput { .. } => "unsupported_model_output",
            Self::Cancelled => "cancelled",
        }
    }

    /// True ONLY for transient pre-delta failures safe to retry once before any user output is emitted.
    #[must_use]
    pub const fn is_retryable_before_output(&self) -> bool {
        matches!(
            self,
            Self::RateLimited { .. }
                | Self::Timeout(_)
                | Self::Network(_)
                | Self::ProviderInternal(_)
        )
    }

    #[must_use]
    pub const fn retry_after_secs(&self) -> Option<u64> {
        match self {
            Self::RateLimited {
                retry_after_secs, ..
            } => *retry_after_secs,
            _ => None,
        }
    }
}

/// Boxed stream of normalized model generation events.
pub type ModelStream =
    Pin<Box<dyn Stream<Item = Result<ModelStreamEvent, ModelProviderError>> + Send>>;

/// Provider-independent model gateway abstraction owned by the Rust runtime.
#[async_trait]
pub trait ModelProvider: Send + Sync {
    fn provider_name(&self) -> &'static str;

    fn default_model(&self) -> &str;

    async fn generate_text(
        &self,
        request: ModelRequest,
    ) -> Result<ModelCompletion, ModelProviderError>;

    async fn stream_generate(
        &self,
        request: ModelRequest,
    ) -> Result<ModelStream, ModelProviderError>;

    async fn health(&self) -> ModelProviderHealth;
}
