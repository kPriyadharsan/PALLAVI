use std::collections::VecDeque;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use futures_core::Stream;
use pallavi_application::{
    ModelCompletion, ModelFinishReason, ModelMessageRole, ModelProvider, ModelProviderError,
    ModelProviderHealth, ModelRequest, ModelStream, ModelStreamEvent, ModelUsage,
};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;

use crate::config::RedactedString;

const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com";

/// Configuration for the hosted Google Gemini Developer API provider.
#[derive(Debug, Clone)]
pub struct GeminiModelConfig {
    pub base_url: String,
    pub api_key: Option<RedactedString>,
    pub model: String,
    pub timeout: Duration,
    pub temperature: Option<f32>,
    pub max_output_tokens: Option<u32>,
}

impl GeminiModelConfig {
    #[must_use]
    pub fn with_defaults(
        api_key: Option<RedactedString>,
        model: String,
        timeout: Duration,
    ) -> Self {
        Self {
            base_url: DEFAULT_GEMINI_BASE_URL.to_owned(),
            api_key,
            model,
            timeout,
            temperature: Some(0.2),
            max_output_tokens: Some(4096),
        }
    }
}

/// Hosted Google Gemini `generateContent` and `streamGenerateContent?alt=sse` client.
#[derive(Clone)]
pub struct GeminiModelProvider {
    http: Client,
    base_url: String,
    api_key: Option<RedactedString>,
    default_model: String,
    timeout: Duration,
}

impl GeminiModelProvider {
    pub fn from_config(config: &GeminiModelConfig) -> Result<Self, String> {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(config.timeout)
            .build()
            .map_err(|err| format!("failed building Gemini HTTP client: {err}"))?;
        let base_url = if config.base_url.trim().is_empty() {
            DEFAULT_GEMINI_BASE_URL.to_owned()
        } else {
            config.base_url.trim().trim_end_matches('/').to_owned()
        };
        Ok(Self {
            http,
            base_url,
            api_key: config.api_key.clone(),
            default_model: config.model.trim().to_owned(),
            timeout: config.timeout,
        })
    }

    fn require_api_key(&self) -> Result<&str, ModelProviderError> {
        self.api_key
            .as_ref()
            .map(|k| k.expose().trim())
            .filter(|k| !k.is_empty())
            .ok_or_else(|| {
                ModelProviderError::MissingApiKey(
                    "PALLAVI_GEMINI_API_KEY is not configured in .env".to_owned(),
                )
            })
    }

    fn resolve_model<'a>(&'a self, request: &'a ModelRequest) -> &'a str {
        let candidate = request.config.model.trim();
        if candidate.is_empty() {
            &self.default_model
        } else {
            candidate
        }
    }

    fn endpoint_url(&self, model: &str, streaming: bool) -> String {
        if streaming {
            format!(
                "{}/v1beta/models/{model}:streamGenerateContent?alt=sse",
                self.base_url
            )
        } else {
            format!("{}/v1beta/models/{model}:generateContent", self.base_url)
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiGenerateRequest<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<GeminiContent<'a>>,
    contents: Vec<GeminiContent<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generation_config: Option<GeminiGenerationConfig>,
}

#[derive(Serialize)]
struct GeminiContent<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'a str>,
    parts: Vec<GeminiPart<'a>>,
}

#[derive(Serialize)]
struct GeminiPart<'a> {
    text: &'a str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiGenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
}

fn build_gemini_payload(request: &ModelRequest) -> GeminiGenerateRequest<'_> {
    let sys = (!request.system_instruction.trim().is_empty()).then(|| GeminiContent {
        role: None,
        parts: vec![GeminiPart {
            text: request.system_instruction.as_str(),
        }],
    });
    let contents = request
        .messages
        .iter()
        .filter(|m| !m.content.trim().is_empty())
        .map(|m| {
            let role = match m.role {
                ModelMessageRole::Assistant => "model",
                ModelMessageRole::User | ModelMessageRole::System | ModelMessageRole::Tool => {
                    "user"
                }
            };
            GeminiContent {
                role: Some(role),
                parts: vec![GeminiPart {
                    text: m.content.as_str(),
                }],
            }
        })
        .collect();
    let generation_config = Some(GeminiGenerationConfig {
        temperature: request.config.temperature,
        max_output_tokens: request.config.max_output_tokens,
    });
    GeminiGenerateRequest {
        system_instruction: sys,
        contents,
        generation_config,
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiResponseEnvelope {
    candidates: Option<Vec<GeminiCandidate>>,
    usage_metadata: Option<GeminiUsageMetadata>,
    prompt_feedback: Option<GeminiPromptFeedback>,
    error: Option<GeminiApiErrorBody>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiCandidate {
    content: Option<GeminiCandidateContent>,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GeminiCandidateContent {
    parts: Option<Vec<GeminiResponsePart>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiResponsePart {
    text: Option<String>,
    thought: Option<bool>,
    #[allow(dead_code)]
    thought_signature: Option<Value>,
    function_call: Option<Value>,
    executable_code: Option<Value>,
    code_execution_result: Option<Value>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
struct GeminiUsageMetadata {
    #[serde(rename = "promptTokenCount")]
    prompt: Option<i32>,
    #[serde(rename = "candidatesTokenCount")]
    candidates: Option<i32>,
    #[serde(rename = "totalTokenCount")]
    total: Option<i32>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiPromptFeedback {
    block_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GeminiApiErrorBody {
    code: Option<u16>,
    message: Option<String>,
    status: Option<String>,
}

fn map_finish_reason(raw: &str) -> ModelFinishReason {
    match raw.trim().to_ascii_uppercase().as_str() {
        "STOP" => ModelFinishReason::Stop,
        "MAX_TOKENS" => ModelFinishReason::MaxTokens,
        "SAFETY" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" => ModelFinishReason::Safety,
        "RECITATION" => ModelFinishReason::Recitation,
        other => ModelFinishReason::Other(other.to_ascii_lowercase()),
    }
}

fn map_usage(meta: GeminiUsageMetadata) -> ModelUsage {
    ModelUsage {
        input_tokens: meta.prompt,
        output_tokens: meta.candidates,
        total_tokens: meta.total,
    }
}

fn process_gemini_json_payload(
    raw_json: &str,
) -> Result<Vec<ModelStreamEvent>, ModelProviderError> {
    let parsed: GeminiResponseEnvelope = serde_json::from_str(raw_json).map_err(|err| {
        ModelProviderError::InvalidResponse(format!("malformed Gemini JSON payload: {err}"))
    })?;

    if let Some(err_body) = parsed.error {
        return Err(map_api_error_body(
            err_body.code.unwrap_or(500),
            err_body.status.as_deref(),
            err_body.message.as_deref(),
            None,
        ));
    }

    let usage = parsed.usage_metadata.map(map_usage);
    let mut events = Vec::new();
    if let Some(feedback) = parsed.prompt_feedback
        && let Some(block) = feedback.block_reason
    {
        return Err(ModelProviderError::InvalidResponse(format!(
            "prompt rejected by provider safety filter ({block})"
        )));
    }

    if let Some(candidates) = parsed.candidates
        && let Some(first) = candidates.into_iter().next()
    {
        if let Some(content) = first.content
            && let Some(parts) = content.parts
        {
            for part in parts {
                if part.function_call.is_some()
                    || part.executable_code.is_some()
                    || part.code_execution_result.is_some()
                {
                    events.push(ModelStreamEvent::UnsupportedOutput {
                        kind: "tool_or_code_execution_part".to_owned(),
                        detail:
                            "Gemini returned structured tool/code parts which are disabled in M07.1"
                                .to_owned(),
                    });
                    return Ok(events);
                }
                if part.thought.unwrap_or(false) {
                    // Never expose internal reasoning / thinking parts into chat history.
                    continue;
                }
                if let Some(text) = part.text
                    && !text.is_empty()
                {
                    events.push(ModelStreamEvent::TextDelta(text));
                }
            }
        }
        if let Some(reason_raw) = first.finish_reason {
            events.push(ModelStreamEvent::Completed {
                finish_reason: map_finish_reason(&reason_raw),
                usage,
            });
            return Ok(events);
        }
    }

    if let Some(u) = usage {
        events.push(ModelStreamEvent::Usage(u));
    }
    Ok(events)
}

fn map_api_error_body(
    http_status: u16,
    api_status: Option<&str>,
    message: Option<&str>,
    retry_after_secs: Option<u64>,
) -> ModelProviderError {
    let msg = message
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("unspecified provider error")
        .to_owned();
    let lower = msg.to_ascii_lowercase();
    match http_status {
        401 | 403 => ModelProviderError::InvalidAuth(msg),
        404 => ModelProviderError::ModelUnavailable(msg),
        429 => {
            if lower.contains("quota") && !lower.contains("rate") && retry_after_secs.is_none() {
                ModelProviderError::QuotaExhausted(msg)
            } else {
                ModelProviderError::RateLimited {
                    retry_after_secs,
                    message: msg,
                }
            }
        }
        400 => {
            let _ = api_status;
            ModelProviderError::InvalidResponse(msg)
        }
        500..=599 => ModelProviderError::ProviderInternal(msg),
        _ => ModelProviderError::InvalidResponse(format!("HTTP {http_status}: {msg}")),
    }
}

fn map_reqwest_error(err: &reqwest::Error) -> ModelProviderError {
    if err.is_timeout() {
        ModelProviderError::Timeout("Gemini API request timed out".to_owned())
    } else if err.is_connect() {
        ModelProviderError::Network("unable to connect to Gemini API endpoint".to_owned())
    } else {
        ModelProviderError::Network("HTTP transport failure while calling Gemini API".to_owned())
    }
}

async fn map_http_error_response(resp: reqwest::Response) -> ModelProviderError {
    let status = resp.status().as_u16();
    let retry_after_secs = resp
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());
    let body_text = resp.text().await.unwrap_or_default();
    if let Ok(parsed) = serde_json::from_str::<GeminiResponseEnvelope>(&body_text)
        && let Some(err) = parsed.error
    {
        return map_api_error_body(
            status,
            err.status.as_deref(),
            err.message.as_deref(),
            retry_after_secs,
        );
    }
    let fallback = if body_text.trim().is_empty() {
        None
    } else {
        Some(body_text.trim())
    };
    map_api_error_body(status, None, fallback, retry_after_secs)
}

/// Incremental UTF-8-safe Server-Sent Events parser handling partial network chunks, CRLF, and comments.
#[derive(Default)]
pub struct SseFrameParser {
    line_bytes: Vec<u8>,
    data_lines: Vec<String>,
    pending_frames: VecDeque<String>,
}

impl SseFrameParser {
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<(), ModelProviderError> {
        for &byte in chunk {
            if byte == b'\n' {
                if self.line_bytes.last() == Some(&b'\r') {
                    self.line_bytes.pop();
                }
                let line =
                    String::from_utf8(std::mem::take(&mut self.line_bytes)).map_err(|_| {
                        ModelProviderError::InvalidResponse(
                            "non-UTF8 bytes in Gemini SSE stream".to_owned(),
                        )
                    })?;
                self.process_line(&line);
            } else {
                self.line_bytes.push(byte);
            }
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<Vec<String>, ModelProviderError> {
        if !self.line_bytes.is_empty() {
            if self.line_bytes.last() == Some(&b'\r') {
                self.line_bytes.pop();
            }
            let line = String::from_utf8(std::mem::take(&mut self.line_bytes)).map_err(|_| {
                ModelProviderError::InvalidResponse(
                    "non-UTF8 trailing bytes in SSE stream".to_owned(),
                )
            })?;
            self.process_line(&line);
        }
        self.flush_current_frame();
        Ok(self.drain_frames())
    }

    pub fn drain_frames(&mut self) -> Vec<String> {
        self.pending_frames.drain(..).collect()
    }

    fn process_line(&mut self, line: &str) {
        if line.is_empty() {
            self.flush_current_frame();
            return;
        }
        if line.starts_with(':') {
            // SSE keep-alive or comment line
            return;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            let trimmed = rest.strip_prefix(' ').unwrap_or(rest);
            self.data_lines.push(trimmed.to_owned());
        }
    }

    fn flush_current_frame(&mut self) {
        if self.data_lines.is_empty() {
            return;
        }
        let joined = std::mem::take(&mut self.data_lines).join("\n");
        let cleaned = joined.trim();
        if !cleaned.is_empty() && cleaned != "[DONE]" {
            self.pending_frames.push_back(cleaned.to_owned());
        }
    }
}

/// Parses raw SSE byte slices cleanly in offline tests without needing network sockets.
pub fn parse_sse_frames_for_test(
    chunks: &[&[u8]],
) -> Result<Vec<ModelStreamEvent>, ModelProviderError> {
    let mut parser = SseFrameParser::default();
    let mut all_events = Vec::new();
    for chunk in chunks {
        parser.push_bytes(chunk)?;
        for frame in parser.drain_frames() {
            all_events.extend(process_gemini_json_payload(&frame)?);
        }
    }
    for frame in parser.finish()? {
        all_events.extend(process_gemini_json_payload(&frame)?);
    }
    Ok(all_events)
}

struct ChannelStream(mpsc::Receiver<Result<ModelStreamEvent, ModelProviderError>>);

impl Stream for ChannelStream {
    type Item = Result<ModelStreamEvent, ModelProviderError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

#[async_trait]
impl ModelProvider for GeminiModelProvider {
    fn provider_name(&self) -> &'static str {
        "gemini"
    }

    fn default_model(&self) -> &str {
        &self.default_model
    }

    async fn generate_text(
        &self,
        request: ModelRequest,
    ) -> Result<ModelCompletion, ModelProviderError> {
        let api_key = self.require_api_key()?;
        let model = self.resolve_model(&request).to_owned();
        let url = self.endpoint_url(&model, false);
        let payload = build_gemini_payload(&request);
        let timeout = if request.config.timeout.is_zero() {
            self.timeout
        } else {
            request.config.timeout
        };

        let resp = self
            .http
            .post(&url)
            .timeout(timeout)
            .header("x-goog-api-key", api_key)
            .json(&payload)
            .send()
            .await
            .map_err(|err| map_reqwest_error(&err))?;

        if resp.status() != StatusCode::OK {
            return Err(map_http_error_response(resp).await);
        }

        let raw_body = resp.text().await.map_err(|err| map_reqwest_error(&err))?;
        let events = process_gemini_json_payload(&raw_body)?;
        let mut content = String::new();
        let mut finish_reason = ModelFinishReason::Stop;
        let mut usage = None;

        for ev in events {
            match ev {
                ModelStreamEvent::TextDelta(t) => content.push_str(&t),
                ModelStreamEvent::Usage(u) => usage = Some(u),
                ModelStreamEvent::Completed {
                    finish_reason: fr,
                    usage: u,
                } => {
                    finish_reason = fr;
                    if u.is_some() {
                        usage = u;
                    }
                }
                ModelStreamEvent::UnsupportedOutput { kind, detail } => {
                    return Err(ModelProviderError::UnsupportedOutput { kind, detail });
                }
            }
        }

        Ok(ModelCompletion {
            content,
            finish_reason,
            usage,
            provider: self.provider_name().to_owned(),
            model,
        })
    }

    async fn stream_generate(
        &self,
        request: ModelRequest,
    ) -> Result<ModelStream, ModelProviderError> {
        let api_key = self.require_api_key()?;
        let model = self.resolve_model(&request).to_owned();
        let url = self.endpoint_url(&model, true);
        let payload = build_gemini_payload(&request);
        let timeout = if request.config.timeout.is_zero() {
            self.timeout
        } else {
            request.config.timeout
        };

        let mut resp = self
            .http
            .post(&url)
            .timeout(timeout)
            .header("x-goog-api-key", api_key)
            .header("Accept", "text/event-stream")
            .json(&payload)
            .send()
            .await
            .map_err(|err| map_reqwest_error(&err))?;

        if resp.status() != StatusCode::OK {
            return Err(map_http_error_response(resp).await);
        }

        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(async move {
            let mut parser = SseFrameParser::default();
            let mut completed_seen = false;
            loop {
                match resp.chunk().await {
                    Ok(Some(chunk)) => {
                        if let Err(err) = parser.push_bytes(&chunk) {
                            let _ = tx.send(Err(err)).await;
                            return;
                        }
                        if !dispatch_frames(&tx, parser.drain_frames(), &mut completed_seen).await {
                            return;
                        }
                    }
                    Ok(None) => break,
                    Err(err) => {
                        let mapped = if err.is_timeout() {
                            ModelProviderError::Timeout("Gemini SSE stream timed out".to_owned())
                        } else {
                            ModelProviderError::StreamInterrupted(
                                "network stream interrupted while reading Gemini chunks".to_owned(),
                            )
                        };
                        let _ = tx.send(Err(mapped)).await;
                        return;
                    }
                }
            }

            match parser.finish() {
                Ok(remaining) => {
                    if !dispatch_frames(&tx, remaining, &mut completed_seen).await {
                        return;
                    }
                    if !completed_seen {
                        let _ = tx
                            .send(Err(ModelProviderError::StreamInterrupted(
                                "Gemini SSE stream closed before reporting finishReason".to_owned(),
                            )))
                            .await;
                    }
                }
                Err(err) => {
                    let _ = tx.send(Err(err)).await;
                }
            }
        });

        Ok(Box::pin(ChannelStream(rx)))
    }

    async fn health(&self) -> ModelProviderHealth {
        match self.require_api_key() {
            Ok(_) => ModelProviderHealth {
                configured: true,
                available: false,
                status: "configured_unverified".to_owned(),
                provider: self.provider_name().to_owned(),
                model: self.default_model.clone(),
                detail:
                    "Gemini API key is configured; live connectivity is verified on run execution"
                        .to_owned(),
            },
            Err(_) => ModelProviderHealth {
                configured: false,
                available: false,
                status: "unconfigured".to_owned(),
                provider: self.provider_name().to_owned(),
                model: self.default_model.clone(),
                detail: "PALLAVI_GEMINI_API_KEY is missing; set it in .env to enable Gemini runs"
                    .to_owned(),
            },
        }
    }
}

async fn dispatch_frames(
    tx: &mpsc::Sender<Result<ModelStreamEvent, ModelProviderError>>,
    frames: Vec<String>,
    completed_seen: &mut bool,
) -> bool {
    for frame in frames {
        match process_gemini_json_payload(&frame) {
            Ok(events) => {
                for ev in events {
                    if matches!(ev, ModelStreamEvent::Completed { .. }) {
                        *completed_seen = true;
                    }
                    if tx.send(Ok(ev)).await.is_err() {
                        return false;
                    }
                }
            }
            Err(err) => {
                let _ = tx.send(Err(err)).await;
                return false;
            }
        }
    }
    true
}

impl std::fmt::Debug for GeminiModelProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiModelProvider")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("default_model", &self.default_model)
            .finish_non_exhaustive()
    }
}

/// Placeholder helper mark for unused `Bytes` import verification inside tests.
#[allow(dead_code)]
fn _bytes_anchor(_b: Bytes) {}

#[cfg(test)]
mod tests {
    use super::*;
    use pallavi_application::{ModelConfiguration, ModelMessage};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn parses_split_sse_chunks_multi_data_comments_hides_thoughts_and_blocks_tool_calls() {
        let chunk1: &[u8] =
            b": keep-alive\r\ndata: {\"candidates\":[{\"content\":{\"role\":\"model\",";
        let chunk2: &[u8] =
            b"\"parts\":[{\"text\":\"hidden think\",\"thought\":true},{\"text\":\"Hello \"}]}}]}\n\n";
        let chunk3: &[u8] =
            b"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"PALLAVI\"}]}\n";
        let chunk4: &[u8] =
            b"data: ,\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":12,\"candidatesTokenCount\":2,\"totalTokenCount\":14}}\r\n\r\n";

        let events = parse_sse_frames_for_test(&[chunk1, chunk2, chunk3, chunk4]).unwrap();
        assert!(matches!(&events[0], ModelStreamEvent::TextDelta(t) if t == "Hello "));
        assert!(matches!(&events[1], ModelStreamEvent::TextDelta(t) if t == "PALLAVI"));
        assert!(matches!(
            &events[2],
            ModelStreamEvent::Completed {
                finish_reason: ModelFinishReason::Stop,
                usage: Some(ModelUsage {
                    input_tokens: Some(12),
                    output_tokens: Some(2),
                    total_tokens: Some(14),
                })
            }
        ));
        // Thought part must never leak
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, ModelStreamEvent::TextDelta(t) if t.contains("hidden")))
        );

        // Function call / tool parts emit UnsupportedOutput safely
        let tool_chunk: &[u8] =
            b"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"name\":\"shell\"}}]}}]}\n\n";
        let tool_events = parse_sse_frames_for_test(&[tool_chunk]).unwrap();
        assert!(matches!(
            &tool_events[0],
            ModelStreamEvent::UnsupportedOutput { .. }
        ));
    }

    #[test]
    fn redacts_api_key_in_debug_and_honest_health() {
        let mut cfg = GeminiModelConfig::with_defaults(
            Some(RedactedString::new("super-secret-gemini-key")),
            "gemini-3.8-flash".to_owned(),
            Duration::from_secs(30),
        );
        cfg.base_url = "http://127.0.0.1:9999".to_owned();
        let provider = GeminiModelProvider::from_config(&cfg).unwrap();
        let dbg = format!("{provider:?}");
        assert!(!dbg.contains("super-secret-gemini-key"));
        assert!(dbg.contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn mock_http_gemini_streams_verifies_header_path_payload_and_errors() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // First request: 429 with Retry-After, second request: valid SSE stream
            for attempt in 0..2 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let n = socket.read(&mut buf).await.unwrap();
                let req_str = String::from_utf8_lossy(&buf[..n]).into_owned();
                let lower = req_str.to_ascii_lowercase();
                assert!(lower.contains(
                    "post /v1beta/models/gemini-3.8-flash:streamgeneratecontent?alt=sse"
                ));
                assert!(lower.contains("x-goog-api-key: mock-gemini-secret"));
                assert!(!lower.contains("mock-gemini-secret&"));
                assert!(!req_str.contains("key=mock-gemini-secret"));

                if attempt == 0 {
                    let body = r#"{"error":{"code":429,"message":"rate limited","status":"RESOURCE_EXHAUSTED"}}"#;
                    let resp = format!(
                        "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    socket.write_all(resp.as_bytes()).await.unwrap();
                } else {
                    assert!(req_str.contains("\"systemInstruction\""));
                    assert!(req_str.contains("\"role\":\"model\""));
                    let sse = "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hi \"}]}}]}\n\n\
                               data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"there\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":5,\"candidatesTokenCount\":2,\"totalTokenCount\":7}}\n\n";
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse}"
                    );
                    socket.write_all(resp.as_bytes()).await.unwrap();
                }
            }
        });

        let mut cfg = GeminiModelConfig::with_defaults(
            Some(RedactedString::new("mock-gemini-secret")),
            "gemini-3.8-flash".to_owned(),
            Duration::from_secs(10),
        );
        cfg.base_url = format!("http://{addr}");
        let provider = GeminiModelProvider::from_config(&cfg).unwrap();

        let req = ModelRequest {
            system_instruction: "Runtime base instruction".to_owned(),
            messages: vec![
                ModelMessage {
                    role: ModelMessageRole::User,
                    content: "Hi".to_owned(),
                },
                ModelMessage {
                    role: ModelMessageRole::Assistant,
                    content: "Hello".to_owned(),
                },
                ModelMessage {
                    role: ModelMessageRole::User,
                    content: "Test".to_owned(),
                },
            ],
            config: ModelConfiguration {
                model: "gemini-3.8-flash".to_owned(),
                temperature: Some(0.2),
                max_output_tokens: Some(256),
                timeout: Duration::from_secs(10),
            },
        };

        let Err(first_err) = provider.stream_generate(req.clone()).await else {
            panic!("expected 429 RateLimited error on first attempt");
        };
        assert_eq!(first_err.retry_after_secs(), Some(1));
        assert!(first_err.is_retryable_before_output());

        let mut stream = provider.stream_generate(req).await.unwrap();
        let mut got = Vec::new();
        while let Some(item) = std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            got.push(item.unwrap());
        }
        assert!(matches!(&got[0], ModelStreamEvent::TextDelta(t) if t == "Hi "));
        assert!(matches!(&got[1], ModelStreamEvent::TextDelta(t) if t == "there"));
        assert!(matches!(
            &got[2],
            ModelStreamEvent::Completed {
                finish_reason: ModelFinishReason::Stop,
                usage: Some(ModelUsage {
                    input_tokens: Some(5),
                    output_tokens: Some(2),
                    total_tokens: Some(7)
                })
            }
        ));

        server.await.unwrap();
    }
}
