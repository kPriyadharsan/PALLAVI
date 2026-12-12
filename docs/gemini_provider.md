# Hosted Gemini Model Provider (`ModelProvider`)

## Provider Abstraction & Gemini Adapter

- **Application Contract (`crates/application/src/llm.rs`)**: Defines provider-independent `ModelProvider`, `ModelRequest`, `ModelMessage`, `ModelConfiguration`, `ModelStreamEvent`, `ModelProviderError`, and `ModelProviderHealth`. Core agent orchestration never depends directly on Gemini JSON schemas.
- **Concrete Implementation (`crates/infrastructure/src/llm/gemini.rs`)**: `GeminiModelProvider` invokes Google's official Generative Language API:
  - Unary: `POST {base_url}/v1beta/models/{model}:generateContent`
  - Streaming: `POST {base_url}/v1beta/models/{model}:streamGenerateContent?alt=sse`
  - Authentication: Always sent via HTTP header `x-goog-api-key` (never in URL query parameters), wrapped in `RedactedString` so `Debug` output and logs print `[REDACTED]`.
  - Default model: `gemini-3.8-flash` (configurable via `PALLAVI_GEMINI_MODEL`).

## Stream Parsing & Safety Filtering

`SseFrameParser` buffers arbitrary network `Bytes` chunks into complete UTF-8 SSE frames supporting `\n` and `\r\n`, comment keep-alives (`: ...`), multi-line `data:` concatenation, and `[DONE]` termination:

- **Thinking / Internal Reasoning Suppression**: Parts carrying `"thought": true` are explicitly skipped before reaching chat history or client `message.delta` streams.
- **M07.1 Tool-Call Guardrail**: Any `functionCall`, `executableCode`, or `codeExecutionResult` part emits `ModelStreamEvent::UnsupportedOutput`, logs `run.unsupported_output`, fails the run cleanly with `unsupported_model_output`, and persists no assistant reply.
- **Honest Health Reporting**: `GET /api/v1/agent/health` reports `configured: false`, `status: "unconfigured"` when `PALLAVI_GEMINI_API_KEY` is blank, and `configured: true`, `available: true`, `status: "configured_unverified"` when configured (without hitting external quota during health checks).

## Error Classification & Retry Policy

- **Pre-delta retry only**: `RateLimited` (honoring `Retry-After`), `Timeout`, `Network`, and `ProviderInternal` may retry once *before* opening a stream and delivering output.
- **Post-delta no-replay**: Once any stream chunk begins, errors emit `StreamLoopOutcome::Failed` directly — PALLAVI never replays a full Gemini request mid-stream.
- Non-retryable `InvalidAuth` (401/403), `QuotaExhausted` (429 quota), `ModelUnavailable` (404), and `InvalidResponse` (400 / safety blocks) fail immediately without retry.
