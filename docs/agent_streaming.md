# Agent SSE Streaming Protocol (`GET /api/v1/agent/runs/{run_id}/events`)

## Event Format & Wire Framing

Each event read from `agent_run_events` (replay + live coalesced broadcast) is emitted using `axum::response::sse::Sse` with `Cache-Control: no-cache` and `X-Accel-Buffering: no`:

- **`id:`** Monotonic integer `sequence_number` (1, 2, 3...)
- **`event:`** `run.queued`, `run.started`, `run.resumed`, `message.started`, `message.delta`, `message.completed`, `run.completed`, `run.failed`, `run.cancelled`, `run.interrupted`, or `run.unsupported_output`
- **`data:`** JSON-serialized `AgentRunEventDto` (`id`, `run_id`, `sequence_number`, `event_type`, `payload`, `created_at`)
- Keep-alive comments are emitted every `PALLAVI_AGENT_SSE_HEARTBEAT_SECS` (default `15`s).

## Replay, Ordering & Lag Recovery

1. **Cursor Resolution**: If the HTTP request includes `Last-Event-ID: <seq>`, it takes precedence over `?after_sequence=<seq>`; otherwise `0` replays from the start of the run.
2. **Race-Free Subscription**: `subscribe_run_events` attaches a `tokio::sync::broadcast::Receiver` **before** querying `SELECT ... FROM agent_run_events WHERE sequence_number > $2 ORDER BY sequence_number ASC`.
3. **Deduplication**: Both persisted replay items and live broadcast events advance `last_seq`; any duplicate with `sequence_number <= last_seq` is dropped.
4. **Slow-Consumer Recovery**: If `live_rx.recv()` returns `RecvError::Lagged`, `flush_persisted_catchup` loads missing sequences directly from PostgreSQL cleanly without dropping deltas.
5. **Disconnect Independence**: Dropping the HTTP/TCP SSE connection ends only the `mpsc` forwarder task; the background `AgentRuntimeSupervisor` task completes normally unless `POST /api/v1/agent/runs/{run_id}/cancel` is called.

## Client Consumption Notes

Browser `EventSource` does not support custom `Authorization: Bearer` headers natively, so authenticated web clients should consume `GET /api/v1/agent/runs/{run_id}/events` with `fetch()`:

```javascript
const response = await fetch(`/api/v1/agent/runs/${runId}/events`, {
  headers: {
    Authorization: `Bearer ${token}`,
    Accept: "text/event-stream",
    ...(lastEventId ? { "Last-Event-ID": String(lastEventId) } : {}),
  },
});
const reader = response.body.getReader();
```

CORS explicitly allows `Authorization`, `Accept`, `Content-Type`, `X-Request-Id`, `Idempotency-Key`, and `Last-Event-ID`.
