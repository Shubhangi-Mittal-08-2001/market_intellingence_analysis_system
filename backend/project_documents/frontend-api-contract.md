# MarketLens Frontend API Contract

This contract describes the routes and JSON fields implemented by the FastAPI backend. Paths are relative to the configured API base URL. The frontend reads `VITE_API_URL` and defaults to `http://localhost:8000`.

## HTTP conventions

- Send `Authorization: Bearer <access_token>` for workspace routes when Auth0 is enabled. The API validates the token and resolves the role. Review and calibration routes require the `admin` role. `GET /health` is public.
- With backend authentication disabled, workspace dependencies use the shared anonymous identity. Anonymous query history requests require a `session_id`. Session listing and administrator review routes return 403 for anonymous callers.
- Send `application/json` for JSON request bodies. Uploads use `multipart/form-data`. Let the browser set the multipart boundary when using `FormData`.
- UUIDs are strings. Session, query history, and review timestamps are JSON datetime strings. Document list dates and document date filters use `dd-mm-yyyy`.
- List routes return JSON arrays. `limit` and `offset` are query parameters. An empty result is an empty array.
- Explicit HTTP errors generally use `{"detail": "message"}`. FastAPI validation on document, session, and evaluation routes can return a `detail` array. Query and history routes use a custom handler that converts request validation failures to a string `detail`.

## Endpoint index

| Method | Path | Successful response |
| --- | --- | --- |
| GET | `/health` | 200 with `{"status":"ok"}` |
| POST | `/upload` | 200 with `DocumentUpload` |
| GET | `/documents` | 200 with `DocumentSummary[]` |
| GET | `/documents/{document_id}/content` | 200 with original file bytes |
| POST | `/sessions` | 201 with `SessionCreated` |
| GET | `/sessions` | 200 with `SessionSummary[]` |
| POST | `/query` | 200 with `QueryResponse`, or 202 with `HandoffResponse` |
| POST | `/query/stream` | 200 with an `application/x-ndjson` stream of progress and a terminal result or error |
| GET | `/queries` | 200 with `HistorySummary[]` |
| GET | `/queries/{query_id}` | 200 with `HistoryDetail` |
| GET | `/queries/{query_id}/evaluation-review` | 200 with `ReviewContext` |
| POST | `/queries/{query_id}/evaluation-review` | 200 with `ReviewSaved` |
| GET | `/evaluation/pending-reviews` | 200 with `PendingReview[]` |
| GET | `/evaluation/calibration` | 200 with `CalibrationReport` |

FastAPI also serves `GET /openapi.json`, `GET /docs`, `GET /docs/oauth2-redirect`, and `GET /redoc` using its default configuration. The OpenAPI endpoint serves the machine-readable schema. The other three are documentation UI routes.

## Health

**`GET /health`** accepts no application parameters. It returns `{"status":"ok"}` when the handler responds. The handler performs no database or provider checks. [Health route](../app/routes/health.py)

## Documents

### Upload a file

**`POST /upload`** requires one multipart field named `file`. The default allowed extensions are `.pdf`, `.docx`, `.txt`, and `.xlsx`. The default maximum size is 204,800 KB. Both are configurable. A successful upload returns `processed` after ingestion finishes. A matching completed upload returns `already_processed` with `duplicate: true` and the existing document ID.

| HTTP | Condition |
| --- | --- |
| 400 | Unsupported extension, missing filename on the supplied part, or empty file. |
| 409 | Matching upload already processing, or a failed upload could not be reserved for retry. |
| 413 | File exceeds the configured limit. |
| 422 | Required multipart field missing or invalid. |
| 500 | Document processing failed. |

### List documents

**`GET /documents`** lists documents for the current user. All parameters are optional.

| Parameter | Accepted value |
| --- | --- |
| `status` | `processing`, `processed`, or `failed` |
| `filename` | Case-insensitive filename search string |
| `content_type` | Exact content type string |
| `created_at_from`, `created_at_to` | Date bounds in `dd-mm-yyyy`; start must be on or before end |
| `limit` | Integer 1–20, default 10 |
| `offset` | Nonnegative integer, default 0 |

The result is newest first. Invalid filters or pagination can return 422.

### Read original content

**`GET /documents/{document_id}/content`** requires a document UUID. The API enforces ownership and returns 404 when it cannot find a document for that owner. On success, read the response as bytes or a browser `Blob`. The route sets the stored `Content-Type`, an inline `Content-Disposition` with an encoded filename, `Cache-Control: private, no-store`, and `X-Content-Type-Options: nosniff`.

```ts
type DocumentStatus = "processing" | "processed" | "failed"

interface DocumentStatistics {
  chunks_created: number
  content_types: Record<string, number>
  image_captions_generated: number
  embeddings_generated: number
  size_bytes: number
}

interface DocumentUpload extends DocumentStatistics {
  document_id: string
  filename: string
  status: "processed" | "already_processed"
  duplicate: boolean
}

interface DocumentSummary extends DocumentStatistics {
  document_id: string
  filename: string
  content_type: string
  status: DocumentStatus
  active_status: boolean
  created_at: string
  updated_at: string
}
```

`chunks_created` counts searchable nodes, which can include text, tables, and image captions. [Document routes](../app/routes/document.py) · [Upload schema](../app/schema/upload_document.py) · [Document list schema](../app/schema/document_response.py)

## Sessions

**`POST /sessions`** takes no request body. It creates a session for the current identity and returns 201. Use the returned `session_id` in query submissions.

**`GET /sessions`** accepts optional `user_id`, `limit` (1–100, default 10), and `offset` (minimum 0, default 0). A user can list their own sessions. An administrator can supply `user_id` to filter by owner or omit it to list across users. Unauthorized listing returns 403. Mapped session persistence failures return 502.

With Auth0 enabled, `user_id` is the token subject. The backend obtains email from Auth0 for its internal owner mapping. Clients continue to send the bearer token and use `user_id` for owner filters. The session response fields are listed below.

```ts
interface SessionCreated {
  session_id: string
  created_at: string
}

interface SessionSummary extends SessionCreated {
  user_id: string
  last_activity_at: string
}
```

[Session routes](../app/routes/sessions.py) · [Session schemas](../app/schema/query_session.py)

## Submit a query

`POST /query` and `POST /query/stream` accept the same authenticated JSON request.

```ts
interface QueryRequest {
  query: string
  session_id: string
  top_k?: number
  document_ids?: string[]
}
```

- `query` must contain a letter or digit and be 1–4,000 characters. Input guardrails also apply.
- `session_id` is the UUID of an existing session owned by the current identity.
- `top_k` is an integer from 1–20 and defaults to 5 unless configured otherwise. Use returned counts to display actual evidence usage.
- `document_ids` holds up to 100 unique document UUIDs. Omission or an empty array leaves eligible user-document search unrestricted. For in-scope and mixed requests, each selected document must be selectable by the current user.
- Extra JSON fields are rejected.

| HTTP | Payload | Meaning |
| --- | --- | --- |
| 200 | `QueryResponse` with `ready` | Answer is available. |
| 200 | `QueryResponse` with `out_of_scope` | Scope guidance, empty citations, and empty retrieval summary. |
| 202 | `HandoffResponse` with `pending_human_review` | Review email sent and answer withheld. |
| 503 | `HandoffResponse` with `handoff_notification_failed` | Review notification failed and answer withheld. |
| 503 | `QueryResponse` with `temporarily_unavailable` | Scope classifier unavailable, with a retry message and empty retrieval summary. |
| 503 | Error with `detail` | Unexpected query execution error. |
| 422 | Error with `detail` | Invalid request, guarded or blocked question, or invalid document selection. |
| 404 | Error with `detail` | Session missing or inaccessible. |
| 502 | Error with `detail` | Mapped retrieval or persistence failure. |

Inspect the 503 body for `answer_status` or `detail` before choosing what to display. The route and schema also recognize `clarification` and `no_evidence` as HTTP 200 statuses, although the current query service does not emit them. Empty evidence on the research path triggers handoff.

### Live query stream

The chat client submits to `POST /query/stream`. Authentication and request-body validation take place before the stream opens and can return HTTP errors. An open stream uses HTTP 200 and sends one JSON object per newline. Read `answer_status` in a terminal result to distinguish an answer, scope reply, or handoff.

| Event `type` | Fields and behavior |
| --- | --- |
| `stage` | `stage` identifies an active milestone, such as `scope`, `plan`, `records`, `competitor_analysis`, or `evaluate`. Stages can repeat across ReAct passes. |
| `tool_options` | `options` lists stage IDs for the tools available to the supervisor for this request. |
| `heartbeat` | Sent after 15 seconds without a queued event. The client can ignore it. |
| `result` | Terminal event. `data` contains the same `QueryResponse` or `HandoffResponse` payload as the JSON route. |
| `error` | Terminal event. `message` contains the public error from query processing. |

Progress events carry stage identifiers only. A disconnect can leave a submitted query running, so check conversation history before resubmitting an interrupted request. [Stream route](../app/routes/query.py) · [Frontend stream reader](../../frontend/src/queryProgressStream.ts)

```ts
type QueryType = "semantic" | "keyword" | "structured" | "hybrid"
type RetrievalMethod = "semantic" | "bm25" | "sql" | "mcp"

interface LLMAttempt {
  prompt: string
  provider: string
  model: string
  requested_model: string
  status: "succeeded" | "failed" | "cancelled" | "unknown"
  error_type: string | null
}

interface LLMUsage {
  llm_provider: string | null
  llm_model: string | null
  llm_attempts: LLMAttempt[]
}

interface QueryIdentity extends LLMUsage {
  query_id: string
  session_id: string
  query: string
}

interface QueryResponse extends QueryIdentity {
  answer: string | null
  answer_status: "ready" | "out_of_scope" | "temporarily_unavailable"
    | "clarification" | "no_evidence"
  session_memory_limit: number | null
  evidence_status: "sufficient" | "insufficient"
  citations: SourceCitation[]
  retrieval_summary: RetrievalSummary
  evaluation: AnswerEvaluation | null
}

interface HandoffResponse extends QueryIdentity {
  answer: null
  answer_status: "pending_human_review" | "handoff_notification_failed"
  handoff_reason: string
  handoff_notification_status: "sent" | "failed"
}

interface RetrievalSummary {
  query_type: QueryType | null
  retrieval_methods: RetrievalMethod[]
  retrieved_evidence_count: number
  cited_evidence_count: number
}

interface SourceCitation {
  citation_id: string
  evidence_id: string
  source_name: string
  source_references: string[]
  original_url: string | null
  publisher: string | null
  publication_date: string | null
  evidence_origin: "SQL" | "indexed_document" | "MCP"
  evidence_type: "structured_fact" | "source_reported_claim" | "derived_interpretation"
  entity_identity_match_status: string | null
  page_number: number | null
  excerpt: string
}
```

Use `citation_id` to match answer references such as `[S1]` to the citation array. `session_memory_limit` is populated when a ready turn fills or rolls the configured summary window. Handoff responses omit citation, retrieval summary, and evaluation fields. [Query routes](../app/routes/query.py) · [Query schemas](../app/schema/retrieval.py) · [Query service](../app/service/retrieval/query_service.py)

## Query history

**`GET /queries`** returns the current identity's query history. It accepts optional `session_id` (UUID), `limit` (1–20, default 10), and `offset` (minimum 0, default 0).

**`GET /queries/{query_id}`** returns one owned query with sources and retrieval details. The path parameter is a UUID. An optional `session_id` UUID further restricts the lookup. An absent or inaccessible query returns 404. For both routes anonymous callers must supply `session_id`, or receive 422. Mapped persistence errors return 502.

```ts
interface HistorySummary extends QueryIdentity {
  document_ids: string[]
  document_selection: Record<string, unknown> | null
  normalized_query: string | null
  query_type: QueryType | null
  human_handoff: Record<string, unknown> | null
  answer: string | null
  response_kind: string
  evidence_sufficient: boolean | null
  status: "started" | "completed" | "failed"
  error_stage: string | null
  created_at: string
  completed_at: string | null
}

interface HistoryDetail extends HistorySummary {
  top_k: number
  retrieval_methods: RetrievalMethod[]
  retrieval_plan: RetrievalPlan | null
  sources: SourceCitation[]
}

interface RetrievalPlan {
  query: string
  normalized_query: string
  query_type: QueryType
  retrieval_methods: RetrievalMethod[]
  sql_required: boolean
  semantic_search_required: boolean
  keyword_search_required: boolean
  reason: string
  execution_plan: string[]
  structured_query: StructuredQuery | null
  exact_match: boolean
}

interface StructuredQuery {
  target: "document_metadata" | "market_data"
  operation: "count" | "list"
  sort_direction: "asc" | "desc"
  status: DocumentStatus | null
  exclude_status: DocumentStatus | null
  content_type: string | null
  filename_contains: string | null
  created_at_from: string | null
  created_at_to: string | null
}
```

History uses processing `status` and `response_kind` instead of the live `answer_status`. Use `sources` for citations in the detail response. `document_selection` and `human_handoff` are JSON objects without a fixed nested schema in the history response model. [History routes](../app/routes/query.py) · [History schemas](../app/schema/query_history.py)

## Administrator review and calibration

All four operations require the `admin` role.

| Operation | Request | Result |
| --- | --- | --- |
| `GET /queries/{query_id}/evaluation-review` | Query UUID in the path. | `ReviewContext` with the stored draft, retrieved evidence, saved citations, and automated evaluation. |
| `POST /queries/{query_id}/evaluation-review` | Query UUID in the path and `ReviewRequest` JSON. | `ReviewSaved` with saved labels. |
| `GET /evaluation/pending-reviews` | Optional `limit` (1–100, default 50) and `offset` (minimum 0, default 0). | `PendingReview[]` for handoffs awaiting human labels. Check `notification_status` for the email outcome. |
| `GET /evaluation/calibration` | No application parameters. | `CalibrationReport` comparing automated scores with human labels. |

Review context and submission return 404 when a completed evaluation cannot be found. A missing admin role returns 403. Invalid parameters or review bodies return 422. Mapped read or write failures return 502.

```ts
interface ReviewRequest {
  faithfulness?: number | null
  relevance: number
  context_precision?: number | null
  evaluator_correct: boolean
  comments?: string | null
}

interface ReviewSaved {
  query_id: string
  saved: boolean
  review: Required<ReviewRequest>
}

interface ReviewContext extends LLMUsage {
  query_id: string
  query: string
  generated_answer: string
  retrieved_evidence: Record<string, unknown>[]
  citations: SourceCitation[]
  evaluation: AnswerEvaluation
}

interface PendingReview {
  query_id: string
  session_id: string
  user_id: string
  query: string
  created_at: string
  handoff_reason: string | null
  handoff_priority: string | null
  notification_status: "sent" | "failed" | null
}

interface MetricCalibrationResult {
  sample_count: number
  mean_absolute_error: number | null
}

interface CalibrationReport {
  reviewed_query_count: number
  evaluator_version: string
  faithfulness: MetricCalibrationResult
  relevance: MetricCalibrationResult
  context_precision: MetricCalibrationResult
  confidence_sample_count: number
  confidence_brier_score: number | null
  confidence_expected_calibration_error: number | null
}
```

Scores submitted in a review must be between 0 and 1 inclusive. Comments may contain up to 4,000 characters. The evidence items in `ReviewContext` are persisted JSON objects whose nested keys can vary. The `citations` array is empty when no citations were saved for the draft. Render nullable calibration metrics as unavailable when no value is returned. [Review routes](../app/routes/calibration.py) · [Evaluation schemas](../app/schema/evaluation.py)

### Automated evaluation fields

Live query responses and administrator review context share this schema. Scores range from 0 to 1 when present. Read each metric's status alongside its value.

```ts
type MetricStatus = "scored" | "not_applicable" | "partial" | "unavailable"

interface ClaimSupportJudgment {
  claim: string
  evidence_ids: string[]
  answer_citation_ids: string[]
  supported: boolean
  reason: string
}

interface ChunkRelevanceJudgment {
  evidence_id: string
  relevant: boolean
  reason: string
}

interface AnswerEvaluation {
  faithfulness: number | null
  faithfulness_status: MetricStatus
  faithfulness_rationale: string | null
  claim_judgments: ClaimSupportJudgment[]
  relevance: number | null
  relevance_status: MetricStatus
  relevance_rationale: string | null
  context_precision: number | null
  context_precision_status: MetricStatus
  context_precision_rationale: string | null
  chunk_judgments: ChunkRelevanceJudgment[]
  context_precision_passed: boolean | null
  confidence: number | null
  confidence_status: MetricStatus
  confidence_rationale: string | null
  confidence_calibration_status: "uncalibrated" | "calibrated"
  rationale: string | null
  evaluator_version: string
  handoff_triggered: boolean
  handoff_reason: string | null
  handoff_notification_status: "sent" | "failed" | null
  langfuse_trace_id: string | null
}
```

[Evaluation schemas](../app/schema/evaluation.py) · [LLM usage schema](../app/schema/llm_usage.py) · [API registration](../main.py)
