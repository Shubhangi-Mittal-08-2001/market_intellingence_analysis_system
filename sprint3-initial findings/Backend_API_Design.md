# Backend API Design

## Market & Competitive Intelligence System

## 1. Purpose

This document defines the proposed contract between the React frontend and FastAPI backend. It covers session memory, document upload and listing, report requests, and report downloads. The API supports the project workflow: retrieve evidence from uploaded market-intelligence documents and structured data, route work to relevant specialist agents, preserve source attribution, check configured thresholds, and send uncertain results for human evaluation before reporting.

These routes describe the intended interface; they do not imply that the API is implemented. Values and behaviors marked **To be decided** are not specified in the project references and must be agreed before implementation.

## 2. Contract conventions

| Item | Contract |
|---|---|
| Base path | `/api/v1` |
| Authentication | Auth0 bearer token: `Authorization: Bearer <access_token>` |
| JSON | `application/json` for JSON requests and responses |
| File upload | `multipart/form-data` |
| File download | Binary response with a format-appropriate `Content-Type` and `Content-Disposition` |
| Identifiers | Opaque strings; clients must treat IDs as values, not parse their contents |
| Timestamps | ISO 8601 UTC when included |
| In-memory session | One session groups the user's conversation, intermediate agent results, and generated reports until refreshed; no long-term conversation memory is intended |

All endpoints below are authenticated. The references specify Auth0 authentication but leave role permissions open. The backend must associate each session and its resources with the authenticated user; the exact authorization policy is **To be decided**.

### Error response

Errors use one JSON shape:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "The request is invalid.",
    "details": [
      {"field": "question", "issue": "This field is required."}
    ],
    "request_id": "req_example"
  }
}
```

`details` may be empty when there are no field-level details. Do not return internal prompts, generated SQL, credentials, or unfiltered model traces.

| Status | Meaning in this API |
|---|---|
| `400` | Malformed request |
| `401` | Missing or invalid authentication |
| `403` | Authenticated user is not allowed to access the resource |
| `404` | Session, document, query, or report was not found for this user |
| `409` | Resource state does not allow the requested operation |
| `413` | Upload exceeds the configured maximum size |
| `415` | File type is not supported |
| `422` | Request fields or file contents fail validation |
| `500` | Unexpected server error |

The numeric maximum upload size and per-format limits are **To be decided** and must be configured by the backend. No limit is implied by this document.

## 3. Request flow

1. Create a session. Reuse its `session_id` for requests in that in-memory context.
2. Upload reference documents to the RAG knowledge collection; check processing status and list uploaded documents as needed.
3. Submit the user's task/question in the session. The backend retrieves relevant documents and structured data, routes to relevant specialist agents, and returns evidence-backed findings or a pending review state.
4. Generate a PDF or Word report from the result and download it.
5. Optionally submit speech or an image as input to a query. These are additional capabilities whose formats and processing limits remain to be decided.
6. Delete the session to refresh its in-memory context. Create a new session to continue. Report retention after session deletion is **To be decided**.

## 4. Session endpoints

### `POST /sessions` — create a session

Creates the in-memory context used until the user refreshes it. The client should retain the returned ID and send it on subsequent session requests.

**Request:** no body.

**Response — `201 Created`:**

```json
{
  "session_id": "ses_example",
  "status": "active",
  "created_at": "2026-11-02T10:00:00Z"
}
```

### `GET /sessions/{session_id}` — get session

Returns whether the current user's session is active. It does not return conversation contents.

**Response — `200 OK`:**

```json
{
  "session_id": "ses_example",
  "status": "active",
  "created_at": "2026-11-02T10:00:00Z"
}
```

**Other responses:** `401`, `404`.

### `DELETE /sessions/{session_id}` — refresh/end session

Ends the session and clears its in-memory conversation context, intermediate agent results, and session-held reports. The frontend starts a new context by calling `POST /sessions` again. Whether a downloaded or otherwise stored report survives session deletion is **To be decided**; the API must not imply durable report storage.

**Response:** `204 No Content`.

**Other responses:** `401`, `404`.

## 5. RAG document endpoints

Supported requested file categories: Excel, PDF, Word, and plain text. The accepted filename extensions and corresponding MIME types must be explicitly allowlisted. The backend validates the declared type, extension, and file contents, and checks the configured size limit **before accepting the upload for processing**. A client-supplied MIME type alone is not sufficient validation. The exact parser support and size limit are **To be decided**.

### `POST /documents` — upload a document

Uploads one document for extraction, chunking, embedding, and search. Uploading a document does not mean it is searchable immediately; the frontend must use the returned status and wait for `indexed` before treating it as available to queries.

**Request:** `multipart/form-data`

| Field | Required | Description |
|---|---|---|
| `file` | Yes | One Excel, PDF, Word, or plain-text file |
| `title` | No | Display title; if omitted, the backend may use the filename |

**Response — `202 Accepted`:**

```json
{
  "document_id": "doc_example",
  "filename": "market_report.pdf",
  "status": "queued",
  "created_at": "2026-11-02T10:01:00Z"
}
```

Document processing status values: `queued`, `processing`, `indexed`, `failed`. The backend should provide an actionable validation or processing error without returning internal details.

**Other responses:** `401`, `413`, `415`, `422`.

### `GET /documents` — list uploaded documents

Returns document metadata for the current user, including documents still processing or that failed. Listing is useful for showing the user which material they supplied; it does not expose document contents.

**Response — `200 OK`:**

```json
{
  "documents": [
    {
      "document_id": "doc_example",
      "filename": "market_report.pdf",
      "title": "Market report",
      "status": "indexed",
      "created_at": "2026-11-02T10:01:00Z"
    }
  ]
}
```

Pagination is unnecessary to define until expected document volume is known; add it if the implementation requires it.

### `GET /documents/{document_id}` — get document status

**Response — `200 OK`:** same document fields as a list item, optionally with a safe error summary for `failed` status.

**Other responses:** `401`, `404`.

### `DELETE /documents/{document_id}` — optional development operation

Optional during development. Removes the uploaded document and its derived searchable chunks/embeddings from the user's collection.

**Response:** `204 No Content`.

**Other responses:** `401`, `404`. Whether deletion is available to ordinary users and its exact cleanup behavior are **To be decided**.

## 6. Query and report endpoints

The query request is the user's task description plus any supported constraints. Suggested optional attributes below are grounded in the project needs: a bounded time period is used in the prompt design; competitors/products, market segment, region, source dates, and evidence are project data concepts. The frontend should omit a filter it does not need. The API must reject unsupported fields rather than silently ignore them.

### `POST /sessions/{session_id}/queries` — submit a report-oriented query

Submits a natural-language task to retrieve evidence from RAG documents and structured market-intelligence data. The backend interprets intent, routes to relevant agents, consolidates findings, checks configured thresholds, and requests human evaluation when required. The client does not choose agents or send SQL.

**Request:**

```json
{
  "question": "Compare recent enterprise pricing changes and explain the evidence.",
  "time_range": {
    "from": "2025-01-01",
    "to": "2026-11-02"
  },
  "competitor_ids": ["cmp_example"],
  "market_segment": "Enterprise Analytics",
  "region": "US",
  "output": "report"
}
```

| Field | Required | Description |
|---|---|---|
| `question` | Yes | Natural-language task or question. Length bounds are implementation configuration and remain to be decided. |
| `time_range` | No | Optional date range for time-bounded analysis; both dates use `YYYY-MM-DD`. |
| `competitor_ids` | No | Optional competitor identifiers to scope the analysis; identifier source and validation follow the implemented data schema. |
| `market_segment` | No | Optional market segment scope, if supported by available data. |
| `region` | No | Optional geographic scope, if supported by available data. |
| `output` | No | `report` by default; `answer` may be used when a report artifact is not requested. |

`time_range`, `competitor_ids`, `market_segment`, and `region` are suggested request attributes, not confirmed frontend requirements. Final field names and supported filters must match the implemented dataset schema. Do not add a user-set confidence threshold; thresholds are configured server-side.

**Completed response — `200 OK`:**

```json
{
  "query_id": "qry_example",
  "session_id": "ses_example",
  "status": "completed",
  "answer": "The available evidence indicates ...",
  "findings": [
    {
      "claim": "A dated source lists the Enterprise tier at the stated price.",
      "claim_type": "source_fact",
      "sources": [
        {
          "source_id": "src_example",
          "title": "Market Pricing & Packaging Guide",
          "date": "2026-02-10",
          "locator": "page 8"
        }
      ],
      "limitations": ["The source may not reflect current pricing."]
    }
  ],
  "limitations": [],
  "review": {
    "status": "not_required",
    "reason": null
  },
  "created_at": "2026-11-02T10:03:00Z"
}
```

Each material finding must carry source references. Include source dates where available, disclose data limitations, and preserve disagreements or insufficient evidence. `claim_type` values follow the prompt design: `source_fact`, `inference`, or `recommendation`. No confidence score is included because the references do not define an evaluated confidence scale.

Review status values: `not_required`, `required`, `pending`, `validated`, `needs_correction`, `unable_to_validate`. The configured threshold outcome and human review state must be explicit. A below-threshold result must not be presented as human-validated. Review assignment and decision recording workflow remain **To be decided**.

If work is asynchronous, return `202 Accepted` with `query_id`, `status: "queued"`, and a status URL. The final query result can be retrieved with `GET /queries/{query_id}`. Whether processing is synchronous or asynchronous depends on implementation; do not mix both response shapes for the same completed state.

**Other responses:** `401`, `404` for unknown session, `422` for invalid fields.

### `GET /queries/{query_id}` — retrieve query status/result

Returns the same query representation as above with the current status. Status values: `queued`, `processing`, `completed`, `insufficient_evidence`, `review_required`, `failed`.

**Response:** `200 OK`.

**Other responses:** `401`, `404`.

## 7. Report endpoints

The documented download formats are PDF and Word. Use `docx` as the Word format identifier. The report content should cover competitor analysis, trend analysis, pricing strategy, a strategic summary, sources, dates where available, limitations, and review flags. Exact section rendering remains configurable because the reference template is illustrative.

### `POST /queries/{query_id}/reports` — create report

Creates a downloadable report from a completed query result. The report carries findings and citations forward; report formatting must not introduce new factual claims. If human review is required by the configured threshold, the result must be reviewed before it is made available as validated.

**Request:**

```json
{
  "format": "pdf"
}
```

`format` is required and must be `pdf` or `docx`.

**Response — `201 Created` when ready:**

```json
{
  "report_id": "rpt_example",
  "query_id": "qry_example",
  "status": "ready",
  "format": "pdf",
  "review_status": "validated",
  "download_url": "/api/v1/reports/rpt_example/download",
  "created_at": "2026-11-02T10:04:00Z"
}
```

For async generation, return `202 Accepted` with `report_id` and `status: "processing"`; `GET /reports/{report_id}` provides status. Do not return a `validated` review status until a human review record says it is validated.

**Other responses:** `401`, `404`, `409` if the query is not ready or required review is incomplete, `422` for unsupported format.

### `GET /reports/{report_id}` — get report metadata/status

Returns `report_id`, `query_id`, `status`, `format`, `review_status`, and `download_url` when ready.

**Response:** `200 OK`.

**Other responses:** `401`, `404`.

### `GET /reports/{report_id}/download` — download report

Returns the report as a binary file, with a filename and content type matching the selected format.

| Format | Content type |
|---|---|
| PDF | `application/pdf` |
| Word (`docx`) | `application/vnd.openxmlformats-officedocument.wordprocessingml.document` |

**Response:** `200 OK` with `Content-Disposition: attachment; filename="..."`.

**Other responses:** `401`, `404`, `409` if report generation is not complete.

## 8. Optional speech and image query input

Speech and image requests are optional extensions. The references describe them as research candidates and do not settle extraction technology, supported formats, limits, privacy/retention behavior, or language coverage. Keep them out of the initial contract implementation until those decisions are made. When supported, extracted content should enter the same query flow and preserve its provenance; it must not silently become a durable RAG document.

### Proposed routes

| Method and path | Purpose |
|---|---|
| `POST /sessions/{session_id}/queries/image` | Submit an image plus an optional question/context for extraction and normal query analysis. |
| `POST /sessions/{session_id}/queries/speech` | Submit speech audio for transcription and normal query analysis. |

### Proposed multipart fields

| Field | Image | Speech |
|---|---:|---:|
| `file` | Required image | Required audio |
| `question` | Optional accompanying question | Optional task/context |

If implemented, responses should use the standard query result shape and include extracted text or transcript, warnings, and resulting query/report identifiers. Image region/page provenance and speech timestamps/language should be returned where supported. Accepted types, size/dimension or duration limits, language support, consent, and retention are **To be decided**; do not imply a particular OCR or transcription capability before evaluation.

## 9. Frontend and backend responsibilities

| Frontend sends/displays | Backend validates/returns |
|---|---|
| Auth0 access token | Authenticates the request and associates resources with the user |
| Session ID | Checks session ownership and active state |
| Document bytes and file metadata | Validates allowlisted type, file content, and configured size before processing; returns processing/indexing status |
| Natural-language task and optional supported filters | Retrieves RAG/structured evidence, routes relevant agents, checks results against configured thresholds, and returns citations, limitations, and review status |
| Desired report format (`pdf`/`docx`) | Generates the report from query results and returns report status/download route |
| Optional image/speech input, if enabled | Extracts input and hands it into the same query flow with provenance and limitations |

The backend owns routing, agent selection, SQL generation/execution, threshold settings, and source validation. These are internal processing details and are not client-controlled request fields.

## 10. Open decisions before implementation

1. Maximum upload size, exact extensions/MIME types, parser support for Excel/Word, and content validation behavior.
2. Whether documents belong to a session or a longer-lived user knowledge collection; the project describes on-request ingestion but does not define this ownership boundary.
3. Final structured data field names and which query filters the frontend needs.
4. Synchronous versus asynchronous query/report processing and polling behavior.
5. Report survival and storage behavior after session refresh/deletion.
6. Human evaluator handoff, decision recording, and access permissions.
7. Whether image and speech input are included after feasibility and privacy decisions.
8. Authentication claims, user roles, and authorization policy.

## 11. Project requirements represented by this contract

- Natural-language strategic questions, intent understanding, and routing to competitor, trend, pricing, and strategy-summary analysis.
- Semantic retrieval over documents and structured lookup over competitor data.
- Source attribution for insights, source dates where available, and disclosure of data limitations.
- Threshold-based human escalation for uncertain or otherwise below-threshold findings.
- Downloadable strategic reports as PDF or Word.
- Short-term in-session memory only, with a session ID grouping the context until refreshed.
- On-request ingestion, without assuming a scheduled refresh.
- Optional multimodal input explicitly marked as pending research/decision.

