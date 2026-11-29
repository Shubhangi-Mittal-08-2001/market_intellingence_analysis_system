# MarketLens Architecture

MarketLens is a market and competitive intelligence workspace. Researchers upload source documents, ask questions in chat sessions, and receive answers with citations. Administrators can inspect answers escalated for human review and compare reviewer labels with automated evaluation scores.

The diagrams describe the application processes and dependency connections defined in this repository. PostgreSQL sections represent logical groups of data reached through the configured `DATABASE_URL`.

## System context and runtime boundaries

![MarketLens system architecture](presentation-diagrams/system-architecture.svg)

The diagram shows the browser workspace, the API, the database, and the services MarketLens connects to. The diagrams below show how uploads and research queries move through the system.

- **Sign-in and access.** Auth0 signs users in and issues access tokens. When authentication is enabled, FastAPI checks the tokens and controls access based on roles and data ownership.
- **Storage and search.** PostgreSQL stores uploaded files and application records. Its pgvector extension stores embeddings and helps find related passages in indexed documents.
- **AI models.** Azure OpenAI handles core query tasks and creates embeddings. Eligible specialist calls use Gemini. Selected text and image tasks use Azure OpenAI in `ENV=PROD` and Ollama otherwise. Gemini and Ollama calls fall back to Azure OpenAI.


```mermaid
flowchart LR
    Researcher["Researcher"] --> UI
    Reviewer["Administrator / reviewer"] --> UI

    subgraph MarketLens["MarketLens"]
        UI["React + TypeScript browser application"]
        API["FastAPI application on Uvicorn"]
        UI -->|"HTTP JSON, NDJSON query streams, multipart uploads and file responses"| API
        API -->|"Query milestones and terminal result or error"| UI
    end

    UI <-->|"Sign-in and API access tokens"| Auth["Auth0"]
    API -->|"JWKS and email lookup for session and query requests"| Auth
    API <-->|"SQL records, file bytes and vectors"| DB[("PostgreSQL + pgvector<br/>Includes user ID and email mapping")]
    API -->|"Document parsing"| Parse["LlamaParse"]
    API -->|"Core chat, PROD text/vision, embeddings, and fallback"| Azure["Azure OpenAI"]
    API -->|"Eligible specialist calls"| Gemini["Gemini"]
    API -->|"Selected text and vision outside PROD"| Ollama["Ollama endpoint"]
    API -->|"Public search and extraction via MCP"| Tavily["Tavily"]
    API <-->|"Managed prompts, traces and scores"| Observe["Langfuse"]
    API -->|"Handoff notification"| SMTP["Configured SMTP server"]
    SMTP -->|"Review email"| Reviewer
```

The browser uses the Auth0 React SDK and attaches a bearer token to workspace API calls. The FastAPI application owns authorization, persistence, orchestration, and provider calls. The API's development entry point binds to `127.0.0.1:8000`. The frontend defaults to `http://localhost:8000` through `VITE_API_URL`. The backend's `FRONTEND_ORIGINS` setting controls CORS and defaults to the local Vite origins on port 5173.

See [frontend entry point](../../frontend/src/main.tsx), [workspace client](../../frontend/src/App.tsx), and [API entry point](../main.py).

## Backend components and API surface

| Component | Responsibility | API surface |
| --- | --- | --- |
| Document management | Accept original files, persist ownership and ingestion status, return document metadata and original bytes. | `POST /upload`, `GET /documents`, `GET /documents/{document_id}/content` |
| Ingestion | Parse documents, build searchable text, table and image-caption nodes, embed them, and write them to pgvector. Runs within the upload request. | Invoked by `POST /upload` |
| Query orchestration | Validate and classify requests, run ReAct-selected tools, synthesize grounded answers, evaluate, and decide delivery or handoff. The chat client receives live progress. | `POST /query`, `POST /query/stream` |
| Sessions and history | Create and list sessions, load query summaries and details, and maintain bounded summaries of completed turns. | `POST /sessions`, `GET /sessions`, `GET /queries`, `GET /queries/{query_id}` |
| Evaluation and review | Evaluate answers during query execution. Give administrators access to pending reviews, drafts and evidence, human labels, and calibration reports. | `GET /evaluation/pending-reviews`, `GET /evaluation/calibration`, `GET` and `POST /queries/{query_id}/evaluation-review` |
| Health | Return a simple application response. | `GET /health` |

See [document routes](../app/routes/document.py), [query routes](../app/routes/query.py), [session routes](../app/routes/sessions.py), [evaluation routes](../app/routes/calibration.py), and [health route](../app/routes/health.py).

## Document ingestion and storage

```mermaid
flowchart TD
    Upload["Multipart upload"] --> Validate["Validate extension and size, read bytes and hash file"]
    Validate --> Reserve["Resolve existing upload or reserve document"]
    Reserve -->|Existing upload returned| Duplicate["Return existing document result"]
    Reserve -->|New upload or retry| Temp["Write temporary file for processing"]
    Reserve -->|"Original bytes and status"| Docs[("Document records")]
    Temp --> Parse["Parse document with LlamaParse"]
    Parse --> Text["Semantic text chunks"]
    Parse --> Table["Extract and process Markdown tables"]
    Temp --> Image["Extract and caption supported images"]
    Text --> Embed["Attach provenance and generate Azure embeddings"]
    Table --> Embed
    Image --> Embed
    Embed --> Vector[("pgvector nodes")]
    Vector --> Done["Persist processed status and return upload result"]
    Done --> Docs
    Temp -.-> Fail["On processing failure, attempt to mark failed and deactivate nodes"]
    Fail --> Docs
    Fail --> Vector
```

The document repository stores the uploaded bytes as PostgreSQL `BYTEA`. The temporary processing file is cleaned up by the upload route. Duplicate detection uses a content hash within the user's document records. A retry after a failed matching upload can replace the previous record and deactivate its vectors. The upload route waits for ingestion and status persistence before returning a newly processed result.

The configured default extensions are `.pdf`, `.docx`, `.txt`, and `.xlsx`, with a size limit of 204,800 KB. Ingestion persists node metadata that connects searchable content to its document and available source details. Vector and keyword retrieval use active document data and enforce the applicable user and document scope.

See [upload route](../app/routes/document.py), [document repository](../app/service/document_management/repository.py), [ingestion pipeline](../app/service/ingestion/document_processing.py), and [vector store setup](../app/config/vector_store.py).

## Query execution and human review

```mermaid
flowchart TD
    Request["Authenticated JSON or streaming query"] --> Gate["Input guardrails and scope classification"]
    Gate -->|"Blocked input"| Reject["HTTP 422 or terminal stream error"]
    Gate -->|"Out of scope or classifier unavailable"| Scope["Complete history and return scope response"]
    Gate -->|"In scope or mixed research excerpts"| Context["Validate document selection, start history and load session summary"]
    Context --> React["LlamaIndex ReAct supervisor"]
    React -.->|"Tool options and progress events"| Chat["Live chat progress"]
    React -->|"Internal search"| Internal["Semantic, BM25, hybrid, or structured SQL"]
    React -->|"Public research"| External["Tavily MCP"]
    React -->|"Delegated analysis"| Specialist["Specialist LangGraph"]
    Internal --> Shared["Shared evidence and findings"]
    External --> Shared
    Specialist --> Shared
    Shared -->|"Available for subsequent tool calls"| React
    React -->|"Tool selection complete"| Synthesis["Prepare evidence and synthesize cited draft"]
    Synthesis --> Evaluate["Final evaluator and handoff decision"]
    Evaluate -->|"Delivery gates pass"| Ready["Persist and deliver answer"]
    Ready --> Memory["Summarize ready turn in background"]
    Ready -.->|"Terminal result"| Chat
    Evaluate -->|"Handoff triggered"| Notify["Attempt reviewer email and persist draft for review"]
    Notify --> Status["Return handoff status to researcher"]
    Status -.->|"Terminal result"| Chat
    Notify --> Review["Administrator inspects draft and submits labels"]
    Review --> Calibration["Calibration report compares human and automated scores"]
```

Semantic search uses pgvector similarity, and BM25 ranks indexed document chunks by keywords. Hybrid search runs both and combines ranked results using reciprocal rank fusion. The SQL tool routes between user-scoped upload metadata and allowlisted shared market tables. ReAct can call Tavily independently or delegate competitor intelligence, market trends, or pricing analysis to a specialist. Each selected specialist runs a plan, execution, and check graph with a bounded refinement path.

Synthesis merges direct and specialist evidence, assigns citation IDs, and validates the draft. The final evaluator uses the retained evidence to measure faithfulness, answer relevance, judge confidence, and context precision. Empty retrieval, unavailable required metrics, or scores below the delivery thresholds trigger handoff. Context precision is reported for diagnostics. The JSON route returns HTTP 202 if notification succeeds or HTTP 503 if it fails. The streaming route delivers the outcome in its terminal result. The researcher-facing payload contains the handoff status and reason, with the draft retained in the review record. The review API stores human labels for calibration.

See [detailed query workflow](query-processing-workflow.md), [specialist workflow](../app/service/agents/specialist_workflow.py), [answer evaluator](../app/service/evaluation/answer_evaluation_service.py), and [calibration service](../app/service/evaluation/calibration_service.py).

## Data ownership and access

| Data | Storage and access |
| --- | --- |
| Originals and upload metadata | `document_uploads` by default. Includes original bytes, ownership, content hash, processing state, and ingestion statistics. Listing and content retrieval use the current user's identity. |
| Searchable nodes and embeddings | LlamaIndex PostgreSQL vector store. Nodes retain provenance and document linkage. Semantic and BM25 retrieval enforce user/document scope and active data filters. |
| Auth0 user email mapping | `market_user_identities`. Stores a single email per Auth0 subject, with `user_id` as the primary key. Email is backend metadata. |
| Sessions and summaries | `market_query_sessions` by default. Stores session ownership, activity, and a rolling window of completed-turn summaries. Administrators can list sessions across users. |
| Query history | `market_query_logs` by default. Stores the question, session and user linkage, processing outcome, and requester-facing result data. History reads use the current user's identity. |
| Execution and review details | `market_query_execution_details` by default. Stores evidence, specialist execution details, generation and evaluation data, handoff metadata, and reviewer labels as applicable. Review endpoints require the admin role. |
| Shared market data | Read-only query access to `competitors`, `competitor_products`, `pricing_intelligence`, and `product_feature_comparison`. User document selection applies to document retrieval. Shared market evidence remains eligible. |

To find the summaries for a user in the database, filter sessions by `user_id` and left join `market_user_identities` on `user_id`. Each session stores its own rolling summaries in `context_summary`. The left join preserves sessions whose owner has yet to supply an email.

```sql
SELECT s.user_id, u.email, s.session_id, s.context_summary
FROM market_query_sessions AS s
LEFT JOIN market_user_identities AS u ON u.user_id = s.user_id
WHERE s.user_id = :user_id
ORDER BY s.last_activity_at DESC;
```

The example uses the default session table name and a bound SQLAlchemy parameter. Match query history to sessions on `(session_id, user_id)` and execution records to query history on `(query_id, session_id, user_id)`.

See [storage settings](../app/config/settings.py), [identity repository](../app/service/query_management/user_identity_repository.py), [session repository](../app/service/query_management/session_repository.py), [query repository](../app/service/query_management/repository.py), and [market SQL retrieval](../app/service/retrieval/market_sql_retriever.py).

## Security and trust boundaries

- With `AUTH0_ENABLED`, the API validates JWTs using Auth0 keys and checks issuer and audience. The backend uses the authenticated subject for ownership checks and reads role claims for administrative access. When backend authentication is disabled, the dependency returns a shared anonymous identity.
- Query input guardrails run before scope classification and tool execution. Response guarding and explicit redaction are used on query-related outputs, trace payloads, and handoff data.
- Generated market SQL is validated against the supported schema and executed in read-only transactions with statement and row limits. User upload metadata uses its own scoped query path.
- Provider calls cross the API boundary with the inputs needed for their task. Document parsing sends the upload to LlamaParse. Embedding and chat calls receive stage-specific content. Tavily uses a focused research query, and the handoff email can contain the redacted query, draft, and excerpts. Langfuse traces capture redacted processing data when enabled.

See [authentication](../app/security/security.py), [query guardrails](../app/guardrails/query.py), [response guarding](../app/guardrails/responses.py), and [SMTP handoff](../app/human_handoff/handoff_service.py).

## Configuration and operations

| Area | Implemented behavior |
| --- | --- |
| Model routing | Azure OpenAI supplies embeddings and handles core query LLM stages. Eligible specialist stages use Gemini with Azure fallback. Selected operations, including retrieval intent, table summaries, image captions, session summaries, and standalone upload-count tool selection, use Azure OpenAI in `ENV=PROD` and Ollama with Azure fallback otherwise. |
| Request execution | The API runs synchronous query work in a thread pool and awaits completion. Upload processing also uses thread-pool calls and completes within the upload request. Ready-turn summarization is a FastAPI background task. |
| Startup and shutdown | Startup exports graph diagrams and attempts to initialize query-history storage and the market SQL engine. Failed warmup is logged and those components can initialize lazily. Shutdown flushes traces. |
| Observability | Request IDs correlate application logs and trace observations. Logs go to the console and `backend/app/logs/application.log`. Langfuse supports prompt retrieval, stage observations, and evaluation score publication. LLM attempt metadata is collected and persisted for query and ingestion operations. |
| Failure handling | Scope classifier errors produce a temporary-unavailability response. Tavily exposes unavailable or identity-verification status for synthesis. Later query processing failures attempt to mark started history failed. Failure to persist a completed result prevents delivery of that result. |
| Health signal | `GET /health` returns `{"status":"ok"}` when the API responds. The handler performs no database or provider checks. |

See [provider routing](../app/config/llm/provider_factory.py), [embeddings](../app/config/embeddings.py), [prompt reference](llm_prompt_reference.md), [tracing middleware](../app/observability/tracing.py), and [application lifecycle](../main.py).
