# MarketLens Backend

MarketLens is a market and competitive intelligence API for researching markets, competitors, products, and pricing. It indexes uploaded documents, retrieves evidence from documents and structured market data, and can use Tavily for public research. It returns cited answers in chat sessions and routes answers that fail delivery checks to an administrator for review.

- [Frontend API contract](project_documents/frontend-api-contract.md) contains endpoint parameters, response schemas, and status codes.
- [Architecture](project_documents/architectures%20diagram.md) shows the runtime, ingestion, query, and review flows.
- [Query processing workflow](project_documents/query-processing-workflow.md) describes scope checks, retrieval, answer evaluation, handoff, and the chat progress stream.
- [LLM prompt reference](project_documents/llm_prompt_reference.md) lists managed prompts, required variables, and provider routing.

## Technology stack

| Area | Implementation |
| --- | --- |
| Runtime and dependencies | Python 3.13+, uv, and a checked-in `uv.lock` |
| HTTP and validation | FastAPI, Uvicorn, Pydantic, and local query validation |
| Persistence | PostgreSQL, pgvector, SQLAlchemy, psycopg2, and asyncpg |
| Ingestion | LlamaParse, PyMuPDF, semantic text chunking, table summaries, and image captions |
| Retrieval and orchestration | LlamaIndex ReAct, semantic and BM25 search, reciprocal rank fusion, read-only market SQL, and conditional LangGraph specialist workflows |
| Models | Azure OpenAI for core query stages and embeddings, Gemini for eligible specialist stages, and environment-based routing for selected text and vision calls |
| External integrations | Auth0 for identity, Tavily MCP for public research, Langfuse for managed prompts and observability, and SMTP for reviewer notifications |
| Testing | Python `unittest`, FastAPI `TestClient`, and coverage.py |

The [project manifest](pyproject.toml) defines the runtime dependencies.

## Local setup

### 1. Install Python dependencies

Install [uv](https://docs.astral.sh/uv/) and make Python 3.13 available. Run these commands from the repository root.

```powershell
cd backend
uv sync --locked
```

Run the remaining commands from `backend`. The examples use PowerShell. The `uv` commands also work in other shells.

### 2. Prepare PostgreSQL

Create a development database with pgvector available and make the `vector` extension accessible to the application. Have a database administrator run the following if the extension has not been enabled and the application role lacks extension permissions.

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

The repositories initialize application tables during startup or on first use. The development database role needs permission to create or update the application schema and read and write its records. Vector-store setup runs through ingestion. Use the same configured database for uploaded originals, embeddings, the Auth0 user email mapping, sessions, query history, and evaluation records.

Structured market retrieval requires four existing tables with compatible columns and data. They are `competitors`, `competitor_products`, `pricing_intelligence`, and `product_feature_comparison`. Provision these separately from the application tables. The repository's [market dataset generator](../Project-4-Market%20%26%20Competitive%20Intelligence%20System/generate_capstone_sql_data.sql) contains Python generator code that emits inserts for those tables. It expects the target schema to exist.

### 3. Create the environment file

Create `backend/.env` and replace the placeholders with your own values. The file is ignored by Git.

```dotenv
ENV=DEV
DATABASE_URL=postgresql://marketlens:replace-me@localhost:5432/marketlens

AZURE_OPENAI_API_KEY=replace-me
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_LLM_DEPLOYMENT=your-chat-deployment
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=your-embedding-deployment
AZURE_OPENAI_API_VERSION=2024-02-15-preview
EMBEDDING_DIMENSION=1536

LANGFUSE_PUBLIC_KEY=replace-me
LANGFUSE_SECRET_KEY=replace-me
LANGFUSE_BASE_URL=https://cloud.langfuse.com
LANGFUSE_ENABLED=false

LLAMA_CLOUD_API_KEY=replace-me
AUTH_ENABLED=false
LANGGRAPH_RENDER_DIAGRAMS=false
```

For production, set `ENV=PROD` in the deployed backend environment or its `backend/.env` file. Configure `GEMINI_API_KEY` and `GEMINI_MODEL_NAME` to enable Gemini. Selected tasks use Gemini for retrieval intent, standalone upload counts, conversation summaries, table summaries, and image captions. Azure OpenAI handles fallback on API errors, empty responses, missing Gemini configuration, or during the Gemini HTTP 503 cooldown.

Azure generation and embedding configuration is validated at import. Set `EMBEDDING_DIMENSION` to the output size of your embedding deployment and keep it consistent with the pgvector table. Langfuse prompt lookup and trace emission are separate. Even with tracing disabled, live query scope classification and synthesis need managed prompts. Publish the chat prompts with the `production` label and the variable layouts in the [prompt reference](project_documents/llm_prompt_reference.md). Set the LlamaParse key before testing uploads.

### 4. Start the API

```powershell
uv run --locked python main.py
```

The development server binds to `127.0.0.1:8000` with auto-reload. Open `http://127.0.0.1:8000/docs` for interactive documentation. The OpenAPI schema is at `/openapi.json` and ReDoc is at `/redoc`.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

The health handler returns `{"status":"ok"}` and checks HTTP liveness only. Use the next section to exercise session persistence and query processing.

### 5. Try a session and query

The example uses the local anonymous API configuration above. If Auth0 is enabled, add the same bearer access token to both requests. Seed market data or upload a relevant document before expecting a grounded answer.

```powershell
$marketLensApi = 'http://127.0.0.1:8000'
$marketLensSession = Invoke-RestMethod -Method Post -Uri "$marketLensApi/sessions"
$marketLensBody = @{
    session_id = $marketLensSession.session_id
    query = 'Which competitor products are listed in the market database?'
    top_k = 5
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "$marketLensApi/query" `
    -ContentType 'application/json' -Body $marketLensBody
```

Use `POST /upload` with multipart field `file` to ingest a document. Use the returned document UUID in `document_ids` to scope a later query to that document. See the [frontend API contract](project_documents/frontend-api-contract.md) for upload limits, citation shapes, and handoff payloads.

## Configuration reference

### Integrations and access

| Settings | Purpose |
| --- | --- |
| `AUTH_ENABLED`, `AUTH0_DOMAIN`, `AUTH0_AUDIENCE`, `AUTH0_CLIENT_ID` | Enable Auth0 and identify the tenant, API audience, and client. `AUTH0_ENABLED` is the fallback switch when `AUTH_ENABLED` is unset. |
| `AUTH0_ALGORITHMS`, `AUTH0_CUSTOM_NAMESPACE` | JWT algorithm allowlist and custom role namespace. Defaults are `RS256` and `https://stateful-agent.com`. |
| `FRONTEND_ORIGINS` | Comma-separated CORS origins. Defaults to `http://localhost:5173,http://127.0.0.1:5173`. |
| `TAVILY_API_KEY`, `TAVILY_MCP_URL` | Enable public-source search and extraction when requested by the workflow. The MCP URL defaults to `https://mcp.tavily.com/mcp/`. |
| `ENV` | Defaults to `DEV`. `PROD` selects Gemini for eligible text and vision calls. All other values select Ollama for those calls. Azure OpenAI handles fallback. |
| `GEMINI_API_KEY`, `GEMINI_MODEL_NAME`, `GEMINI_BASE_URL` | Configure eligible specialist calls in every environment and selected text and vision calls in `PROD`. The base URL defaults to `https://generativelanguage.googleapis.com/v1beta/openai/`. |
| `OLLAMA_BASE_URL`, `OLLAMA_API_KEY`, `OLLAMA_MODEL_NAME`, `OLLAMA_VISION_MODEL_NAME` | Selected text and vision inference outside `PROD`. Defaults to `http://localhost:11434/v1`, `ollama`, `llama3.2`, and `llama3.2-vision`. Azure handles fallback for supported calls. |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `APPLICATION_EMAIL`, `SUPPORT_EMAIL` | Configure handoff delivery, sender, and reviewer address. The default port is 587. |
| `LANGFUSE_ENABLED`, `LANGGRAPH_RENDER_DIAGRAMS` | Enable tracing or startup diagram export. Tracing defaults to off and diagram export defaults to on. |

For frontend login and administrator review, enable Auth0 in the backend, configure the frontend Auth0 settings, and add the provided Post Login Action to the tenant's Login flow. Its role claim namespace must match the backend and frontend settings. The action adds the role claim to access and ID tokens. The API uses it to authorize requests. Keep anonymous mode for local API work. Anonymous callers can create sessions, but session listing and administrator review require authenticated roles. [Auth0 action](auth0/actions/add_marketlens_role_claim.js) · [Backend authentication](app/security/security.py) · [Frontend entry point](../frontend/src/main.tsx)

### Storage and processing

| Settings | Defaults and behavior |
| --- | --- |
| `DOCUMENT_TABLE_NAME`, `QUERY_TABLE_NAME`, `QUERY_SESSION_TABLE_NAME`, `QUERY_EXECUTION_TABLE_NAME` | Default to `document_uploads`, `market_query_logs`, `market_query_sessions`, and `market_query_execution_details`. |
| `DB_TABLE_NAME`, `DATABASE_TIMEZONE`, `EMBEDDING_BATCH_SIZE` | Vector-store base table name `market_documents_embeddings`, timezone `Asia/Kolkata`, and embedding batch size 16. |
| `MAX_UPLOAD_SIZE_KB`, `ALLOWED_FILE_TYPES` | 204800 KB and `.pdf,.docx,.txt,.xlsx`. |
| `DEFAULT_TOP_K`, `QUERY_SESSION_MEMORY_LIMIT` | Retrieval limit 5 and a rolling window of 5 completed-turn summaries. |
| `QUERY_DEADLINE_SECONDS` | Query budget 300 seconds. Participating stages use the remaining time to bound calls. |
| `AZURE_LLM_TIMEOUT_SECONDS`, `GEMINI_LLM_TIMEOUT_SECONDS`, `OLLAMA_LLM_TIMEOUT_SECONDS`, `EMBEDDING_TIMEOUT_SECONDS` | Default timeouts of 90, 60, 30, and 30 seconds, respectively. |
| `MAX_REACT_ITERATIONS`, `MAX_REFINEMENT_ATTEMPTS` | One ReAct tool action and one additional specialist refinement by default. Specialist refinement accepts 0 or 1. |
| `FAITHFULNESS_THRESHOLD`, `RELEVANCE_THRESHOLD`, `CONFIDENCE_THRESHOLD`, `EVALUATION_THRESHOLD_TOLERANCE` | Default delivery thresholds of 0.80, 0.75, and 0.80, with tolerance 0.01. |
| `CONTEXT_PRECISION_THRESHOLD`, `AGENT_REFINE_FAITHFULNESS_THRESHOLD`, `AGENT_REFINE_COMPLETENESS_THRESHOLD`, `AGENT_REFINE_RELEVANCE_THRESHOLD` | Diagnostic context precision threshold 0.70 and specialist thresholds 0.80, 0.75, and 0.75. |

The backend creates `market_user_identities` during query-history startup or when it first saves an email. The table uses the Auth0 subject as its `user_id` primary key and stores one email per subject. Authenticated requests to `/sessions`, `/query`, and `/query/stream` use the access token's email claim when available or retrieve it from Auth0's `/userinfo` endpoint. The upsert updates the existing row only when the email changes. Anonymous requests and requests without an available email skip the write. Existing users acquire a mapping on their next eligible request.

See [application settings](app/config/settings.py), [embeddings](app/config/embeddings.py), [vector-store setup](app/config/vector_store.py), and [user ownership and storage](project_documents/architectures%20diagram.md#data-ownership-and-access).

## Backend layout

| Path | Responsibility |
| --- | --- |
| `main.py` | Application creation, router registration, CORS, tracing, startup warmup, and shutdown |
| `app/routes/` and `app/schema/` | HTTP handlers and request and response models |
| `app/config/`, `app/security/`, and `app/guardrails/` | Settings, provider factories, Auth0 validation, and query and response guardrails |
| `app/service/ingestion/` and `app/service/document_management/` | File parsing, enrichment, indexing, and original document persistence |
| `app/service/retrieval/` and `app/service/agents/` | Query scope, retrieval, ReAct tool selection, specialist graphs, and grounded answer synthesis |
| `app/service/query_management/` | User email mappings, session and query history repositories, execution records, and review persistence |
| `app/service/evaluation/`, `app/human_handoff/`, and `app/dataset_evaluation/` | Automated evaluation, calibration, reviewer notification, and dataset tools |
| `app/observability/` | Request tracing, Langfuse callbacks, and LLM usage tracking |
| `tests/` and `project_documents/` | Unit and integration tests and detailed engineering references |

## Tests and evaluation

The unit and integration suites use `unittest` discovery. Some modules import the application settings, so supply the required Azure variables even when a test mocks provider calls. Run the suite with local or dedicated test configuration.

```powershell
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m unittest discover -s tests/unit -v
uv run --locked python -m unittest discover -s tests/integration -v
```

Coverage is an additional test dependency. The checked-in configuration measures `app` and `main` and sets the report threshold to 95%.

```powershell
uv run --locked --with-requirements tests/requirements.txt python -m coverage run --rcfile=tests/coverage.ini -m unittest discover -s tests
uv run --locked --with-requirements tests/requirements.txt python -m coverage report --rcfile=tests/coverage.ini -m
```

Run the deterministic dataset checks from `backend`.

```powershell
uv run --locked python -m app.dataset_evaluation.dataset --check
uv run --locked python -m app.dataset_evaluation.dataset_evaluation --check
```

For a live evaluation, run the dataset module without `--check` to publish the cases to the configured Langfuse project. Run the evaluator module without `--check` against a running API. It reads `MARKETLENS_EVAL_URL` (default `http://127.0.0.1:8000`), `MARKETLENS_EVAL_TOKEN` for bearer authentication, and `MARKETLENS_EVAL_TIMEOUT` (default 330 seconds). Use `--help` for case-selection options. ML-43 uses the real query route and session ownership check against a local fixture with two identities. It verifies application isolation in a controlled run. Deployment-level Auth0 verification is separate.

## Operations and troubleshooting

The backend logs to the console and `app/logs/application.log`. Use the request ID to correlate logs and Langfuse observations. Startup attempts to warm query history and the market SQL engine, which can initialize later if warmup fails. When graph export is enabled, startup writes the specialist Mermaid source and attempts a PNG preview in `graph_diagrams/`.

| Symptom | What to check |
| --- | --- |
| Application exits during import | Verify the Azure endpoint, key, and both deployment names. |
| Health responds but sessions or uploads fail | Check `DATABASE_URL`, database access, table setup permissions, and pgvector availability for ingestion. |
| Query returns 503 with `temporarily_unavailable` | Check Langfuse credentials and the production scope prompt, then inspect Azure connectivity and the scope trace. |
| Query returns 422 | Check the request shape, guarded input, session UUID format, and selected documents. |
| Query returns 404 | Verify the session exists and belongs to the current identity. |
| Query returns 202 or 503 with a handoff status | Inspect the handoff reason and notification status. Check SMTP configuration if delivery failed. Withheld drafts are available through administrator review. |
| Browser requests fail while API calls work | Check `VITE_API_URL`, allowed CORS origins, token audience, and role claim namespace. |
| Market SQL produces no usable evidence | Verify the expected market tables and data exist and can be read by the application role. |

When changing an endpoint or a response shape, update the relevant route tests and the [frontend API contract](project_documents/frontend-api-contract.md). Update the workflow or prompt reference when a change affects query execution or managed prompt requirements.
