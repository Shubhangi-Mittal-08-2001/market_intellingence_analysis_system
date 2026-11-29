# MarketLens Project Implementation

MarketLens is a market and competitive intelligence workspace. A researcher can upload reference material, ask a question about markets, competitors, products, or pricing, and inspect the sources behind the answer. An administrator can review drafts withheld by automated quality checks and compare human labels with evaluator scores.

This document describes the delivered application and its operating requirements. The frontend and backend READMEs contain the commands and configuration details for running each component.

## Live deployment

The MarketLens frontend is deployed on GitHub Pages, and the backend API is deployed on Vercel.

- [Open the MarketLens frontend](https://shubhangi-mittal-08-2001.github.io/market_intellingence_analysis_system/)
- [Open the MarketLens backend API](https://market-intellingence-analysis-syste.vercel.app)

## What users can expect

| User | Delivered workflow | What appears in the workspace |
| --- | --- | --- |
| Researcher | Sign in, upload documents, and open originals from the knowledge library. | Upload transfer and processing states, duplicate feedback, and document metadata. |
| Researcher | Start or reopen a conversation, submit a question, and optionally select uploaded documents for retrieval. | A plain-text answer with source references when available, scope guidance, or a status explaining why the answer is unavailable or under review. |
| Researcher | Ask follow-up questions in the same session. | Conversation history and a bounded set of recent turn summaries that can help resolve follow-up references. |
| Administrator | Browse user sessions and inspect pending handoffs. | The stored draft, supporting evidence, automated evaluation, and notification status. |
| Administrator | Submit a human review. | Saved reviewer labels and a calibration report comparing human and automated evaluation. |

The browser presents separate researcher and administrator workspaces. The backend checks permissions on API requests using the authenticated identity and role. [Frontend guide](frontend/README.md) · [API contract](backend/project_documents/frontend-api-contract.md)

## How the system fits together

| Layer | Implementation | Responsibility |
| --- | --- | --- |
| Browser | React, TypeScript, Vite, and the Auth0 React SDK | Sign-in, document library, chat, source display, and administrator review. |
| API | FastAPI, Uvicorn, Pydantic, and Guardrails AI | Validate requests, apply identity and ownership rules, run workflows, and return typed responses. |
| Evidence processing | LlamaParse, PyMuPDF, LlamaIndex, Azure OpenAI embeddings, and pgvector | Parse and index uploads, retrieve document chunks, and prepare evidence for answers. |
| Query orchestration | LlamaIndex ReAct and conditional LangGraph specialist workflows | Select retrieval tools, support focused analysis, and synthesize an answer from retained evidence. |
| Persistence | PostgreSQL and SQLAlchemy | Store original uploads, indexed evidence, structured market data, sessions, history, execution details, and reviewer labels. |
| External integrations | Azure OpenAI, Gemini, Ollama, Tavily MCP, Langfuse, Auth0, and SMTP | Supply model inference, public research, prompt management and tracing, identity, and reviewer notifications. |

The frontend talks to one FastAPI application. The backend owns storage and service credentials and calls integrations from the relevant workflow. The runtime diagram and data ownership map are in the [architecture document](backend/project_documents/architectures%20diagram.md).

## End-to-end workflows

### 1. Sign in and open the workspace

Auth0 provides the browser session and audience-scoped access token. The configured Post Login Action adds a namespaced role claim to the ID and access tokens. The frontend uses the ID token claim to choose the workspace. With authentication enabled, the API validates the bearer token and uses its subject to enforce ownership of user records. Administrator review endpoints require the admin role. [Auth0 action](backend/auth0/actions/add_marketlens_role_claim.js) · [Backend authentication](backend/app/security/security.py)

### 2. Upload and index source material

The browser sends a multipart file to the API. The backend checks the configured extension and size limits, hashes the file for duplicate detection, and stores the original bytes in PostgreSQL. Ingestion parses content through LlamaParse, produces semantic text chunks, processes detected tables, and captions supported images. Searchable nodes retain document and source metadata and are embedded through Azure OpenAI before being written to pgvector.

The upload request waits for ingestion and status persistence. Re-uploading a matching processed file can return the existing document. Failures attempt to update document status and deactivate associated vectors. The original-content endpoint applies ownership checks before returning file bytes. [Document routes](backend/app/routes/document.py) · [Ingestion pipeline](backend/app/service/ingestion/document_processing.py)

### 3. Ask a research question

1. The browser submits a question with a session ID and optional document IDs to `POST /query/stream`. The chat shows live progress as the workflow runs, then renders the terminal answer or handoff status.
2. The backend validates the input and classifies scope before using session memory. A blocked request returns a validation error. An out-of-scope request receives guidance. A mixed request proceeds using the identified research excerpts and discloses the skipped portion in the delivery text.
3. For research requests, the backend verifies selected document access, starts query history, and loads recent session summaries. The summaries help interpret the conversation. Retrieved sources support factual claims.
4. ReAct chooses tools from semantic search, BM25, hybrid document search, structured SQL, Tavily, and the specialist agents. Hybrid document search combines ranks using reciprocal rank fusion. SQL can retrieve user upload metadata or query the supported shared market tables. Tavily can supply public sources and reports source or identity limitations.
5. When chosen, a competitor intelligence, market trends, or pricing specialist runs its plan, execution, and quality-check graph. The graph can refine its work within the configured attempt limit and return findings, gaps, and evidence to the query pipeline.
6. Synthesis combines and limits evidence, assigns citation IDs such as `S1`, checks coverage and citation validity, and prepares the final draft. Ready answers include citation records and retrieval counts so the frontend can present sources.

Document selection restricts eligible user-document evidence. Shared market records and public sources can still contribute when selected by the workflow. [Detailed query workflow](backend/project_documents/query-processing-workflow.md) · [Prompt and model routing](backend/project_documents/llm_prompt_reference.md)

### 4. Evaluate answers and handle review

The final evaluator scores faithfulness, relevance, and judge confidence and reports context precision. Missing evidence, unavailable required metrics, and scores below delivery thresholds can trigger a handoff. The backend attempts an SMTP notification and persists the draft and evidence for review. The researcher receives the handoff status and reason. A ready answer is returned with its evidence details, and a background task can append a short summary to session memory.

| Query result | What the caller receives |
| --- | --- |
| Ready | HTTP 200 with the answer and available citation and evaluation details. |
| Out of scope | HTTP 200 with guidance and an empty retrieval summary. |
| Scope classifier unavailable | HTTP 503 with `temporarily_unavailable` and retry guidance. |
| Handoff email sent | HTTP 202 with `pending_human_review`; the draft is withheld. |
| Handoff email failed | HTTP 503 with `handoff_notification_failed`; the draft remains available for administrator review. |
| Invalid or blocked request | HTTP 422 with a public validation message. |

Administrators can submit relevance, faithfulness, and context precision labels as applicable, indicate whether the evaluator was correct, and add comments. The review endpoint saves labels for calibration. It does not publish the withheld draft into the researcher's conversation. [Query routes](backend/app/routes/query.py) · [Review routes](backend/app/routes/calibration.py) · [Calibration service](backend/app/service/evaluation/calibration_service.py)

## Data, access, and traceability

| Data | Where it lives | Access and use |
| --- | --- | --- |
| Uploaded originals and metadata | PostgreSQL document records | Owner-scoped file listing and access. Content hashes and statuses support duplicate handling and retries. |
| Searchable sources | PostgreSQL vector-store records | User and document filters apply to indexed evidence. Nodes retain source metadata, including page information where available. |
| Shared market records | `competitors`, `competitor_products`, `pricing_intelligence`, and `product_feature_comparison` | Market SQL uses schema validation and bounded read-only execution. These tables and compatible data must be provisioned separately. |
| User email mapping | PostgreSQL `market_user_identities` | Authenticated session and query requests save one email per Auth0 subject when Auth0 supplies it. The subject is the `user_id` used to link the owner to sessions, summaries, and query records. |
| Conversations and history | PostgreSQL session and query history records | Session and query ownership govern normal access. Administrators can list sessions across users for workspace oversight. |
| Execution and review details | PostgreSQL query execution records | Capture evidence, evaluation, model usage, handoff details, and reviewer labels as applicable. Administrator review can read withheld drafts. |
| Operational traces | Application logs and configured Langfuse tracing | Request IDs correlate processing stages. Query responses, trace payloads, and handoff data use the applicable response guards or redaction. |

Provider requests can include content needed for the task, such as uploaded files for parsing, retrieved excerpts for synthesis, and redacted query and draft information for reviewer email. [Architecture and trust boundaries](backend/project_documents/architectures%20diagram.md)

## Run and verify the project

### Setup order

1. Set up the backend with Python 3.13+, uv, PostgreSQL, pgvector, Azure OpenAI chat and embedding deployments, and Langfuse production prompts. Supply the LlamaParse key for uploads and load compatible market data for structured queries.
2. Configure the enabled integrations. Browser sign-in requires Auth0 configuration in both applications. Tavily supports public research and SMTP enables review notifications. Selected text and vision tasks use Azure OpenAI in `ENV=PROD` and Ollama with Azure OpenAI fallback otherwise. Specialist stages can use Gemini when configured.
3. Start the FastAPI application and check `GET /health`. Start the frontend with Node.js, npm, and the configured Vite environment. The health response confirms API responsiveness. A session or query request exercises additional dependencies.
4. Sign in as a researcher, upload a small supported file, ask a question against it, inspect the citations, and reopen the conversation. To exercise review, use an administrator account and an available handoff, open its stored draft and evidence, submit labels, and check calibration.

Follow the [backend setup guide](backend/README.md) and [frontend setup guide](frontend/README.md) for exact commands, environment variables, and troubleshooting.

### Development checks

| Check | Entry point |
| --- | --- |
| Backend unit and integration tests | Run `uv run --locked python -m unittest discover -s tests -v` from `backend`. |
| Backend coverage | Use the coverage commands in the backend README. `backend/tests/coverage.ini` sets a 95% reporting threshold. |
| Dataset evaluation | Run the deterministic `--check` modes or use the configured Langfuse dataset and running API for live evaluation. |
| Frontend build | Run `npm run build` from `frontend` to check TypeScript and produce `dist/`. |
| Frontend lint | Run `npm run lint` from `frontend`. The current workspace reports an ESLint `no-control-regex` error in `src/App.tsx`. |

[Backend testing and evaluation](backend/README.md#tests-and-evaluation) · [Frontend checks](frontend/README.md#development-checks-and-build)

## Repository and maintenance map

| Location | What to find there |
| --- | --- |
| [Frontend](frontend/README.md) | Browser workspace, Auth0 bootstrap, build and environment configuration. |
| [Backend](backend/README.md) | API routes, schemas, services, repositories, provider configuration, and tests. |
| [API contract](backend/project_documents/frontend-api-contract.md) | Implemented endpoint routes, request and response shapes, authorization, and status handling. |
| [Architecture](backend/project_documents/architectures%20diagram.md) | System context, ingestion and query diagrams, operational boundaries, and data ownership. |
| [Query workflow](backend/project_documents/query-processing-workflow.md) | Scope checks, retrieval strategies, specialist routing, final evaluation, and handoff. |
| [Prompt reference](backend/project_documents/llm_prompt_reference.md) | Managed prompts, required variables, and LLM routing by stage. |
| [Capstone project materials](Project-4-Market%20%26%20Competitive%20Intelligence%20System/README.md) | Project context, sample documents, and market dataset materials. |

Use the API contract when changing a request or response. Keep the architecture and workflow documents aligned with changes to service boundaries, persistence, and query execution.
