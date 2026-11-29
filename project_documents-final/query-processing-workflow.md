# Query Processing Workflow

The backend handles market-entry and product-launch research through `POST /query` and the chat client's `POST /query/stream`. Both routes share request validation, scope classification, LlamaIndex ReAct tool selection, grounded synthesis, and draft evaluation. LangGraph runs inside a specialist tool when ReAct delegates an analysis task.

The streaming route sends request-body validation and authentication errors before the stream opens. Once open, it sends public milestones and available tool labels, followed by the result or a public error. A ready answer schedules the same turn summary on both routes. For streaming requests, the query task owns the summary so it can run after a client disconnect.

When Auth0 is enabled, authentication resolves the caller's email from the validated access token or the matching Auth0 user profile. If an email is available, the backend attempts to save it in `market_user_identities` under the token's subject. A mapping write failure is logged and query processing can continue. Session ownership, history, and summary access all use the Auth0 subject as `user_id`.

```mermaid
flowchart TD
    A["POST /query or POST /query/stream"] --> B["Authenticate and validate request body"]
    B --> C["Validate query input and classify scope"]
    B -.->|Streaming route| Stream["Open HTTP 200 NDJSON stream"]
    C -.->|Scope milestones| Stream
    K -.->|Tool options and progress| Stream
    P -.->|Evaluation milestones| Stream
    Stream --> Chat["Chat displays progress, then a terminal result or error"]
    C --> D{"Scope disposition"}
    D -->|Blocked| E["Return HTTP 422 or a terminal stream error"]
    E -.->|Streaming route| Stream
    D -->|Out of scope or unavailable| F["Start and complete history without retrieval"]
    F --> G["Return scope response as JSON or a terminal stream result"]
    G -.->|Streaming route| Stream
    D -->|Mixed| H["Extract and validate research excerpts"]
    D -->|In scope| I["Validate selected document access"]
    H --> I
    I --> J["Start history and load session summary"]
    J --> K{"ReAct tool selection"}
    K -->|Internal search or Tavily| L["Run selected tool and merge evidence"]
    L --> K
    K -->|Specialist| M["Run specialist Plan-Act-Check graph"]
    M --> N["Merge specialist evidence and findings"]
    N --> K
    K -->|Finished| O["Limit evidence, bind citations and synthesize draft"]
    O --> P["Run final evaluator"]
    P --> Q{"Handoff triggered?"}
    Q -->|No| R["Commit ready answer and execution record"]
    R --> S["Deliver result and run the turn summary"]
    S -.->|Streaming route| Stream
    Q -->|Yes| T["Attempt reviewer email and commit handoff record"]
    T --> U["Deliver handoff status as JSON or a terminal stream result"]
    U -.->|Streaming route| Stream
    J -.-> V["On processing failure, attempt to mark started history failed"]
    K -.-> V
    O -.-> V
    R -.-> V
    T -.-> V
```

## 1. Request validation, scope, and session context

1. The route resolves the current user and parses the request. Supply a question of up to 4,000 characters and an existing chat session UUID. Optional `top_k` accepts 1–20 and defaults to 5 through `DEFAULT_TOP_K`. Optional `document_ids` narrows user-document retrieval. Without a selection, document search can use all eligible documents belonging to the user.
2. The input guardrail validates the question before LLM calls or history creation. Validation errors use public messages that avoid echoing rejected values. The service establishes a per-request time budget, which defaults to 300 seconds through `QUERY_DEADLINE_SECONDS`, and starts collecting LLM provider and model usage. Operations that participate in the budget cap their timeouts using the remaining time.
3. The first LLM step loads the production Langfuse prompt `QUERY_CLASSIFY_SCOPE` and asks Azure for a structured decision using the current question. The classifier validates the compiled prompt and result. Session memory enters the pipeline after this decision.

| Scope disposition | Backend behavior |
| --- | --- |
| `in_scope` | Process the validated question as submitted. |
| `mixed` | Verify exact, ordered research excerpts against the original question, join and revalidate them, and use them for research and evaluation. The delivery text adds **Research addressed** and **Outside scope and skipped** sections. History retains the submitted question. |
| `blocked` | Return HTTP 422 before starting query history. |
| `out_of_scope` | Start and complete history with a scope guidance reply, insufficient evidence, and empty citations. Return HTTP 200. |
| `unavailable` | Prompt, provider, or result validation failures produce a temporary-unavailability reply. Start and complete history with insufficient evidence and empty citations. Return HTTP 503. |

For in-scope and mixed requests, the service verifies that every selected document is selectable by the current user. An invalid selection returns HTTP 422 before history creation. Starting history verifies the session for the current user. An absent or inaccessible session returns HTTP 404. The research path then loads recent completed-turn summaries for the session. ReAct can use those summaries to resolve a follow-up reference in a search or specialist objective. Synthesis and evaluation can use them to interpret the question. Factual claims still require retrieved evidence.

See [query route](../app/routes/query.py), [input guardrails](../app/guardrails/query.py), [scope classifier](../app/service/retrieval/query_scope.py), and [query service](../app/service/retrieval/query_service.py).

## 2. ReAct tool selection and retrieval

The initial retrieval plan normalizes the question and makes semantic, BM25, and SQL retrieval available. ReAct chooses the tools and their order. Tool observations update shared evidence and findings for subsequent calls. Each tool call records its arguments and a concise reason. `MAX_REACT_ITERATIONS` caps allowed tool actions and defaults to one. The supervisor's final text is recorded in tracing. User-facing synthesis uses the resulting evidence and findings.

| Tool | What it does |
| --- | --- |
| `vector_semantic_search` | Uses embeddings and the vector index to find similar chunks from eligible user documents. |
| `bm25_search` | Runs BM25 over eligible document chunks and supports quoted phrase handling. |
| `hybrid_search_tool` | Runs semantic and BM25 search together and combines ranked results using reciprocal rank fusion (RRF). |
| `sql_search` | Routes structured requests to user-scoped upload metadata or the shared market database. Standalone upload-count requests expose only this tool and use Azure OpenAI in `ENV=PROD` and Ollama with Azure fallback otherwise for the ReAct call. |
| `tavily_search` | Uses Tavily MCP for public research and source extraction. It can run independently and uses available internal context and entity hints to guide the search. |
| `competitor_intelligence_agent` | Analyzes competitors, products, positioning, and related strategy evidence. |
| `market_trends_agent` | Analyzes market size, growth, adoption, regulation, and supported growth drivers. |
| `pricing_analysis_agent` | Analyzes observed prices, models, tiers, and pricing strategy evidence. |

Semantic and BM25 retrieval skip their searches when the applicable scope has no active, processed documents with embedded chunks. Retrieval applies user ownership and selected-document constraints to document evidence. Shared market records remain eligible with a document selection. Upload metadata has its own user-scoped structured retrieval path. Market NL-to-SQL validates generated queries against the market schema, runs in a read-only transaction, bounds results, and attaches source references where available. Its market tables are `competitors`, `competitor_products`, `pricing_intelligence`, and `product_feature_comparison`.

Tavily results retain source metadata such as URL, publisher, publication date, and entity match status when available. The client can use search-result content when page extraction supplies no usable content. It reports an explicit research status. Synthesis can disclose unavailable research, unverified entity identity with industry-level context, or a completed search that supplied no evidence.

See [ReAct supervisor](../app/service/agents/react_supervisor.py), [retrieval service](../app/service/retrieval/retrieval_service.py), [upload metadata SQL](../app/service/retrieval/sql_retriever.py), [market SQL](../app/service/retrieval/market_sql_retriever.py), and [Tavily client](../app/service/mcp/tavily_client.py).

## 3. Conditional specialist workflow

1. **Planner.** The selected specialist receives a task objective, the evidence already collected, the user and document scope, and any gaps carried forward from a previous check. The planner identifies missing evidence and decides whether additional retrieval is useful.
2. **Execution.** The specialist runs the planned searches as needed, merges new results into its working evidence, and drafts a finding with source references. Specialist planning, drafting, and checking use the Gemini route when eligible, with Azure fallback.
3. **Check and refine.** The check records faithfulness, completeness, relevance, citation integrity, and evidence gaps. A scored metric below its threshold can send the recorded gaps back through `refine` to the planner while an attempt remains. `MAX_REFINEMENT_ATTEMPTS` permits zero or one refinement and defaults to one. The workflow finalizes when the attempt limit is reached or no scored metric falls below its threshold, including when scores are unavailable.
4. **Finalize.** The graph returns the best checked draft, quality status, gaps, references, and newly retrieved evidence. A completed finding requires a passing check and completeness. Synthesis receives available finding text, quality status, and gaps as analysis notes and is instructed to verify their claims against the retained source evidence. Trace and history summaries retain quality information and gaps for nonpassing findings while omitting their finding text.

See [specialist graph](../app/service/agents/specialist_workflow.py), [provider routing](../app/config/llm/provider_factory.py), and [answer synthesis](../app/service/retrieval/answer_service.py).

## 4. Evidence preparation and answer synthesis

1. The pipeline merges and deduplicates direct and specialist evidence. It retains all accepted Tavily evidence and fills available slots with other items up to `top_k`. When Tavily alone returns more items than `top_k`, the final context grows to keep them. If lower-ranked evidence is omitted, the synthesis prompt receives an explicit coverage limitation.
2. The pipeline assigns `S1`, `S2`, and subsequent source IDs in final evidence order. It maps specialist evidence keys to those IDs. The answer service formats document chunks, table summaries, image captions, SQL rows, and public sources with their provenance.
3. Synthesis uses the production Langfuse `ANSWER_GENERATION_PROMPT` or `DOCUMENT_SUMMARY_PROMPT`. The prompt can include a checklist of requested dimensions and an evidence-backed coverage plan for market-entry segments or competitors. Coverage checks look for required entities and attributes such as competitor profiles, pricing, and market shares when the question and evidence call for them.
4. The service normalizes citations, removes IDs outside the supplied evidence registry, checks for missing coverage and unfinished output, and can attempt repair within the remaining budget. It preserves relevant source disclaimers and returns a plain-text answer. If synthesis fails with evidence available, the service can return a cited source-excerpt draft for evaluation. Empty evidence produces an insufficient-evidence draft and continues to the final evaluator and handoff decision.

Public citation records include the evidence ID, source name, source references, origin and type, and a redacted excerpt capped at 1,200 characters. Page, URL, publisher, publication date, and external identity status are included when applicable. The retrieval summary describes the plan and the retained evidence and citation counts.

See [query pipeline](../app/service/retrieval/query_pipeline.py), [answer service](../app/service/retrieval/answer_service.py), and [retrieval schemas](../app/schema/retrieval.py).

## 5. Final evaluation and human handoff

The evaluator receives the effective research question, the validation draft when present, the final evidence, and session context. The mixed-request disclosure is added to delivery and excluded from claim scoring. The judge validates structured claim and chunk judgments over evidence batches. It keeps a fixed claim inventory across batches, merges valid evidence support, and uses the lowest judge confidence across batches.

| Metric | How it is obtained | Role in delivery |
| --- | --- | --- |
| Faithfulness | Supported factual claims divided by all factual claims. A draft with no factual claims has `not_applicable` status for this metric. | Handoff gate. Default threshold 0.80. |
| Answer relevance | Judge score for how well the answer responds to the request. | Handoff gate. Default threshold 0.75. |
| Judge confidence | Judge-reported confidence. The live evaluator labels it `uncalibrated`. | Handoff gate. Default threshold 0.80. |
| Context precision | Relevant evidence items divided by all final evidence items when every item received a judgment. | Diagnostic metric. Default pass threshold 0.70. |

Handoff triggers first when retrieval returns no context, then when a required score is unavailable or partial, then when faithfulness, relevance, or confidence falls below its effective threshold. Each delivery threshold applies `EVALUATION_THRESHOLD_TOLERANCE` (default 0.01), subtracts it from the configured threshold, rounds to two decimals, and floors the result at zero. An evaluation exception leaves the draft available for review and produces unavailable scores.

When handoff triggers, the service attempts the reviewer email before completing history. The email includes a reference ID, the redacted research question and draft, evaluation scores and rationales, execution identifiers, and excerpts from up to ten retrieved items. Empty context and low faithfulness receive high priority. The route returns a handoff response with the reason and notification status. The draft and its citations are withheld from the requester.

See [final evaluator](../app/service/evaluation/answer_evaluation_service.py), [handoff service](../app/human_handoff/handoff_service.py), and [settings](../app/config/settings.py).

## 6. Persistence, HTTP response, and session memory

| HTTP | Outcome | What the caller receives |
| --- | --- | --- |
| 200 | `ready` | Answer, evidence status, citations, retrieval summary, evaluation, and model usage. |
| 200 | `out_of_scope` | Scope guidance and an empty retrieval summary. |
| 202 | `pending_human_review` | Handoff metadata after the reviewer email was sent. |
| 503 | `handoff_notification_failed` | Handoff metadata after the email attempt failed. |
| 503 | `temporarily_unavailable` | Scope retry message and an empty retrieval summary. |
| 422 / 404 | Rejected input or selection / missing session | A public validation or session error. |
| 502 / 503 | Processing or persistence error | A public stage-specific error for mapped retrieval or persistence failures, or a generic message for unexpected failures. |

The service commits query history and the execution record before returning a ready or handoff outcome. The execution record stores evidence, the evaluation, specialist execution results, and handoff metadata as applicable. A withheld draft is kept in the review record. A failure after history starts triggers a best-effort update to mark the query failed with its error stage. A failure to commit history prevents delivery of a completed result, including when the handoff email was already attempted.

For a ready answer, the route schedules a background task that loads the production `SESSION_SUMMARY` prompt, summarizes the question and answer, and appends a redacted summary of up to 500 characters. The summary uses Azure OpenAI in `ENV=PROD` and Ollama with Azure OpenAI fallback otherwise. The session retains the latest turns up to `QUERY_SESSION_MEMORY_LIMIT` (default 5). A summary failure is logged after the user response. Langfuse observations connect the request, scope, tool actions, evidence, synthesis, evaluation, and handoff. Provider and model attempts are included in query responses and persisted with history.

See [query history repository](../app/service/query_management/repository.py), [summary task](../app/service/retrieval/session_summary.py), [session repository](../app/service/query_management/session_repository.py), and [review routes](../app/routes/calibration.py).
