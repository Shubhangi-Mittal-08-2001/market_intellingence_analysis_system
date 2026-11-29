# Initial System Blue print.md

## Business Goal and Use Cases

The project is a learning-focused capstone to build a multi-agent AI system for gathering, analysing and synthesising market and competitive intelligence. It is intended to reduce the manual effort spent collecting and comparing scattered information, help identify threats and opportunities sooner, and produce source-backed reports leaders can use for product and strategy decisions. The project is a working prototype; the source material does not define a production-scale service.

Primary users are product managers and market research analysts. Secondary users are business strategists, founders and leadership teams. A human evaluator reviews answers that do not meet configured thresholds.

| Use case | Example question or trigger | Expected outcome |
|---|---|---|
| Competitor product and positioning comparison | What new products have competitors launched recently, and how are they positioning them? | Feature and positioning comparison |
| Pricing trend analysis | Which competitors have changed their pricing, and how? | Pricing change findings |
| Emerging trend identification | What are the emerging market trends this quarter? | Trends identified across multiple reports |
| Competitor traction | Which competitors are gaining the most traction? | Ranked view with evidence |
| Market opportunity identification | Where are the opportunities in the market? | Opportunities and threats |
| Consolidated strategic summary | What should leadership know to plan product decisions? | Downloadable strategic report |
| Uncertain insight review | Triggered when an answer does not meet configured thresholds | Human-validated insight |

The four mandatory multi-agent scenarios are trend identification across research reports, competitor feature and positioning comparison, pricing change detection, and consolidated leadership summaries.

## System Scope and Boundaries

The documented scope includes an interface for strategic queries; intent understanding and routing; semantic retrieval from market intelligence documents; structured queries for competitor metrics; specialised agent analysis and consolidation; source attribution; threshold-based human escalation; structured report generation and download as PDF or Word; and cloud deployment of the working application.

The supplied data is described as simulated business information for an educational workflow. Unstructured examples include competitor product documentation, market research reports, pricing strategy documents, industry trend analysis, and internal intelligence summaries. Structured examples include competitor profiles, product comparisons, pricing history, and market segments. The dataset document also specifies a standardized starter package with competitor, product, feature comparison, and pricing intelligence data.

In addition to ingested RAG documents, Hugging Face MCP servers are included as external sources. The selected servers and tools, the agents that may use them, when they are called, and how access is secured remain open. No scheduler is currently specified; ingestion or refresh is on request. The working application is to be deployed on the cloud. User permissions by role, data protection requirements, cloud provider and environment remain open.

## Logical Architecture and Data Flow

```mermaid
flowchart TB
    U[User] --> APP[Application layer\nQuery interface and report]
    APP --> ORCH[Orchestration layer\nIntent, routing and coordination]
    ORCH --> AG[Agent layer\nCompetitor · Trend · Pricing · Strategy Summary\nJSON agent messages]
    ING[On-request multimodal ingestion\nSemantic chunking] --> DATA[(Data layer\nIngested documents and structured data)]
    HF[Hugging Face MCP servers\nSelected servers and tools open] --> AG
    DATA --> RET[Retrieval layer\nText embeddings · modality-agnostic retrieval]
    RET --> AG
    AG --> ORCH
    ORCH --> CHECK{Configured threshold check}
    CHECK -->|Meets threshold| REPORT[Source-backed report\nPDF or Word]
    CHECK -->|Below threshold| HUMAN[Human evaluator]
    HUMAN --> REPORT
    REPORT --> U
```

The five documented layers are Data, Retrieval, Agent, Orchestration, and Application. Semantic retrieval finds relevant passages in unstructured documents; for structured data, an internal NL2SQL step translates the user's natural-language question into a query that is run against the structured tables. Agent findings are consolidated, checked against configured thresholds, and delivered with source references. The project describes source dates where available and disclosure of data limitations.

The selected technology stack is Python with FastAPI and Uvicorn for the backend; Vite and React for the frontend; LlamaIndex, pgvector and PostgreSQL for retrieval and data; CrewAI and LangGraph for multi-agent orchestration; Ollama and Azure OpenAI as model options; and Auth0 for authentication between frontend and backend. pgvector is the selected PostgreSQL vector extension. This is the documented technology selection, not a record that these components have been implemented or verified.

```mermaid
flowchart LR
    FE[Vite + React] -->|Auth0 authentication| API[FastAPI + Uvicorn\nPython]
    API --> ORCH[CrewAI + LangGraph\nOrchestration]
    ORCH --> AG[Specialised agents\nJSON messages]
    AG --> RET[LlamaIndex retrieval]
    RET --> DB[(PostgreSQL + pgvector)]
    ORCH -. model option .-> O[Ollama]
    ORCH -. model option .-> AZ[Azure OpenAI]
    API --> OUT[PDF or Word report]
```

## Agent Roles and Orchestration

| Agent | Documented responsibility |
|---|---|
| Competitor Analysis Agent | Analyse competitor strategies, product launches, features and positioning |
| Market Trend Agent | Extract emerging trends across research reports and industry content |
| Pricing Intelligence Agent | Track and compare pricing; detect pricing changes across competitors |
| Strategy Summary Agent | Combine other agents' outputs into a consolidated, decision-ready summary |

```mermaid
flowchart LR
    Q[Strategic query] --> R[Intent understanding and router]
    R --> C[Competitor Analysis]
    R --> M[Market Trend]
    R --> P[Pricing Intelligence]
    C --> S[Strategy Summary]
    M --> S
    P --> S
    S --> T[Threshold check and report flow]
```

The orchestrator coordinates tasks and routes each query to relevant agent or agents; complex scenarios use multiple agents. The four named mandatory scenarios require multi-agent validation. The detailed agent mapping for particular queries is described in the Project Approach Document as a design proposal. The project documents name CrewAI and LangGraph but do not define which framework owns each orchestration responsibility.

Agent-to-agent information is passed as JSON. The exact JSON schema, required fields, validation rules, and versioning are not defined. Hugging Face MCP tools are an additional source option; the agents authorized to call them and the conditions for use remain open.

## Knowledge Architecture and Ingestion (RAG)

The knowledge layer must support both unstructured and structured information.

| Knowledge type | Documented examples | Retrieval described |
|---|---|---|
| Unstructured | Market landscape and analyst reports; competitor strategy, product release and feature updates; pricing and packaging guides; regulatory and compliance overviews; methodology excerpts; internal intelligence summaries | Semantic search for relevant passages and meaning |
| Structured | Competitor/company registry, product portfolio, feature comparison, market pricing intelligence; example tables also include market segments | Structured queries for competitor metrics |

The standardized dataset document names the database `market_intelligence_db` and provides example schemas and synthetic records for `competitors`, `competitor_products`, `product_feature_comparison`, and `pricing_intelligence`. The README also lists `competitor_profiles`, `product_comparisons`, `pricing_history`, and `market_segments` as possible structured tables. The documents do not reconcile these naming differences into a final implemented schema.

Ingestion is multimodal and is intended to handle all data types, using semantic chunking. Embeddings are text-only; retrieval is modality-agnostic. The text embedding model name remains open. The selected vector extension is pgvector, with LlamaIndex and PostgreSQL in the chosen stack. The structured dataset is loaded by directly running the SQL queries/scripts in pgAdmin. At query time, NL2SQL translates the user's natural-language question into SQL internally, and that generated query is run against the structured data. Ingestion and refresh happen on request; there is no scheduler currently. The data volume remains open. Dataset receipt, completeness, data quality, detailed processing rules, and metadata rules remain to be verified or defined. Source names and dates are expected where available so findings can be attributed.

```mermaid
flowchart LR
    SRC[Documents and other data types] --> ING[On-request ingestion]
    ING --> CH[Multimodal handling\nSemantic chunking]
    CH --> EMB[Text-only embeddings]
    EMB --> VDB[(PostgreSQL + pgvector)]
    Q[Query] --> RET[Modality-agnostic retrieval]
    VDB --> RET
    RET --> EVID[Retrieved evidence]
    TAB[Structured dataset] -->|Load data: run SQL directly in pgAdmin| DB[(PostgreSQL tables)]
    Q --> N2S[Internal NL2SQL]
    N2S -->|Generated SQL query| DB
    DB --> EVID
    HF[Hugging Face MCP servers\nSelection and access open] --> EVID
    EVID --> AG[Relevant agents]
```

The exact set and volume of ingested data, text embedding model, Hugging Face MCP servers and tools, and agent-to-tool access policy remain open.

## Query Processing Flow

```mermaid
flowchart TD
    A[User submits strategic question] --> B[Understand intent]
    B --> C[Route to relevant agent or agents]
    C --> D[Retrieve document passages and/or structured records]
    D --> E[Specialised agents analyse evidence]
    E --> F[Strategy Summary Agent consolidates findings]
    F --> G{Configured thresholds met?}
    G -->|Yes| I[Generate source-attributed report]
    G -->|No| H[Human evaluator validates]
    H --> I
    I --> J[Download as PDF or Word]
```

Each reported insight should reference its supporting source. Source dates are shown where available, and data limitations are disclosed. The report is described as containing competitor analysis, trend analysis, pricing strategy, a strategic summary, and sources and review flags. The order and exact rendering of those report sections are not specified.

There is no fixed report structure. A sample report template has been generated as a proposal and should be treated as illustrative. The available download formats are PDF and Word.

## State, Memory and Response Management

The Strategy Summary Agent combines the specialised agents' findings and carries source references into the final report. Thresholds are configurable values in `.env` and are checked against each generated answer. If the thresholds are not met, the answer is handed to a human evaluator before it is reported.

Conversation memory is short-term and in-session only; there is no long-term memory. One session ID groups the conversation until the session is refreshed. Generated reports and intermediate agent results are held in that in-session memory. The precise session refresh behavior and storage implementation are not specified.

```mermaid
stateDiagram-v2
    [*] --> SessionActive: session ID created
    SessionActive --> SessionActive: query / JSON agent results / report held in session
    SessionActive --> SessionActive: next query in same session
    SessionActive --> SessionRefreshed: session refreshed
    SessionRefreshed --> SessionActive: new in-session context
    SessionRefreshed --> [*]
```

The evaluation plan defines six measures: retrieval relevance, factual accuracy, source attribution accuracy, report generation time, cost per query, and user-rated usefulness. Until the golden dataset is provided, T1 to T7 are the interim evaluation questions. The golden dataset is still pending. Threshold values, units, and scales remain open; the threshold values are configurable in `.env`.

## Failure and Escalation Paths

| Condition described in project documents | Documented handling |
|---|---|
| Answer falls below configured threshold | Hand off to a human evaluator before reporting |
| Insight has high uncertainty or requires interpretation | Escalate to a human analyst for validation |
| Finding is high impact | Human review is identified as a control |
| Evidence may be missing or outdated | Show source dates where available and disclose data limitations |
| Generated claims may be incorrect | Validate claims against retrieved evidence |
| Retrieval quality is poor | Evaluate retrieval performance and improve document processing |
| Unnecessary agent execution | Route queries only to relevant agents |
| High latency or cost | Track usage and optimise the workflow |

The documents do not define behavior for service outages, model errors, database failures, empty retrieval results, timeouts, retries, or unavailable human evaluators. The evaluator handoff process, named evaluators, and the way a review decision is recorded remain open.

```mermaid
flowchart TD
    ANSWER[Generated answer] --> CHECK{Compare with .env thresholds}
    CHECK -->|All required thresholds met| REPORT[Make report available]
    CHECK -->|One or more thresholds not met| HANDOFF[Human evaluator handoff]
    HANDOFF --> REVIEW{Evaluator review}
    REVIEW -->|Validated| REPORT
    REVIEW -->|Needs correction or remains uncertain| OPEN[Review outcome handling not defined]
```

## Security, Observability and Deployment

Auth0 is specified for authentication between the frontend and backend. Trust controls named in the project documents are source attribution and traceability, validation of claims against retrieved evidence, threshold checks with human evaluator handoff, and disclosure of source dates and data limitations. Role-based permissions and data protection requirements are not defined. Security for access to Hugging Face MCP servers and their tools is also open.

The project materials call for logging and observability at the capstone level and identify usage tracking, report generation time, and cost per query as items to track. The evaluation plan also lists retrieval relevance, factual accuracy, source attribution accuracy, and user-rated usefulness. Logging fields, dashboards, retention, alerting, and access to operational records are not specified.

The working application is in scope for cloud deployment. The cloud provider and target environment are still open, as are environment configuration beyond threshold values in `.env`, network design, release process, and deployment topology. The chosen stack includes local Ollama and Azure OpenAI model options; runtime selection and fallback behavior between them are not specified.

```mermaid
flowchart LR
    DEV[Application components] --> DEPLOY[Cloud deployment\nProvider and environment open]
    DEPLOY --> USERS[Users]
    DEPLOY --> AUTH[Auth0\nFrontend to backend]
    DEPLOY --> MCP[Hugging Face MCP\nServers, tools and access open]
    DEPLOY --> MODELS[Ollama or Azure OpenAI\nSelection and fallback open]
```

## Assumptions, Risks and Open Items

Thresholds are configurable values in `.env` and are checked against each generated answer; answers that do not meet them are handed to a human evaluator; reports are downloadable as PDF or Word. Agents pass information as JSON. Ingestion is multimodal with semantic chunking; embeddings are text-only and retrieval is modality-agnostic. Refresh is on request with no scheduler. Session memory is short-term and in-session only, grouped by a session ID until refreshed. Generated reports and intermediate agent results are held in that session memory. The sample report template is a proposal. Agent-to-use-case mappings and technology-to-layer mappings are design choices and may change.

| Risk or open item | Status in the project documents |
|---|---|
| Incorrect AI-generated insights | Mitigation: validate claims against retrieved evidence |
| Missing or outdated information | Mitigation: show source dates where available and disclose data limitations |
| Poor retrieval quality | Mitigation: evaluate retrieval and improve document processing |
| Unnecessary agent execution | Mitigation: route to relevant agents only |
| High latency or cost | Mitigation: track usage and optimise workflow |
| Uncertain strategic recommendations | Mitigation: escalate high-impact findings for human review |
| Golden evaluation dataset | Pending; T1 to T7 are used until it is provided |
| Threshold values, units and scales | Open; not defined in the source documents |
| Data receipt, checks and loading | To verify |
| Data volume | Open |
| Text embedding model name | Open |
| Hugging Face MCP servers and tools | Decision to use them is made; selected servers, tools, agent access, use conditions, and access security are open |
| Evaluators and review procedure | Open; people and review steps are not defined |
| User permissions and data protection | Open |
| Cloud provider and target environment | Open |
| Repository and basic quality checks | Open or to verify in Project Setup Readiness |
| Account access and tool setup | To verify |
| Delivery dates, milestones and risk owners | Open |

The Project Setup Readiness document records a conditional Go: the design, requirements and tool choices are documented, while data, access, threshold, evaluation, security and setup items remain to be verified or decided. The Evaluation and Measurement Plan records six metrics but no threshold values. The evaluation question set is interim until the golden dataset is provided.
