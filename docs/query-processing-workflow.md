# Query Processing Workflow

This diagram reflects the current `/query` implementation. The scope LLM runs first. In-scope requests go directly to ReAct. A specialist LangGraph is built and invoked only when ReAct selects a specialist agent tool.

```mermaid
flowchart TD
    A[POST /query] --> B[LLM scope classification]
    B --> C{Scope result}
    C -- Out of scope --> D[Create query history]
    D --> E[Return out-of-scope response]
    C -- Classifier unavailable --> F[Create query history]
    F --> G[Return temporary-unavailable response]
    C -- In scope --> H[Validate selected document access]
    H --> I[Create query history]
    I --> J[ReAct receives query and available tool descriptions]

    J --> K{ReAct tool choice}
    K -- Retrieval / Tavily --> L[Execute selected tool and add evidence]
    L --> J
    K -- Specialist agent --> M[Lazy-build and invoke specialist LangGraph]
    M --> N[Planner: assess context and identify gaps/tools]
    N --> O[Execution node: retrieve evidence and draft finding]
    O --> P[Check/refine: quality, completeness, relevance, faithfulness and citations]
    P --> Q{Checks pass or retry limit reached?}
    Q -- No; carry gaps forward --> R[Refine state]
    R --> N
    Q -- Yes --> S[Finalize best checked finding; retain gaps if incomplete]
    S --> T[Return checked finding and evidence to ReAct]
    T --> J
    K -- Tools complete --> U[Answer service synthesizes a titled answer with section headings]

    U --> V{Evidence found?}
    V -- No --> W[Persist no-evidence result]
    W --> X[Return no-evidence response]
    V -- Yes --> Y[Repair answer and validate citations]
    Y --> Z[Final evaluator generates answer scores]
    Z --> AA{Scores pass configured thresholds?}
    AA -- Yes --> AG[Persist ready answer and execution details]
    AG --> AB[Return answer to UI]
    AA -- No --> AC[Send handoff email and withhold answer]
    AC --> AD{Email sent?}
    AD -- Yes --> AE[Set pending human review status]
    AD -- No --> AF[Set handoff notification failed status]
    AE --> AI[Persist handoff result]
    AF --> AI
    AI --> AJ[Return status without answer to UI]

    I -. Processing error .-> AH[Mark query history failed]
    J -. ReAct/tool error .-> AH
    M -. Agent workflow error .-> AH
    U -. Synthesis error .-> AH

    classDef conditional fill:#fff4ce,stroke:#b7791f,color:#222;
    class C,K,Q,V,AA conditional;
```

## What the graph means

- There is no always-on query LangGraph between scope classification and ReAct.
- Retrieval and Tavily tools execute directly when ReAct selects them.
- Specialist workflows use the `planner -> execution_node -> check_refine` graph. A failed check returns its gaps to the planner while retry attempts remain.
- The specialist check evaluates answer quality, completeness, relevance, faithfulness, and citation integrity. Incomplete specialist findings are traced and persisted with check results and gaps rather than partial finding text.
- A checked specialist result returns to ReAct. ReAct-selected evidence and findings go to the answer service, which creates the final user-facing answer.
- The final evaluator scores that synthesized answer. Passing scores return the answer to the UI; failing scores send it to the reviewer by email and withhold the answer from the UI. If there is no evidence, the no-evidence response returns without final evaluation.
- User-facing answers use plain text with a title, section headings, and subheadings. Markdown is removed before UI and email delivery.

## Implementation map

- Scope gate and request handling: `backend/app/service/retrieval/query_service.py`
- Direct ReAct-to-synthesis pipeline: `backend/app/service/retrieval/query_pipeline.py`
- ReAct tool definitions and dispatch: `backend/app/service/agents/react_supervisor.py`
- Conditional specialist graph and quality checks: `backend/app/service/agents/specialist_workflow.py`
- Lazy specialist graph entry points: `backend/app/service/agents/*_agent.py`
