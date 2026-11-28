export const queryStages = {
  validate: { label: 'Validate', detail: 'Checking that your question can be processed.', phase: 'scope' },
  scope: { label: 'Classify', detail: 'Checking which parts of your question are within the research scope.', phase: 'scope' },
  mixed_scope: { label: 'Keep research portion', detail: 'Continuing with the research part of your question.', phase: 'scope' },
  scope_reply: { label: 'Prepare scope reply', detail: 'Preparing a response about what research can proceed.', phase: 'scope' },
  context: { label: 'Load context', detail: 'Checking source access and preparing relevant conversation context.', phase: 'scope' },
  plan: { label: 'ReAct selects tools', detail: 'Deciding which search or analysis to run next, or whether to move on to the draft.', phase: 'plan' },
  documents: { label: 'Search by meaning', detail: 'Looking for passages in your documents that match the meaning of the question.', phase: 'tool' },
  keyword_documents: { label: 'Search by keyword', detail: 'Looking for matching terms and phrases in your documents.', phase: 'tool' },
  hybrid_documents: { label: 'Combine searches', detail: 'Searching your documents by both meaning and keyword.', phase: 'tool' },
  records: { label: 'Look up records', detail: 'Looking up relevant structured records, such as products, prices or upload counts.', phase: 'tool' },
  public: { label: 'Search public sources', detail: 'Looking for relevant information in public sources.', phase: 'tool' },
  competitor_analysis: { label: 'Competitor analysis', detail: 'The competitor specialist is looking at products, positioning, or strategy.', phase: 'tool' },
  market_analysis: { label: 'Market trends analysis', detail: 'The market trends specialist is looking at growth, adoption, or market developments.', phase: 'tool' },
  pricing_analysis: { label: 'Pricing analysis', detail: 'The pricing specialist is comparing prices, models, or tiers.', phase: 'tool' },
  specialist_plan: { label: 'Plan analysis', detail: 'A specialist is identifying what evidence the analysis needs.', phase: 'tool' },
  specialist_analyze: { label: 'Analyze evidence', detail: 'A specialist is gathering evidence and developing findings.', phase: 'tool' },
  specialist_check: { label: 'Check findings', detail: 'The specialist is checking whether its findings answer the question and have source support.', phase: 'tool' },
  draft: { label: 'Draft response', detail: 'Preparing a response using the evidence and citing sources where available.', phase: 'answer' },
  evaluate: { label: 'Verify response', detail: 'Checking that the draft addresses your question and is supported by the evidence.', phase: 'answer' },
  review: { label: 'Request human review', detail: 'Requesting a human review before the draft can be shared.', phase: 'handoff' },
  finalize: { label: 'Finalize', detail: 'Saving the result and preparing to show your response or review status.', phase: 'answer' },
}

export type QueryStage = keyof typeof queryStages

export async function readQueryProgress<T>(
  response: Response,
  onStage: (stage: QueryStage) => void,
  onToolOptions: (options: QueryStage[]) => void,
): Promise<T> {
  if (!response.body || !response.headers.get('content-type')?.includes('application/x-ndjson')) {
    throw new Error('The service did not return a live response. Please try again.')
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      const lines = (buffer + value).split('\n')
      buffer = lines.pop() ?? ''
      for (const line of lines) {
        if (!line.trim()) continue
        const event = JSON.parse(line)
        if (event.type === 'stage' && Object.hasOwn(queryStages, event.stage)) {
          onStage(event.stage)
        } else if (event.type === 'tool_options' && Array.isArray(event.options)) {
          onToolOptions(event.options.filter((option: string) => Object.hasOwn(queryStages, option)))
        } else if (event.type === 'result') {
          return event.data as T
        } else if (event.type === 'error') {
          throw new Error(event.message)
        }
      }
    }
    throw new Error('The connection ended before your response arrived. Please try again.')
  } finally {
    // Releasing the lock leaves the server free to finish its response and background work.
    reader.releaseLock()
  }
}
