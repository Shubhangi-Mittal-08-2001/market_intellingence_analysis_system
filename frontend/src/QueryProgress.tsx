import { useState } from 'react'
import { queryStages, type QueryStage } from './queryProgressStream'

const requestNode = {
  label: 'Request',
  detail: 'Sending your question and selected sources to MarketLens.',
  phase: 'request',
}

export function QueryProgress({ stages, toolOptions }: { stages: QueryStage[]; toolOptions: QueryStage[] }) {
  const nodes = [requestNode, ...stages.map(stage => queryStages[stage])]
  const activeIndex = nodes.length - 1
  const [inspectedIndex, setInspectedIndex] = useState<number | null>(null)
  const selectedIndex = inspectedIndex ?? activeIndex
  const activeNode = nodes[activeIndex]
  const selectedNode = nodes[selectedIndex]
  const plans = stages.flatMap((stage, index) => stage === 'plan' ? [index + 1] : [])

  return (
    <section className="query-progress" aria-label="Query progress">
      <div className="query-progress-header">
        <p className="query-progress-title">Live query path</p>
        {inspectedIndex !== null && (
          <button className="query-progress-follow" type="button" onClick={() => setInspectedIndex(null)}>Back to live</button>
        )}
      </div>
      <div className="query-progress-diagram">
        <ol className="query-progress-flow" aria-label="Steps taken">
          {nodes.map((node, index) => {
            const active = index === activeIndex
            const selected = index === selectedIndex
            const pass = plans.indexOf(index)
            const isPlan = pass !== -1
            const nextPlan = plans[pass + 1] ?? nodes.length
            const runTools = isPlan ? stages.slice(index, nextPlan - 1) : []
            return (
              <li key={index} className={isPlan ? 'query-progress-plan' : undefined}>
                {pass > 0
                  ? <span className="query-progress-loop"><span aria-hidden="true">↶</span> Results return to ReAct</span>
                  : index > 0 && <span className="query-progress-arrow" aria-hidden="true" />}
                <button
                  type="button"
                  className="query-progress-node"
                  data-phase={node.phase}
                  aria-current={active ? 'step' : undefined}
                  aria-pressed={selected}
                  onClick={() => setInspectedIndex(active ? null : index)}
                >
                  <span className="query-progress-indicator" aria-hidden="true">{active ? '' : '✓'}</span>
                  {isPlan ? `ReAct · Pass ${pass + 1}` : node.label}
                </button>
                {isPlan && toolOptions.length > 0 && (
                  <div className="query-progress-tools">
                    <span className="query-progress-tools-title">Available tools</span>
                    <ul aria-label={`Tools available in pass ${pass + 1}`}>
                      {toolOptions.map(tool => {
                        const chosen = runTools.includes(tool)
                        return <li key={tool} data-chosen={chosen || undefined}>
                          {queryStages[tool].label}{chosen && <strong> · Selected</strong>}
                        </li>
                      })}
                    </ul>
                  </div>
                )}
              </li>
            )
          })}
        </ol>
      </div>
      <p className="query-progress-detail">
        <strong>{selectedIndex === activeIndex ? 'In progress' : selectedNode.label}</strong>
        <span>{selectedNode.detail}</span>
      </p>
      <span className="query-progress-announcement" role="status">{activeNode.label}. {activeNode.detail}</span>
    </section>
  )
}
