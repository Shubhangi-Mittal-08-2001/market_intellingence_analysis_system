import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { useAuth0 } from '@auth0/auth0-react'
import { appUrl } from './appUrl'
import { QueryProgress } from './QueryProgress'
import { readQueryProgress, type QueryStage } from './queryProgressStream'
import './App.css'

type Role = 'admin' | 'user'
type DocumentRow = { document_id: string; filename: string; content_type: string; status: string; active_status: boolean; created_at: string; size_bytes: number; chunks_created: number }
type SessionRow = { session_id: string; user_id?: string; created_at: string; last_activity_at: string; question_preview?: string | null }
type QueryRow = { query_id: string; session_id: string; query: string; answer: string | null; response_kind?: string; human_handoff?: { notification_status?: string } | null; status: string; created_at: string; completed_at?: string | null; sources?: Citation[]; document_selection?: { scope: 'all' | 'selected'; documents: { document_id: string; filename: string }[] } | null }
type PendingReviewRow = { query_id: string; session_id: string; user_id: string; query: string; created_at: string; handoff_reason?: string | null; handoff_priority?: string | null; notification_status?: 'sent' | 'failed' | null }
type ReviewEvidence = {
  evidence_id?: string
  stable_evidence_id?: string
  source_name?: string
  text?: string
  source_references?: string[]
  metadata?: {
    evidence_origin?: string
    evidence_type?: string
    publisher?: string
    publication_date?: string
    page_number?: number
    page?: number
    original_url?: string
  } | null
}
type ReviewContext = { query_id: string; query: string; generated_answer: string; retrieved_evidence: ReviewEvidence[]; citations?: Citation[]; evaluation: { faithfulness?: number | null; relevance?: number | null; context_precision?: number | null; context_precision_rationale?: string | null; confidence?: number | null; confidence_rationale?: string | null; handoff_reason?: string | null; rationale?: string | null; faithfulness_rationale?: string | null; relevance_rationale?: string | null } }
type Citation = { citation_id: string; evidence_id?: string; source_name: string; publisher?: string | null; original_url?: string | null; publication_date?: string | null; page_number?: number | null; excerpt: string; evidence_origin?: string; evidence_type?: string; source_references?: string[] }
type Answer = { query_id: string; session_id: string; query: string; answer?: string | null; answer_status?: string; session_memory_limit?: number | null; failure_message?: string; response_kind?: string; human_handoff?: { notification_status?: string } | null; handoff_notification_status?: string; handoff_reason?: string; citations?: Citation[]; retrieval_summary?: { cited_evidence_count: number; retrieved_evidence_count: number }; evaluation?: { confidence?: number | null; faithfulness?: number | null; relevance?: number | null } }
type Page = 'overview' | 'knowledge' | 'conversations' | 'profile' | 'reviews'
type UploadStatus = { filename: string; phase: 'preparing' | 'uploading' | 'processing'; progress: number }

const historyAnswerStatus = (status: string, responseKind?: string, handoff?: { notification_status?: string } | null) => status === 'completed' ? responseKind === 'handoff' ? handoff?.notification_status === 'sent' ? 'pending_human_review' : 'handoff_notification_failed' : responseKind && responseKind !== 'answer' ? responseKind : 'ready' : status === 'started' ? 'processing' : 'failed'

const API = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')
const ROLE_CLAIM = `${(import.meta.env.VITE_AUTH0_CUSTOM_NAMESPACE || 'https://stateful-agent.com').replace(/\/$/, '')}/roles`
const humanError = (error: unknown) => {
  const message = error instanceof Error ? error.message : ''
  if (/failed to fetch|networkerror/i.test(message)) return 'We couldn’t reach the service. Check your connection and try again.'
  if (/login_required|consent_required|missing_refresh_token/i.test(message)) return 'Your sign-in needs refreshing. Please sign in again.'
  return message || 'Something went wrong. Please try again.'
}
const friendlyDate = (value?: string | null) => {
  if (!value) return '—'
  const dateOnly = /^(\d{2})-(\d{2})-(\d{4})$/.exec(value)
  if (dateOnly) {
    const [, day, month, year] = dateOnly
    const parsed = new Date(Number(year), Number(month) - 1, Number(day))
    if (parsed.getFullYear() !== Number(year) || parsed.getMonth() !== Number(month) - 1 || parsed.getDate() !== Number(day)) return 'Date unavailable'
    return new Intl.DateTimeFormat(undefined, { dateStyle: 'medium' }).format(parsed)
  }
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return 'Date unavailable'
  return new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(parsed)
}
const fileSize = (bytes: number) => bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`

function Icon({ name }: { name: string }) {
  const paths: Record<string, string> = { grid: 'M3 3h7v7H3z M14 3h7v7h-7z M14 14h7v7h-7z M3 14h7v7H3z', book: 'M4 19.5A2.5 2.5 0 016.5 17H20 M6.5 2H20v20H6.5A2.5 2.5 0 014 19.5v-15A2.5 2.5 0 016.5 2z', chat: 'M21 11.5a8.4 8.4 0 01-.9 3.8 8.5 8.5 0 01-7.6 4.7 8.4 8.4 0 01-3.8-.9L3 21l1.9-5.7a8.4 8.4 0 01-.9-3.8 8.5 8.5 0 014.7-7.6 8.4 8.4 0 013.8-.9h.5a8.5 8.5 0 018 8z', user: 'M20 21v-2a4 4 0 00-4-4H8a4 4 0 00-4 4v2 M12 11a4 4 0 100-8 4 4 0 000 8z', shield: 'M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11z M9 12l2 2 4-4', plus: 'M12 5v14 M5 12h14', search: 'M11 19a8 8 0 110-16 8 8 0 010 16z M21 21l-4.35-4.35', arrow: 'M7 17L17 7 M7 7h10v10', upload: 'M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4 M17 8l-5-5-5 5 M12 3v12', logout: 'M9 21H5a2 2 0 01-2-2V5a2 2 0 012-2h4 M16 17l5-5-5-5 M21 12H9' }
  return <svg className="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[name] || paths.grid} /></svg>
}

function AnswerState({ message }: { message: Answer }) {
  if (message.answer && ['ready', 'clarification', 'out_of_scope', 'temporarily_unavailable', 'no_evidence'].includes(message.answer_status || 'ready')) return <FormattedAnswer text={message.answer} />
  if (message.answer_status === 'processing') return <div className="searching-state" role="status"><span className="loading-spinner"/>Preparing your answer…</div>
  if (message.answer_status === 'pending_human_review') return <div className="handoff-note"><b>Your question has been escalated for human review.</b><p>A human evaluator has been notified and will take it from here. Your question is now with our review team.</p></div>
  if (message.answer_status === 'handoff_notification_failed') return <div className="handoff-note"><b>We couldn’t complete the automated review.</b><p>We couldn’t confirm that a human evaluator was notified. Please try again later or contact support for help.</p></div>
  return <div className="answer-failure"><b>We couldn’t complete this answer.</b><p>{message.failure_message || 'Please try again in a moment.'} Your question is still in the conversation.</p></div>
}

function plainText(value: string, preserveBullets = false) {
  // Repair the apostrophe in previously saved answers as well.
  const text = value.replace(new RegExp(`(\\p{L})${String.fromCharCode(2)}(?=\\p{L})`, 'gu'), "$1'")
  const lines = text.split(/\r?\n/).map(rawLine => {
    let line = rawLine.trim()
    if (/^```/.test(line) || /^(?:-{3,}|\*{3,}|_{3,})$/.test(line) || /^\|?\s*:?-{3,}/.test(line)) return ''
    line = line.replace(/^#{1,6}\s*/, '').replace(/^>\s?/, '')
    line = line.replace(/^(?:[-*+]\s+|\d+[.)]\s+)/, preserveBullets ? '• ' : '')
    line = line.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '$1 ($2)')
    line = line.replace(/\*\*(.+?)\*\*|__(.+?)__|~~(.+?)~~/g, '$1$2$3')
    line = line.replace(/(?<!\*)\*([^*\n]+)\*(?!\*)|(?<!_)_([^_\n]+)_(?!_)/g, '$1$2')
    line = line.replace(/`([^`]+)`/g, '$1')
    if (line.startsWith('|') && line.endsWith('|')) line = line.slice(1, -1).split('|').map(cell => cell.trim()).filter(Boolean).join('; ')
    return line
  })
  return lines.join('\n').replace(/\n{3,}/g, '\n\n').trim()
}

function FormattedAnswer({ text }: { text: string }) {
  const blocks = plainText(text, true).split(/\n\s*\n/).filter(Boolean)
  return <div className="answer-text">{blocks.map((block, index) => {
    const lines = block.split('\n')
    const firstLine = lines[0]
    const isHeading = firstLine.length <= 100 && /^[^:•]+:$/.test(firstLine)
    if (index === 0 && lines.length === 1 && !isHeading && firstLine.length <= 140 && !/^(?:•|.*[.!?]$)/.test(firstLine)) return <h3 key={index}>{firstLine}</h3>
    const body = isHeading ? lines.slice(1) : lines
    const groups = body.reduce<{ list: boolean; lines: string[] }[]>((result, line) => {
      const list = line.startsWith('• ')
      const previous = result.at(-1)
      if (previous?.list === list) previous.lines.push(line)
      else result.push({ list, lines: [line] })
      return result
    }, [])
    return <Fragment key={index}>
      {isHeading && <h4>{firstLine.slice(0, -1)}</h4>}
      {groups.map((group, groupIndex) => group.list
        ? <ul key={groupIndex}>{group.lines.map((line, lineIndex) => <li key={lineIndex}>{line.slice(2)}</li>)}</ul>
        : <p key={groupIndex}>{group.lines.join('\n')}</p>)}
    </Fragment>
  })}</div>
}

function SourceList({ citations }: { citations: Citation[] }) {
  const [showAll, setShowAll] = useState(false)
  const visibleCitations = showAll ? citations : citations.slice(0, 2)
  const sourceType = (origin?: string) => origin === 'SQL' ? 'Structured data' : origin === 'MCP' ? 'External source' : origin === 'indexed_document' ? 'Your document' : 'Supporting source'
  return <section className="citations" aria-label="Sources used in this answer">
    <div className="sources-header"><div><span className="citation-label">SUPPORTING SOURCES</span><strong>{citations.length} {citations.length === 1 ? 'source' : 'sources'} cited</strong></div><span>Open a source to view its excerpt</span></div>
    {visibleCitations.map((cite, index) => <details className="citation source-card" key={`${cite.citation_id}-${index}`}>
      <summary><span className="citation-number">{cite.citation_id || `S${index + 1}`}</span><span className="source-title"><b>{cite.source_name || 'Source details unavailable'}</b><small>{[cite.publisher, sourceType(cite.evidence_origin), cite.publication_date, cite.page_number ? `Page ${cite.page_number}` : null].filter(Boolean).join(' · ')}</small></span><span className="source-chevron" aria-hidden="true">⌄</span></summary>
      <div className="source-detail"><p>{plainText(cite.excerpt || 'No excerpt is available for this source.')}</p>{cite.evidence_type && <span className="source-evidence-type">{cite.evidence_type.replaceAll('_', ' ')}</span>}{cite.original_url && <a href={cite.original_url} target="_blank" rel="noreferrer">Open original source <span aria-hidden="true">↗</span></a>}</div>
    </details>)}
    {citations.length > 2 && <button className="citations-toggle" type="button" onClick={() => setShowAll(value => !value)}>{showAll ? 'Show fewer sources' : `More sources (${citations.length - 2})`}</button>}
  </section>
}

function reviewSourceKind(origin?: string) {
  switch (origin) {
    case 'SQL': return 'Market database'
    case 'MCP': return 'Web source'
    case 'indexed_document': return 'Uploaded document'
    default: return 'Supporting evidence'
  }
}

function ReviewSources({ context }: { context: ReviewContext }) {
  const citations = context.citations ?? []
  const citedIds = new Set(citations.map(citation => citation.evidence_id).filter(Boolean))
  const sources = [
    ...citations.map(citation => ({
      id: citation.citation_id,
      title: citation.source_name,
      excerpt: (citation.evidence_id && context.retrieved_evidence.find(item => item.stable_evidence_id === citation.evidence_id)?.text) || citation.excerpt,
      origin: citation.evidence_origin,
      publisher: citation.publisher,
      date: citation.publication_date,
      page: citation.page_number,
      references: [...(citation.source_references ?? []), citation.original_url],
    })),
    ...context.retrieved_evidence.filter(item => !citedIds.has(item.stable_evidence_id)).map((item, index) => {
      const metadata = item.metadata
      return {
        id: item.evidence_id || `Evidence ${index + 1}`,
        title: item.source_name,
        excerpt: item.text,
        origin: metadata?.evidence_origin,
        publisher: metadata?.publisher,
        date: metadata?.publication_date,
        page: metadata?.page_number ?? (typeof metadata?.page === 'number' ? metadata.page + 1 : null),
        references: [...(item.source_references ?? []), metadata?.original_url],
      }
    }),
  ]

  return <section className="review-sources" aria-labelledby="review-sources-title">
    <h3 id="review-sources-title">Sources <span>{sources.length}</span></h3>
    {sources.length === 0 && <p>No supporting sources were saved for this review.</p>}
    {sources.map((source, index) => {
      const references = new Set<string>()
      for (const value of source.references) {
        if (value && value !== 'unavailable') references.add(value)
      }
      const link = [...references].find(value => /^https?:\/\//i.test(value))
      const databaseReferences = source.origin === 'SQL' ? [...references].filter(value => !/^https?:\/\//i.test(value)) : []
      const metadata = [
        reviewSourceKind(source.origin),
        source.publisher,
        source.page != null ? `Page ${source.page}` : null,
        source.date,
      ].filter(value => value && value !== 'unavailable')
      return <details className="citation source-card" key={`${source.id}-${index}`} open={index === 0 || undefined}>
        <summary>
          <span className="citation-number">{source.id}</span>
          <span className="source-title"><b>{source.title || 'Source title unavailable'}</b><small>{metadata.join(' ? ')}</small></span>
          <span className="source-chevron" aria-hidden="true">?</span>
        </summary>
        <div className="source-detail">
          <p>{plainText(source.excerpt ?? '') || 'No excerpt was saved for this source.'}</p>
          {databaseReferences.length > 0 && <p className="review-data-reference">Database references ? {databaseReferences.join(', ')}</p>}
          {link && <a href={link} target="_blank" rel="noreferrer">Open original source <span aria-hidden="true">?</span></a>}
        </div>
      </details>
    })}
  </section>
}

function ReviewDialog({ context, busy, error, onDismiss, children }: { context: ReviewContext; busy: boolean; error: string; onDismiss: () => void; children: ReactNode }) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = dialogRef.current
    dialog?.showModal()
    return () => dialog?.close()
  }, [])

  const evaluation = context.evaluation
  return <dialog className="review-modal" ref={dialogRef} aria-labelledby="review-title" onCancel={event => {
    event.preventDefault()
    if (!busy) onDismiss()
  }}>
    <header className="review-header">
      <h2 id="review-title">Human evaluation</h2>
      <button type="button" className="modal-close" onClick={onDismiss} disabled={busy} aria-label="Close review">?</button>
    </header>
    <div className="review-layout">
      <div className="review-material">
        <section className="review-question">
          <h3>Question</h3>
          <p>{context.query}</p>
        </section>
        {evaluation.handoff_reason && <div className="review-handoff"><strong>Handoff reason</strong><p>{evaluation.handoff_reason}</p></div>}
        <section className="review-draft">
          <h3>Draft answer</h3>
          <FormattedAnswer text={context.generated_answer || 'No draft answer was saved.'}/>
        </section>
        <ReviewSources context={context}/>
      </div>
      <aside className="review-sidebar">
        <h3>Reviewer assessment</h3>
        <div className="review-metrics" aria-label="Automated evaluation scores and rationales">
          {([
            ['Relevance', evaluation.relevance, evaluation.relevance_rationale],
            ['Faithfulness', evaluation.faithfulness, evaluation.faithfulness_rationale],
            ['Context precision', evaluation.context_precision, evaluation.context_precision_rationale],
            ['Judge confidence', evaluation.confidence, evaluation.confidence_rationale],
          ] as const).map(([label, score, rationale]) => (
            <details className="review-rationale" key={label}>
              <summary><span>{label}</span><strong>{score == null ? 'Unavailable' : `${Math.round(score * 100)}%`}</strong></summary>
              <p>{rationale?.trim() || 'No rationale was recorded for this metric.'}</p>
            </details>
          ))}
          {evaluation.rationale && <details className="review-rationale">
            <summary>Overall evaluator rationale</summary>
            <p>{evaluation.rationale}</p>
          </details>}
        </div>
        {error && <p className="review-error" role="alert">{error}</p>}
        {children}
      </aside>
    </div>
  </dialog>
}

function DocumentScopeSelector({ documents, selected, onChange }: { documents: DocumentRow[]; selected: string[]; onChange: (ids: string[]) => void }) {
  const selectorRef = useRef<HTMLDetailsElement>(null)
  const ready = documents.filter(document => document.status === 'processed' && document.active_status)
  const summary = selected.length === 0 ? 'All documents' : `${selected.length} document${selected.length === 1 ? '' : 's'} selected`
  useEffect(() => {
    const closeOnOutsidePointer = (event: PointerEvent) => {
      if (event.target instanceof Node && !selectorRef.current?.contains(event.target)) {
        selectorRef.current?.removeAttribute('open')
      }
    }
    document.addEventListener('pointerdown', closeOnOutsidePointer)
    return () => document.removeEventListener('pointerdown', closeOnOutsidePointer)
  }, [])
  const changeSelection = (ids: string[]) => {
    onChange(ids)
    selectorRef.current?.removeAttribute('open')
  }
  return <details className="document-scope" ref={selectorRef}>
    <summary><span>Search in</span><b>{summary}</b><span aria-hidden="true">⌄</span></summary>
    <div className="document-scope-menu">
      <label><input type="checkbox" checked={selected.length === 0} onChange={() => changeSelection([])}/> All documents</label>
      {ready.length ? ready.map(document => <label key={document.document_id}><input type="checkbox" checked={selected.includes(document.document_id)} onChange={event => changeSelection(event.target.checked ? [...selected, document.document_id] : selected.filter(id => id !== document.document_id))}/><span title={document.filename}>{document.filename}</span></label>) : <p>{documents.length ? 'No processed documents are ready to search.' : 'Upload a document to search your library.'}</p>}
    </div>
  </details>
}

function PaginationControls({ page, pageCount, onPageChange, label }: { page: number; pageCount: number; onPageChange: (page: number) => void; label: string }) {
  if (pageCount <= 1) return null
  return <nav className="pagination-controls" aria-label={label}>
    <button type="button" className="button secondary" onClick={() => onPageChange(page - 1)} disabled={page === 0}>Previous</button>
    <span>Page {page + 1} of {pageCount}</span>
    <button type="button" className="button secondary" onClick={() => onPageChange(page + 1)} disabled={page + 1 >= pageCount}>Next</button>
  </nav>
}

function AdminSessionList({ sessions }: { sessions: SessionRow[] }) {
  const [page, setPage] = useState(0)
  const pageSize = 10
  const pageCount = Math.max(1, Math.ceil(sessions.length / pageSize))
  const visibleSessions = sessions.slice(page * pageSize, (page + 1) * pageSize)
  return <>
    <div className="admin-user-session-list">{visibleSessions.map(session => <div className="admin-user-session" key={session.session_id}><span className="session-dot"/><span className="session-label"><b>Conversation session</b><code>{session.session_id}</code></span><span className="session-dates"><small>Started {friendlyDate(session.created_at)}</small><small>Last active {friendlyDate(session.last_activity_at)}</small></span></div>)}</div>
    <PaginationControls page={page} pageCount={pageCount} onPageChange={setPage} label="User conversation session pages"/>
  </>
}

function App() {
  const auth = useAuth0()
  const { user, isAuthenticated, isLoading, loginWithRedirect, logout, getAccessTokenSilently } = auth
  const [requestedPage, setRequestedPage] = useState<Page>('overview')
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [menuOpen, setMenuOpen] = useState(false)
  const [documents, setDocuments] = useState<DocumentRow[]>([])
  const [selectedDocumentIds, setSelectedDocumentIds] = useState<string[]>([])
  const [sessions, setSessions] = useState<SessionRow[]>([])
  const [sessionsHasMore, setSessionsHasMore] = useState(false)
  const [loadingMoreSessions, setLoadingMoreSessions] = useState(false)
  const [sessionsOffset, setSessionsOffset] = useState(0)
  const [queries, setQueries] = useState<QueryRow[]>([])
  const [activeSession, setActiveSession] = useState('')
  const [messages, setMessages] = useState<Answer[]>([])
  const messageAreaRef = useRef<HTMLDivElement>(null)
  const followProgress = useRef(true)
  const [messagesHasMore, setMessagesHasMore] = useState(false)
  const [loadingConversation, setLoadingConversation] = useState(false)
  const [loadingOlderMessages, setLoadingOlderMessages] = useState(false)
  const [pendingPrompt, setPendingPrompt] = useState<string | null>(null)
  const [queryStages, setQueryStages] = useState<QueryStage[]>([])
  const [queryToolOptions, setQueryToolOptions] = useState<QueryStage[]>([])
  const [prompt, setPrompt] = useState('')
  const [search, setSearch] = useState('')
  const [documentsPage, setDocumentsPage] = useState(0)
  const [adminUsersPage, setAdminUsersPage] = useState(0)
  const [pendingReviews, setPendingReviews] = useState<PendingReviewRow[]>([])
  const [pendingReviewsHasMore, setPendingReviewsHasMore] = useState(false)
  const [pendingReviewsOffset, setPendingReviewsOffset] = useState(0)
  const [loadingMoreReviews, setLoadingMoreReviews] = useState(false)
  const [conversationSessionsPage, setConversationSessionsPage] = useState(0)
  const [busy, setBusy] = useState(false)
  const [loadingData, setLoadingData] = useState(true)
  const [uploadStatus, setUploadStatus] = useState<UploadStatus | null>(null)
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  const [calibration, setCalibration] = useState<Record<string, unknown> | null>(null)
  const [serviceHealthy, setServiceHealthy] = useState<boolean | null>(null)
  const [reviewContext, setReviewContext] = useState<ReviewContext | null>(null)
  const [reviewRelevance, setReviewRelevance] = useState('0.8')
  const [reviewFaithfulness, setReviewFaithfulness] = useState('0.8')
  const [reviewContextPrecision, setReviewContextPrecision] = useState('0.8')
  const [reviewEvaluatorCorrect, setReviewEvaluatorCorrect] = useState('true')
  const [reviewComments, setReviewComments] = useState('')

  const role = useMemo<Role>(() => {
    if (!isAuthenticated || !user) return 'user'
    const roles = user[ROLE_CLAIM] as string[] | string | undefined
    const list = Array.isArray(roles) ? roles : roles ? [roles] : []
    return list.some(item => ['admin', 'market_admin'].includes(item.toLowerCase())) ? 'admin' : 'user'
  }, [isAuthenticated, user])

  // Keep the visible page valid for the current role without correcting state in an effect.
  const page: Page = role === 'admin'
    ? requestedPage === 'profile' ? 'profile' : 'reviews'
    : requestedPage === 'reviews' ? 'overview' : requestedPage
  const setPage = setRequestedPage

  useEffect(() => {
    const area = messageAreaRef.current
    if (pendingPrompt && area && followProgress.current) area.scrollTop = area.scrollHeight
  }, [pendingPrompt, queryStages, page])

  useEffect(() => {
    if (!error) return
    const timeout = window.setTimeout(() => setError(''), 10000)
    return () => window.clearTimeout(timeout)
  }, [error])

  useEffect(() => {
    if (!notice) return
    const timeout = window.setTimeout(() => setNotice(''), 6000)
    return () => window.clearTimeout(timeout)
  }, [notice])

  const adminUsers = useMemo(() => {
    const users = new Map<string, SessionRow[]>()
    sessions.forEach(session => {
      if (!session.user_id) return
      const userSessions = users.get(session.user_id) || []
      userSessions.push(session)
      users.set(session.user_id, userSessions)
    })
    return [...users.entries()].map(([userId, userSessions]) => ({
      userId,
      sessions: userSessions,
      lastActivity: userSessions.reduce((latest, session) => session.last_activity_at > latest ? session.last_activity_at : latest, userSessions[0]?.last_activity_at || ''),
    }))
  }, [sessions])

  const token = useCallback(() => getAccessTokenSilently({ authorizationParams: { audience: import.meta.env.VITE_AUTH0_AUDIENCE } }), [getAccessTokenSilently])
  const api = useCallback(async <T,>(
    path: string,
    init: RequestInit = {},
    readResponse?: (response: Response) => Promise<T>,
  ): Promise<T> => {
    const accessToken = await token()
    const response = await fetch(`${API}${path}`, { ...init, headers: { Authorization: `Bearer ${accessToken}`, ...(init.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }), ...init.headers } })
    if (!response.ok) {
      let detail = ''
      try { const data = await response.json(); detail = typeof data.detail === 'string' ? data.detail : '' } catch { /* use a friendly fallback */ }
      const messages: Record<number, string> = { 401: 'Your session has expired. Please sign in again.', 403: 'You don’t have access to this area.', 404: 'We couldn’t find that item.', 413: 'That file is too large to upload.', 422: 'Please check the information and try again.', 502: 'The service is temporarily unavailable. Please try again shortly.' }
      Object.assign(messages, {
        400: 'The request could not be processed. Check it and try again.',
        408: 'The request took too long. Please try again.',
        409: 'This request conflicts with the current state. Refresh and try again.',
        429: 'Too many requests were sent. Wait a moment and try again.',
        500: 'The service hit an unexpected error. Please try again shortly.',
        503: 'The service is temporarily unavailable. Please try again shortly.',
        504: 'The service took too long to respond. Please try again shortly.',
      })
      const safeDetailStatus = [400, 404, 409, 413, 422].includes(response.status)
      throw new Error(safeDetailStatus && detail ? detail : messages[response.status] || 'We couldn’t complete that request. Please try again.')
    }
    if (response.status === 204) return undefined as T
    if (readResponse) return readResponse(response)
    return response.json() as Promise<T>
  }, [token])

  const refresh = useCallback(async () => {
    if (!isAuthenticated) return
    try {
      const loadSessions = async () => {
        if (role !== 'admin') {
          const firstPage = await api<SessionRow[]>('/sessions?limit=20&offset=0')
          setSessionsHasMore(firstPage.length === 20)
          setSessionsOffset(firstPage.length)
          return firstPage
        }
        setSessionsHasMore(false)
        setSessionsOffset(0)
        const allSessions: SessionRow[] = []
        for (let offset = 0; ; offset += 100) {
          const page = await api<SessionRow[]>(`/sessions?limit=100&offset=${offset}`)
          allSessions.push(...page)
          if (page.length < 100) return allSessions
        }
      }
      const loadDocuments = async () => {
        if (role === 'admin') return []
        const allDocuments: DocumentRow[] = []
        for (let offset = 0; ; offset += 20) {
          const page = await api<DocumentRow[]>(`/documents?limit=20&offset=${offset}`)
          allDocuments.push(...page)
          if (page.length < 20) return allDocuments
        }
      }
      const historyRequest = role === 'admin' ? Promise.resolve([] as QueryRow[]) : api<QueryRow[]>('/queries?limit=20')
      const pendingReviewsRequest = role === 'admin'
        ? api<PendingReviewRow[]>('/evaluation/pending-reviews?limit=50&offset=0')
        : Promise.resolve([] as PendingReviewRow[])
      const [docs, chats, history, pending] = await Promise.all([loadDocuments(), loadSessions(), historyRequest, pendingReviewsRequest])
      setDocuments(docs); setSessions(chats); setQueries(history)
      setPendingReviews(pending); setPendingReviewsOffset(pending.length); setPendingReviewsHasMore(role === 'admin' && pending.length === 50)
      setDocumentsPage(0); setConversationSessionsPage(0); setAdminUsersPage(0)
    } catch (e) { setError(humanError(e)) } finally { setLoadingData(false) }
  }, [api, isAuthenticated, role])

  // The effect synchronizes the authenticated view with backend data; refresh updates state after its requests resolve.
  // eslint-disable-next-line react-hooks/set-state-in-effect
  useEffect(() => { void refresh() }, [refresh])
  useEffect(() => { void fetch(`${API}/health`).then(response => setServiceHealthy(response.ok)).catch(() => setServiceHealthy(false)) }, [])
  useEffect(() => {
    if (page !== 'reviews' || role !== 'admin') return
    void api<Record<string, unknown>>('/evaluation/calibration').then(setCalibration).catch(e => setError(humanError(e)))
  }, [page, role, api])

  const startChat = async () => {
    setBusy(true); setError('')
    try { const session = await api<SessionRow>('/sessions', { method: 'POST', body: '{}' }); setSessions(current => [session, ...current]); setSessionsOffset(offset => offset + 1); setActiveSession(session.session_id); setMessages([]); setMessagesHasMore(false); setPendingPrompt(null); setPage('conversations') }
    catch (e) { setError(humanError(e)) } finally { setBusy(false) }
  }
  const loadMoreSessions = async () => {
    if (loadingMoreSessions || !sessionsHasMore) return
    setLoadingMoreSessions(true)
    try {
      const page = await api<SessionRow[]>(`/sessions?limit=20&offset=${sessionsOffset}`)
      setSessions(current => [...current, ...page.filter(item => !current.some(existing => existing.session_id === item.session_id))])
      setSessionsOffset(offset => offset + page.length)
      setSessionsHasMore(page.length === 20)
    } catch (e) { setError(humanError(e)) } finally { setLoadingMoreSessions(false) }
  }
  const loadMorePendingReviews = async () => {
    if (loadingMoreReviews || !pendingReviewsHasMore) return
    setLoadingMoreReviews(true)
    try {
      const page = await api<PendingReviewRow[]>(`/evaluation/pending-reviews?limit=50&offset=${pendingReviewsOffset}`)
      setPendingReviews(current => [...current, ...page.filter(item => !current.some(existing => existing.query_id === item.query_id))])
      setPendingReviewsOffset(offset => offset + page.length)
      setPendingReviewsHasMore(page.length === 50)
    } catch (e) { setError(humanError(e)) } finally { setLoadingMoreReviews(false) }
  }
  const loadOlderMessages = async () => {
    if (!activeSession || busy || !messagesHasMore) return
    setBusy(true)
    setLoadingOlderMessages(true)
    try {
      const previousScrollHeight = messageAreaRef.current?.scrollHeight ?? 0
      const savedMessageCount = messages.filter(message => !message.query_id.startsWith('failed-')).length
      const history = await api<QueryRow[]>(`/queries?session_id=${encodeURIComponent(activeSession)}&limit=20&offset=${savedMessageCount}`)
      const details = await Promise.all(history.map(row => api<QueryRow>(`/queries/${row.query_id}`).catch(() => row)))
      const olderMessages = details.reverse().map(row => ({ ...row, answer_status: historyAnswerStatus(row.status, row.response_kind, row.human_handoff), citations: row.sources }))
      setMessages(current => [...olderMessages, ...current])
      setMessagesHasMore(history.length === 20)
      requestAnimationFrame(() => {
        const messageArea = messageAreaRef.current
        if (messageArea) messageArea.scrollTop += messageArea.scrollHeight - previousScrollHeight
      })
    } catch (e) { setError(humanError(e)) } finally { setLoadingOlderMessages(false); setBusy(false) }
  }
  const sendPrompt = async (event: FormEvent) => {
    event.preventDefault()
    const submittedQuery = prompt.trim()
    if (!submittedQuery || busy) return
    setPrompt('')
    followProgress.current = true
    setQueryStages([])
    setQueryToolOptions([])
    setPendingPrompt(submittedQuery)
    setPage('conversations')
    setBusy(true); setError('')
    let requestSessionId = activeSession || 'unavailable'
    try {
      let sessionId = activeSession
      if (!sessionId) { const session = await api<SessionRow>('/sessions', { method: 'POST', body: '{}' }); sessionId = session.session_id; requestSessionId = sessionId; setSessions(current => [session, ...current]); setSessionsOffset(offset => offset + 1); setActiveSession(sessionId) }
      const result = await api<Answer>(
        '/query/stream',
        { method: 'POST', body: JSON.stringify({ query: submittedQuery, session_id: sessionId, document_ids: selectedDocumentIds }) },
        response => readQueryProgress<Answer>(response, stage => {
          setQueryStages(current => current.at(-1) === stage ? current : [...current, stage])
        }, setQueryToolOptions),
      )
      const isHandoff = result?.answer_status === 'pending_human_review' || result?.answer_status === 'handoff_notification_failed'
      if (!result || typeof result !== 'object' || (!isHandoff && (typeof result.answer !== 'string' || !result.answer.trim()))) {
        throw new Error('The service did not return an answer. Please try again.')
      }
      setMessages(current => [...current, { ...result, answer_status: result.answer_status || 'ready' }]); setPendingPrompt(null); await refresh()
    } catch (e) {
      const message = humanError(e)
      setMessages(current => [...current, {
        query_id: `failed-${Date.now()}`,
        session_id: requestSessionId,
        query: submittedQuery,
        answer_status: 'failed',
        failure_message: message,
      }])
      setPendingPrompt(null)
      setError(message)
    } finally { setBusy(false) }
  }
  const loadConversation = async (sessionId: string) => {
    if (busy) return
    setBusy(true)
    setLoadingConversation(true)
    setActiveSession(sessionId)
    setPage('conversations')
    setError('')
    setMessages([])
    setMessagesHasMore(false)
    setPendingPrompt(null)
    try {
      const history = await api<QueryRow[]>(`/queries?session_id=${encodeURIComponent(sessionId)}&limit=20&offset=0`)
      const details = await Promise.all(history.map(row => api<QueryRow>(`/queries/${row.query_id}`).catch(() => row)))
      setMessages(details.reverse().map(row => ({
        ...row,
        answer_status: historyAnswerStatus(row.status, row.response_kind, row.human_handoff),
        citations: row.sources,
      })))
      setMessagesHasMore(history.length === 20)
    } catch (e) {
      setError(humanError(e))
    } finally {
      setLoadingConversation(false)
      setBusy(false)
    }
  }
  const openReview = async (queryId: string) => {
    setError('')
    try { setReviewContext(await api<ReviewContext>('/queries/' + queryId + '/evaluation-review')) }
    catch (e) { setError(humanError(e)) }
  }
  const saveReview = async (event: FormEvent) => {
    event.preventDefault()
    if (!reviewContext) return
    setBusy(true); setError('')
    try {
      await api(`/queries/${reviewContext.query_id}/evaluation-review`, { method: 'POST', body: JSON.stringify({ relevance: Number(reviewRelevance), faithfulness: Number(reviewFaithfulness), context_precision: Number(reviewContextPrecision), evaluator_correct: reviewEvaluatorCorrect === 'true', comments: reviewComments || null }) })
      setNotice('Your review has been saved. Thank you for helping monitor answer quality.')
      setReviewContext(null)
      setPendingReviews(current => current.filter(item => item.query_id !== reviewContext.query_id))
      const next = await api<Record<string, unknown>>('/evaluation/calibration'); setCalibration(next)
    } catch (e) { setError(humanError(e)) } finally { setBusy(false) }
  }
  const upload = async (file?: File) => {
    if (!file) return
    if (file.size === 0) { setError('This file is empty. Choose a file that contains content.'); return }
    if (file.size > 200 * 1024 * 1024) { setError('This file is larger than the 200 MB upload limit.'); return }
    setBusy(true); setError(''); setNotice('')
    setUploadStatus({ filename: file.name, phase: 'preparing', progress: 0 })
    try {
      const accessToken = await token()
      const result = await new Promise<{ filename: string; duplicate: boolean; chunks_created: number }>((resolve, reject) => {
        const request = new XMLHttpRequest()
        const form = new FormData()
        form.append('file', file)
        request.open('POST', `${API}/upload`)
        request.setRequestHeader('Authorization', `Bearer ${accessToken}`)
        request.upload.onprogress = event => {
          if (!event.lengthComputable) return
          setUploadStatus({ filename: file.name, phase: 'uploading', progress: Math.round(event.loaded / event.total * 100) })
        }
        request.upload.onload = () => setUploadStatus({ filename: file.name, phase: 'processing', progress: 100 })
        request.onload = () => {
          let data: { filename?: string; duplicate?: boolean; chunks_created?: number; detail?: string } = {}
          try { data = JSON.parse(request.responseText) } catch { /* use a friendly fallback below */ }
          if (request.status >= 200 && request.status < 300) {
            resolve({ filename: data.filename || file.name, duplicate: Boolean(data.duplicate), chunks_created: data.chunks_created || 0 })
          } else {
            const messages: Record<number, string> = { 401: 'Your session has expired. Please sign in again.', 403: 'You don’t have access to upload documents.', 413: 'This file is larger than the upload limit.', 502: 'We couldn’t process this file right now. Please try again shortly.' }
            reject(new Error(data.detail && [400, 409, 422].includes(request.status) ? data.detail : messages[request.status] || 'We couldn’t upload this file. Please try again.'))
          }
        }
        request.onerror = () => reject(new Error('We couldn’t reach the service. Check your connection and try again.'))
        request.onabort = () => reject(new Error('The upload was interrupted. Please try again.'))
        request.send(form)
      })
      setNotice(result.duplicate ? `${result.filename} is already in your knowledge library.` : `${result.filename} is ready to use. ${result.chunks_created} searchable sections created.`)
      await refresh()
    } catch (e) { setError(humanError(e)) } finally { setBusy(false); setUploadStatus(null) }
  }
  const openDocument = async (doc: DocumentRow) => {
    try { const accessToken = await token(); const response = await fetch(`${API}/documents/${doc.document_id}/content`, { headers: { Authorization: `Bearer ${accessToken}` } }); if (!response.ok) throw new Error('We couldn’t open this file.'); const blob = await response.blob(); const url = URL.createObjectURL(blob); window.open(url, '_blank', 'noopener,noreferrer'); window.setTimeout(() => URL.revokeObjectURL(url), 60000) }
    catch (e) { setError(humanError(e)) }
  }
  const filteredDocs = useMemo(() => documents.filter(doc => doc.filename.toLowerCase().includes(search.toLowerCase())), [documents, search])
  const documentsPerPage = 10
  const documentsPageCount = Math.max(1, Math.ceil(filteredDocs.length / documentsPerPage))
  const pagedDocuments = filteredDocs.slice(documentsPage * documentsPerPage, (documentsPage + 1) * documentsPerPage)
  const sessionsPerPage = 20
  const visibleConversationSessions = role === 'admin'
    ? sessions.slice(conversationSessionsPage * sessionsPerPage, (conversationSessionsPage + 1) * sessionsPerPage)
    : sessions
  const conversationSessionsPageCount = Math.max(1, Math.ceil(sessions.length / sessionsPerPage))
  const adminUsersPerPage = 10
  const adminUsersPageCount = Math.max(1, Math.ceil(adminUsers.length / adminUsersPerPage))
  const pagedAdminUsers = adminUsers.slice(adminUsersPage * adminUsersPerPage, (adminUsersPage + 1) * adminUsersPerPage)
  const displayName = user?.name || user?.email?.split('@')[0] || 'there'

  if (isLoading) return <div className="auth-loading"><span className="brand-mark">M</span><p>Preparing your workspace…</p></div>
  if (!isAuthenticated) return <main className="welcome"><div className="welcome-card"><div className="brand"><span className="brand-mark">M</span><span>MarketLens</span></div><div className="welcome-art"><div className="art-orbit orbit-one"/><div className="art-orbit orbit-two"/><div className="art-core"><span>ML</span></div><div className="art-node node-one">↗</div><div className="art-node node-two">◎</div><div className="art-node node-three">✳</div></div><p className="eyebrow">MARKET AND COMPETITOR ANALYSIS</p><h1>Make your next<br/>move with <em>confidence.</em></h1><p className="welcome-copy">Bring your research together. Ask better questions. Find the signal in every source.</p><button className="button primary welcome-button" onClick={() => void loginWithRedirect()}>Sign in to your workspace <span>→</span></button><p className="secure-note"><Icon name="shield"/> Secure access powered by Auth0</p></div><div className="welcome-side"><div><p className="eyebrow">YOUR RESEARCH, IN CONTEXT</p><h2>From scattered information to clear decisions.</h2><p>Upload your market knowledge and get grounded answers that show their sources.</p><div className="side-points"><span><b>01</b> Bring your documents together</span><span><b>02</b> Ask questions in plain language</span><span><b>03</b> Trace every answer to its source</span></div></div><span className="side-footer">A thoughtful space for sharper decisions.</span></div></main>

  return <div className={`app-shell ${sidebarCollapsed ? 'sidebar-collapsed' : ''} ${menuOpen ? 'menu-open' : ''}`}><button className="mobile-scrim" aria-label="Close navigation" onClick={() => setMenuOpen(false)}/><aside className="sidebar"><a className="brand" href={role === 'admin' ? '#reviews' : '#overview'} onClick={e => { e.preventDefault(); setPage(role === 'admin' ? 'reviews' : 'overview') }}><span className="brand-mark">M</span><span>MarketLens</span></a><div className="workspace-label">{role === 'admin' ? 'ADMINISTRATION' : 'WORKSPACE'}</div><nav className="nav-list" aria-label="Main navigation">{(role === 'admin' ? [['reviews','shield','Quality & reviews'],['profile','user','My profile']] : [['overview','grid','Overview'],['knowledge','book','Knowledge library'],['conversations','chat','Conversations'],['profile','user','My profile']]) .map(([key,icon,label]) => <button key={key} className={`nav-item ${page === key ? 'active' : ''}`} onClick={() => { setPage(key as Page); setMenuOpen(false) }}><Icon name={icon}/><span className="nav-label-desktop">{label}</span><span className="nav-label-mobile">{key === 'knowledge' ? 'Sources' : key === 'conversations' ? 'Chats' : key === 'profile' ? 'Profile' : key === 'reviews' ? 'Review' : label}</span>{key === 'knowledge' && <span className="nav-count">{documents.length}</span>}</button>)}</nav><div className="sidebar-bottom"><div className="help-card"><span className="help-icon">✳</span><p>Need a hand?</p><span>Your answers are grounded in your sources.</span></div><button className="account-mini" onClick={() => setPage('profile')}><span className="avatar">{displayName.slice(0,1).toUpperCase()}</span><span className="account-text"><b>{displayName}</b><small>{role === 'admin' ? 'Administrator' : 'Researcher'}</small></span><span className="dots">···</span></button></div></aside>
    <main className="main-area"><header className="topbar"><div className="topbar-leading"><button className="menu-toggle" aria-label="Toggle navigation" aria-expanded={menuOpen} onClick={() => { if (window.matchMedia('(max-width: 900px)').matches) setMenuOpen(value => !value); else setSidebarCollapsed(value => !value) }}><span/><span/><span/></button><div className="breadcrumbs">Workspace <span>/</span> <b>{page === 'overview' ? 'Overview' : page === 'knowledge' ? 'Knowledge library' : page === 'conversations' ? 'Conversations' : page === 'profile' ? 'My profile' : 'Quality & reviews'}</b></div></div><div className="top-actions"><span className="status-dot"/> <span className="system-status">All systems operational</span><span className="top-divider"/><button className="top-avatar" onClick={() => setPage('profile')}>{displayName.slice(0,1).toUpperCase()}</button><button className="icon-button" aria-label="Sign out" title="Sign out" onClick={() => logout({ logoutParams: { returnTo: appUrl } })}><Icon name="logout"/></button></div></header><section className="content">
      {uploadStatus && <div className="upload-status" role="status" aria-live="polite"><span className={`upload-status-symbol ${uploadStatus.phase === 'processing' ? 'processing' : ''}`}>{uploadStatus.phase === 'processing' ? '✳' : <Icon name="upload"/>}</span><div className="upload-status-content"><div className="upload-status-heading"><b>{uploadStatus.phase === 'preparing' ? 'Preparing your upload' : uploadStatus.phase === 'uploading' ? 'Uploading your document' : 'Getting your document ready'}</b><span>{uploadStatus.filename}</span></div>{uploadStatus.phase === 'uploading' ? <div className="upload-progress-track"><span style={{ width: `${uploadStatus.progress}%` }}/></div> : <div className="upload-progress-track indeterminate"><span/></div>}<small>{uploadStatus.phase === 'preparing' ? 'Connecting securely…' : uploadStatus.phase === 'uploading' ? `${uploadStatus.progress}% uploaded` : 'Upload sent. Checking the file and preparing searchable content…'}</small></div></div>}
      {loadingData && <div className="workspace-loading" role="status"><span className="loading-spinner"/>Loading your workspace and recent research…</div>}{error && <div className="alert error-alert" role="alert"><span>!</span><div><b>We hit a small snag</b><p>{error}</p></div><button aria-label="Dismiss" onClick={() => setError('')}>×</button></div>}{notice && <div className="alert success-alert" role="status"><span>✓</span><p>{notice}</p><button aria-label="Dismiss" onClick={() => setNotice('')}>×</button></div>}
      {page === 'overview' && <><div className="page-heading"><div><p className="eyebrow">YOUR RESEARCH SPACE</p><h1>Good {new Date().getHours() < 12 ? 'morning' : new Date().getHours() < 18 ? 'afternoon' : 'evening'}, {displayName.split(' ')[0]} <span className="wave">✳</span></h1><p className="subheading">A clear view of what you know and what you’re exploring.</p></div><button className="button primary" onClick={() => void startChat()} disabled={busy}><Icon name="plus"/> Start a conversation</button></div><section className="overview-ask"><div className="overview-ask-heading"><span className="ask-overline">START WITH A QUESTION</span><h2>What would you like to understand?</h2><p>Ask about your market, competitors, or the research in your library. Answers include their sources.</p></div><form onSubmit={e => void sendPrompt(e)} className="overview-composer"><textarea aria-label="Ask a research question" placeholder="For example, what changed in the market this quarter?" value={prompt} onChange={e => setPrompt(e.target.value)} rows={2} maxLength={4000}/><DocumentScopeSelector documents={documents} selected={selectedDocumentIds} onChange={setSelectedDocumentIds}/><div className="overview-composer-footer"><span>Use plain language · answers grounded in your sources</span><button className="button primary" disabled={busy || !prompt.trim()}>{busy ? "Thinking…" : "Ask MarketLens →"}</button></div></form><div className="quick-prompts"><span>Try asking</span><button type="button" onClick={() => setPrompt("What are the most important market trends in my research?")}>Key market trends</button><button type="button" onClick={() => setPrompt("Compare the competitors in my sources")}>Compare competitors</button><button type="button" onClick={() => setPrompt("Summarize the latest findings in my research")}>Summarize my findings</button></div></section><div className="stat-grid"><div className="stat-card"><div className="stat-head"><span>Knowledge sources</span><span className="stat-icon lilac"><Icon name="book"/></span></div><strong>{documents.length}</strong><small><i className="tiny-dot green-dot"/> {documents.filter(d => d.status === 'processed').length} ready to explore</small></div><div className="stat-card"><div className="stat-head"><span>Conversations</span><span className="stat-icon peach"><Icon name="chat"/></span></div><strong>{sessions.length}</strong><small>Research threads saved</small></div><div className="stat-card"><div className="stat-head"><span>Questions explored</span><span className="stat-icon blue"><Icon name="search"/></span></div><strong>{queries.length}</strong><small>Across your conversations</small></div></div><div className="dashboard-grid"><section className="panel activity-panel"><div className="panel-heading"><div><h2>Recent conversations</h2><p>Pick up where your research left off.</p></div><button className="text-link" disabled={busy} onClick={() => activeSession ? setPage('conversations') : void startChat()}>View all <span>→</span></button></div>{sessions.length ? <div className="conversation-list">{sessions.slice(0,5).map((session,i) => { return <button className="conversation-row" key={session.session_id} onClick={() => void loadConversation(session.session_id)} disabled={busy}><span className={`conversation-symbol tone-${i%4}`}><Icon name="chat"/></span><span className="row-main"><b>{session.question_preview || 'New conversation'}</b><small>Updated {friendlyDate(session.last_activity_at)}</small></span><span className="row-arrow">↗</span></button> })}</div> : <div className="empty-state"><span className="empty-icon"><Icon name="chat"/></span><b>Your next insight starts with a question.</b><span>Start a conversation with your research sources.</span><button className="button secondary" onClick={() => void startChat()}>Start a conversation</button></div>}</section><section className="panel sources-panel"><div className="panel-heading"><div><h2>Your knowledge library</h2><p>The sources behind your answers.</p></div><button className="text-link" onClick={() => setPage('knowledge')}>Browse <span>→</span></button></div>{documents.length ? <div className="source-list">{documents.slice(0,4).map(doc => <button className="source-row" key={doc.document_id} onClick={() => void openDocument(doc)}><span className="file-icon">{doc.filename.split('.').pop()?.slice(0,4).toUpperCase()}</span><span className="row-main"><b>{doc.filename}</b><small>{fileSize(doc.size_bytes)} · {friendlyDate(doc.created_at)}</small></span><span className={`pill ${doc.status}`}>{doc.status === 'processed' ? 'Ready' : doc.status === 'processing' ? 'Processing' : 'Needs attention'}</span></button>)}</div> : <div className="empty-state compact"><span className="empty-icon"><Icon name="book"/></span><b>Your library is ready for its first source.</b><span>Add a report, presentation, or spreadsheet.</span><button className="button secondary" onClick={() => setPage('knowledge')}>Add a source</button></div>}</section></div>{loadingData && <div className="loading-line">Refreshing your workspace…</div>}</>}
      {page === 'knowledge' && <><div className="page-heading"><div><p className="eyebrow">YOUR SOURCES</p><h1>Knowledge library</h1><p className="subheading">A trusted home for the information behind your decisions.</p></div></div><div className="upload-callout"><div className="upload-visual"><Icon name="upload"/></div><div><b>Bring your research into focus.</b><p>Upload PDF, Word, text, or Excel files up to 200 MB. We’ll make them searchable for your conversations.</p></div><label className="button secondary">Choose a file<input type="file" accept=".pdf,.docx,.txt,.xlsx" onChange={e => { void upload(e.target.files?.[0]); e.currentTarget.value = '' }} disabled={busy}/></label></div><section className="panel library-panel"><div className="panel-heading library-heading"><div><h2>All sources <span className="subtle-count">{documents.length}</span></h2><p>Only you can access files in your library.</p></div><div className="search-box"><Icon name="search"/><input aria-label="Search sources" placeholder="Find a source…" value={search} onChange={e => { setSearch(e.target.value); setDocumentsPage(0) }}/></div></div>{filteredDocs.length ? <><div className="table-wrap"><table><thead><tr><th>NAME</th><th>STATUS</th><th>SIZE</th><th>ADDED</th><th></th></tr></thead><tbody>{pagedDocuments.map(doc => <tr key={doc.document_id}><td><button className="file-cell" onClick={() => void openDocument(doc)}><span className="file-icon">{doc.filename.split('.').pop()?.slice(0,4).toUpperCase()}</span><span><b>{doc.filename}</b><small>{doc.chunks_created} searchable sections</small></span></button></td><td><span className={`pill ${doc.status}`}>{doc.status === 'processed' ? 'Ready' : doc.status === 'processing' ? 'Processing' : 'Needs attention'}</span></td><td>{fileSize(doc.size_bytes)}</td><td>{friendlyDate(doc.created_at)}</td><td><button className="row-arrow" aria-label={`Open ${doc.filename}`} onClick={() => void openDocument(doc)}>↗</button></td></tr>)}</tbody></table></div><PaginationControls page={documentsPage} pageCount={documentsPageCount} onPageChange={setDocumentsPage} label="Knowledge library pages"/></> : <div className="empty-state"><span className="empty-icon"><Icon name="book"/></span><b>{search ? 'No sources match that search.' : 'Your knowledge library is empty.'}</b><span>{search ? 'Try a different name.' : 'Upload your first document to get started.'}</span></div>}</section></>}
      {page === 'conversations' && <><div className="page-heading"><div><p className="eyebrow">THINK WITH YOUR SOURCES</p><h1>Conversations</h1><p className="subheading">Ask a question. Get a clear answer with its sources.</p></div><button className="button primary" onClick={() => void startChat()} disabled={busy}><Icon name="plus"/> New conversation</button></div><div className="chat-layout"><section className="panel chat-panel"><div className="chat-top"><div><span className="chat-status"><i className="tiny-dot green-dot"/> Grounded in your knowledge</span><h2>{sessions.find(s => s.session_id === activeSession) ? `Research conversation` : 'A new line of inquiry'}</h2></div></div><div className="message-area" ref={messageAreaRef} onScroll={event => { const area = event.currentTarget; followProgress.current = area.scrollHeight - area.scrollTop - area.clientHeight < 40 }} aria-busy={loadingConversation || loadingOlderMessages}>{loadingConversation ? <div className="workspace-loading" role="status"><span className="loading-spinner"/>Loading conversation?</div> : messages.length || pendingPrompt ? <>{messagesHasMore && <div className="load-more-control"><button className="button secondary" type="button" onClick={() => void loadOlderMessages()} disabled={busy}>{loadingOlderMessages ? <><span className="loading-spinner"/>Loading older messages?</> : 'Load older messages'}</button></div>}{messages.map((message,i) => <div className="message-pair" key={`${message.query_id}-${i}`}><div className="user-message"><span className="avatar small-avatar">{displayName.slice(0,1).toUpperCase()}</span><div><span className="message-author">You</span><p>{message.query}</p></div></div><div className="assistant-message"><span className="assistant-mark">M</span><div className="answer-body"><span className="message-author">MarketLens <span className="grounded-tag">SOURCE-GROUNDED</span></span><AnswerState message={message}/>{i === messages.length - 1 && message.session_memory_limit && <div className="handoff-note memory-notice" role="status"><b>Conversation memory limit</b><p>Conversation memory keeps summaries of the latest {message.session_memory_limit} {message.session_memory_limit === 1 ? 'answered question' : 'answered questions'}. If you keep chatting here, each new summary replaces the oldest one. Your full chat history stays visible. Start a new conversation for a fresh topic, or restate older details here if you still need them.</p><button className="button secondary" type="button" onClick={() => void startChat()} disabled={busy}>New conversation</button></div>}{message.answer_status === 'ready' && message.answer && message.citations?.length ? <SourceList citations={message.citations}/> : null}</div></div></div>)}</> : <div className="chat-welcome"><div className="chat-welcome-icon">✳</div><h3>What would you like to understand?</h3><p>Ask about your market, competitors, or the research in your library.</p><div className="suggestion-list">{['What are the biggest market trends in my research?', 'Compare the competitors mentioned in my sources', 'Summarize the most important findings'].map(question => <button key={question} onClick={() => setPrompt(question)}>{question}<span>↗</span></button>)}</div></div>}{pendingPrompt && <div className="message-pair pending-message"><div className="user-message"><span className="avatar small-avatar">{displayName.slice(0,1).toUpperCase()}</span><div><span className="message-author">You</span><p>{pendingPrompt}</p></div></div><div className="assistant-message"><span className="assistant-mark">M</span><div className="answer-body"><span className="message-author">MarketLens</span><QueryProgress stages={queryStages} toolOptions={queryToolOptions}/></div></div></div>}</div><form className="composer" onSubmit={e => void sendPrompt(e)}><textarea aria-label="Ask a question" placeholder="Ask a question about your research…" value={prompt} onChange={e => setPrompt(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); e.currentTarget.form?.requestSubmit() } }} rows={2} maxLength={4000}/><DocumentScopeSelector documents={documents} selected={selectedDocumentIds} onChange={setSelectedDocumentIds}/><div className="composer-footer"><span>Answers include links to supporting sources.</span><button className="button primary send-button" type="submit" disabled={busy || !prompt.trim()}>{busy ? 'Thinking…' : 'Ask MarketLens'} <span>↑</span></button></div></form></section><aside className="panel chat-history"><div className="panel-heading"><div><h2>Your conversations</h2><p>Private to your account</p></div></div>{sessions.length ? <>{visibleConversationSessions.map((s,i) => <button className={`history-item ${activeSession === s.session_id ? 'selected' : ''}`} key={s.session_id} onClick={() => void loadConversation(s.session_id)} disabled={busy}><span className={`conversation-symbol tone-${i%4}`}><Icon name="chat"/></span><span><b>{s.question_preview || 'New conversation'}</b><small>{friendlyDate(s.last_activity_at)}</small></span></button>)}</> : loadingData ? <div className="workspace-loading" role="status"><span className="loading-spinner"/>Loading conversations?</div> : <p className="history-empty">Your saved conversations will appear here.</p>}{role === 'admin' ? <PaginationControls page={conversationSessionsPage} pageCount={conversationSessionsPageCount} onPageChange={setConversationSessionsPage} label="Conversation pages"/> : sessionsHasMore ? <div className="load-more-control"><button className="button secondary" type="button" onClick={() => void loadMoreSessions()} disabled={loadingMoreSessions}>{loadingMoreSessions ? <><span className="loading-spinner"/>Loading conversations?</> : 'Load more conversations'}</button></div> : null}</aside></div></>}
      {page === 'profile' && <><div className="page-heading"><div><p className="eyebrow">ACCOUNT</p><h1>Your profile</h1><p className="subheading">Your account details and personal workspace.</p></div></div><section className="panel profile-panel"><div className="profile-hero"><span className="profile-avatar">{displayName.slice(0,1).toUpperCase()}</span><div><h2>{displayName}</h2><p>{user?.email}</p><span className="role-badge"><Icon name={role === 'admin' ? 'shield' : 'user'}/>{role === 'admin' ? 'Administrator' : 'Researcher'}</span></div></div><div className="profile-details"><div><span>Full name</span><b>{user?.name || 'Not provided'}</b></div><div><span>Email address</span><b>{user?.email || 'Not provided'}</b></div><div><span>Workspace access</span><b>{role === 'admin' ? 'Administrator access' : 'Personal research workspace'}</b></div><div><span>Account security</span><b><i className="tiny-dot green-dot"/> Signed in securely with Auth0</b></div></div><div className="profile-note"><Icon name="shield"/><span>Your documents and conversations are tied to your account. Only you can access your personal research.</span></div><button className="button secondary signout-button" onClick={() => logout({ logoutParams: { returnTo: appUrl } })}><Icon name="logout"/> Sign out of your account</button></section></>}
      {page === 'reviews' && role === 'admin' && <><div className="page-heading"><div><p className="eyebrow">ADMIN WORKSPACE</p><h1>Quality & reviews</h1><p className="subheading">Understand how answer quality checks align with reviewer feedback.</p></div><span className="role-badge admin-role"><Icon name="shield"/> Administrator</span></div><div className="stat-grid admin-stats"><div className="stat-card"><div className="stat-head"><span>Reviewed answers</span><span className="stat-icon lilac"><Icon name="shield"/></span></div><strong>{String(calibration?.reviewed_query_count ?? '—')}</strong><small>Human-reviewed responses</small></div><div className="stat-card"><div className="stat-head"><span>Evaluator version</span><span className="stat-icon peach">✳</span></div><strong className="version-number">{String(calibration?.evaluator_version ?? '—')}</strong><small>Current quality evaluator</small></div><div className="stat-card"><div className="stat-head"><span>Service health</span><span className="stat-icon blue">{serviceHealthy ? '✓' : '!'}</span></div><strong className="health-number">{serviceHealthy === null ? 'Checking…' : serviceHealthy ? 'Operational' : 'Unavailable'}</strong><small><i className={`tiny-dot ${serviceHealthy ? 'green-dot' : ''}`}/> {serviceHealthy ? 'API is responding' : serviceHealthy === null ? 'Checking connection' : 'Check the backend connection'}</small></div></div><section className="panel calibration-panel"><div className="panel-heading"><div><h2>Evaluator calibration</h2><p>Average difference between automated scores and reviewer labels. Lower is closer.</p></div></div>{calibration ? <div className="calibration-grid">{['faithfulness','relevance','context_precision'].map(metric => { const item = calibration[metric] as { sample_count?: number; mean_absolute_error?: number | null } | undefined; return <div className="calibration-card" key={metric}><span>{metric.replaceAll('_',' ')}</span><strong>{item?.mean_absolute_error == null ? 'Not enough reviews yet' : `${(item.mean_absolute_error*100).toFixed(1)}%`}</strong><small>{item?.sample_count || 0} reviewed answers</small></div> })}</div> : <div className="loading-line">Loading review insights…</div>}<div className="review-hint"><span>✳</span><p>Review handed-off answers to monitor quality and evaluator agreement.</p></div></section><section className="panel admin-sessions"><div className="panel-heading"><div><h2>Users &amp; sessions</h2><p>Accounts with recent workspace activity. Expand a user to see their sessions.</p></div><span className="user-count">{adminUsers.length} users</span></div>{adminUsers.length ? <><div className="admin-user-list">{pagedAdminUsers.map(account => <details className="admin-user-card" key={account.userId}><summary><span className="admin-user-avatar">{account.userId.slice(-1).toUpperCase()}</span><span className="admin-user-main"><b>User …{account.userId.slice(-8)}</b><small>Account ID: {account.userId}</small></span><span className="admin-user-meta"><b>{account.sessions.length} {account.sessions.length === 1 ? "session" : "sessions"}</b><small>Last active {friendlyDate(account.lastActivity)}</small></span><span className="expand-indicator">⌄</span></summary><AdminSessionList sessions={account.sessions}/></details>)}</div><PaginationControls page={adminUsersPage} pageCount={adminUsersPageCount} onPageChange={setAdminUsersPage} label="Admin user pages"/></> : <div className="empty-state compact"><span className="empty-icon"><Icon name="user"/></span><b>No user sessions to show yet.</b><span>Sessions will appear here as people use MarketLens.</span></div>}</section><section className="panel admin-sessions pending-review-panel"><div className="panel-heading"><div><h2>Queries awaiting review</h2><p>Human handoffs waiting for administrator inspection.</p></div><span className="user-count">{pendingReviews.length} pending</span></div>{pendingReviews.length ? <><div className="table-wrap"><table><thead><tr><th>QUERY</th><th>USER</th><th>HANDOFF REASON</th><th>NOTIFICATION</th><th>SUBMITTED</th><th></th></tr></thead><tbody>{pendingReviews.map(item => <tr key={item.query_id}><td className="admin-question" title={item.query}>{item.query}</td><td title={item.user_id}>User ...{item.user_id.slice(-8)}</td><td>{item.handoff_reason || 'Quality review required'}</td><td><span className={`pill ${item.notification_status === 'failed' ? 'failed' : 'processing'}`}>{item.notification_status === 'failed' ? 'Notification failed' : 'Notified'}</span></td><td>{friendlyDate(item.created_at)}</td><td><button className="text-link" onClick={() => void openReview(item.query_id)}>Inspect and review</button></td></tr>)}</tbody></table></div>{pendingReviewsHasMore && <div className="load-more-control"><button className="button secondary" type="button" onClick={() => void loadMorePendingReviews()} disabled={loadingMoreReviews}>{loadingMoreReviews ? 'Loading handoffs...' : 'Load more handoffs'}</button></div>}</> : <div className="empty-state compact"><b>No handed-off queries are waiting for review.</b><span>New handoffs will appear here when an answer needs human inspection.</span>{pendingReviewsHasMore && <div className="load-more-control"><button className="button secondary" type="button" onClick={() => void loadMorePendingReviews()} disabled={loadingMoreReviews}>{loadingMoreReviews ? 'Loading handoffs...' : 'Load more handoffs'}</button></div>}</div>}</section>{reviewContext && (
        <ReviewDialog context={reviewContext} busy={busy} error={error} onDismiss={() => setReviewContext(null)}>
          <form onSubmit={e => void saveReview(e)}>
            <label>Answer relevance <select value={reviewRelevance} onChange={e=>setReviewRelevance(e.target.value)}>{[1,.8,.6,.4,.2,0].map(n=><option key={n} value={n}>{Math.round(n*100)}%</option>)}</select></label>
            <label>Support from evidence <select value={reviewFaithfulness} onChange={e=>setReviewFaithfulness(e.target.value)}>{[1,.8,.6,.4,.2,0].map(n=><option key={n} value={n}>{Math.round(n*100)}%</option>)}</select></label>
            <label>Evidence relevance <select value={reviewContextPrecision} onChange={e=>setReviewContextPrecision(e.target.value)}>{[1,.8,.6,.4,.2,0].map(n=><option key={n} value={n}>{Math.round(n*100)}%</option>)}</select></label>
            <label>Was the evaluator correct? <select value={reviewEvaluatorCorrect} onChange={e=>setReviewEvaluatorCorrect(e.target.value)}><option value="true">Yes</option><option value="false">No</option></select></label>
            <label>Notes for the review record<textarea value={reviewComments} onChange={e=>setReviewComments(e.target.value)} maxLength={4000} placeholder="Optional feedback" rows={3}/></label>
            <div className="modal-actions"><button type="button" className="button secondary" disabled={busy} onClick={()=>setReviewContext(null)}>Cancel</button><button className="button primary" disabled={busy}>{busy ? 'Saving…' : 'Save review'}</button></div>
          </form>
        </ReviewDialog>
      )}</>}
    </section></main></div>
}

export default App
