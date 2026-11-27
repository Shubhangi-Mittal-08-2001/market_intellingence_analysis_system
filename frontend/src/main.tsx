import { Component, StrictMode, type ErrorInfo, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { Auth0Provider } from '@auth0/auth0-react'
import './index.css'
import App from './App.tsx'
import { appUrl } from './appUrl'

const domain = import.meta.env.VITE_AUTH0_DOMAIN
const clientId = import.meta.env.VITE_AUTH0_CLIENT_ID
const audience = import.meta.env.VITE_AUTH0_AUDIENCE

class AppErrorBoundary extends Component<{ children: ReactNode }, { hasError: boolean }> {
  state = { hasError: false }

  static getDerivedStateFromError() {
    return { hasError: true }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('MarketLens could not render the signed-in workspace.', error, info.componentStack)
  }

  render() {
    if (this.state.hasError) {
      return (
        <main role="alert" style={{ minHeight: '100vh', display: 'grid', placeContent: 'center', padding: 24, background: '#f7f7f2', color: '#253632', fontFamily: 'system-ui, sans-serif' }}>
          <section style={{ maxWidth: 460, padding: 28, border: '1px solid #e4e9e2', borderRadius: 16, background: '#fff' }}>
            <p style={{ margin: '0 0 8px', color: '#1d6659', fontSize: 12, fontWeight: 700, letterSpacing: 1 }}>MARKETLENS</p>
            <h1 style={{ margin: '0 0 10px', fontSize: 23 }}>We couldn’t open your workspace</h1>
            <p style={{ margin: '0 0 20px', color: '#66736b', lineHeight: 1.6 }}>Your sign-in succeeded, but something interrupted the page. Reload to try again. If it continues, open your browser console and share the MarketLens error with support.</p>
            <button onClick={() => window.location.reload()} style={{ padding: '10px 15px', border: 0, borderRadius: 8, background: '#1d6659', color: '#fff', font: 'inherit', fontWeight: 600, cursor: 'pointer' }}>Reload workspace</button>
          </section>
        </main>
      )
    }
    return this.props.children
  }
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <AppErrorBoundary>
      {domain && clientId && audience ? (
        <Auth0Provider
          domain={domain}
          clientId={clientId}
          authorizationParams={{
            redirect_uri: appUrl,
            audience,
            scope: 'openid profile email',
          }}
          cacheLocation="memory"
          useRefreshTokens
        >
          <App />
        </Auth0Provider>
      ) : (
        <div style={{ margin: '15vh auto', maxWidth: 520, padding: 28, fontFamily: 'sans-serif', color: '#414354' }}>
          <h1>Finish setting up sign-in</h1>
          <p>Add the Auth0 settings to <code>frontend/.env</code>, then restart the frontend.</p>
        </div>
      )}
    </AppErrorBoundary>
  </StrictMode>,
)
