# MarketLens Frontend

MarketLens is a browser workspace for market and competitive intelligence. Researchers can upload source documents, ask questions in chat sessions, and inspect citations. Administrators can review withheld answers, submit evaluation labels, and compare human assessments with automated scores.

- [Backend setup](../backend/README.md) covers the API, database, and provider configuration.
- [Frontend API contract](../backend/project_documents/frontend-api-contract.md) defines endpoints, payloads, and error handling.
- [Architecture](../backend/project_documents/architectures%20diagram.md) describes the frontend, API, and external integrations.

## Technology stack

| Area | Implementation |
| --- | --- |
| UI | React 19 and React DOM |
| Language and build | TypeScript 6, Vite 8, and the Vite React plugin |
| Styling | CSS in `src/index.css` and `src/App.css` |
| Authentication | Auth0 React SDK with audience-scoped API access tokens |
| HTTP | Browser Fetch API for JSON and file reads, XMLHttpRequest for upload progress |
| Code checks | ESLint 10 and the TypeScript compiler |

The [package manifest](package.json) defines the scripts and dependency ranges. The [lockfile](package-lock.json) pins installed versions.

## Local setup

### 1. Install dependencies

Use Node.js 24 and npm. From the repository root, run:

```powershell
cd frontend
npm ci
```

Run the remaining frontend commands from `frontend`.

### 2. Configure Auth0

1. Use an Auth0 Single Page Application for the browser client and an Auth0 API whose identifier matches `AUTH0_AUDIENCE` in the backend.
2. In the SPA settings, add the frontend origin, typically `http://localhost:5173`, to **Allowed Callback URLs**, **Allowed Logout URLs**, and **Allowed Web Origins** for local development.
3. Add the repository's Post Login Action to the tenant's Login flow and deploy it. The action maps `admin` and `market_admin` to administrator access and assigns the researcher role to other accounts.
4. Match the role namespace across the Auth0 Action secret `AUTH0_CUSTOM_NAMESPACE`, the backend setting `AUTH0_CUSTOM_NAMESPACE`, and the frontend setting `VITE_AUTH0_CUSTOM_NAMESPACE`. The default is `https://stateful-agent.com`.
5. Sign out and back in after changing roles or the Action. The Action adds the role claim to both the ID and access tokens. The frontend uses it to select the workspace, and the backend uses it to authorize API requests.

The frontend requests `openid profile email`, enables refresh tokens in the SDK, and uses in-memory token caching. [Auth0 entry point](src/main.tsx) · [Post Login Action](../backend/auth0/actions/add_marketlens_role_claim.js)

### 3. Set frontend environment variables

Review the checked-in `frontend/.env`. Use `frontend/.env.local` for machine-specific overrides. The frontend ignores `*.local` files.

```dotenv
VITE_AUTH0_DOMAIN=your-tenant.auth0.com
VITE_AUTH0_CLIENT_ID=your-spa-client-id
VITE_AUTH0_AUDIENCE=your-api-identifier
VITE_AUTH0_CUSTOM_NAMESPACE=https://stateful-agent.com
VITE_API_URL=http://localhost:8000
```

| Variable | Required | Purpose |
| --- | --- | --- |
| `VITE_AUTH0_DOMAIN` | Yes | Auth0 tenant domain. |
| `VITE_AUTH0_CLIENT_ID` | Yes | Auth0 SPA application client ID. |
| `VITE_AUTH0_AUDIENCE` | Yes | API identifier used to obtain an access token. |
| `VITE_AUTH0_CUSTOM_NAMESPACE` | No | Base URL for the `/roles` claim. Defaults to `https://stateful-agent.com`. |
| `VITE_API_URL` | No | Backend base URL. Defaults to `http://localhost:8000`. |

Vite exposes `VITE_*` variables to the browser. Keep client secrets, backend provider keys, and database credentials in backend configuration. Restart Vite after editing environment files. Rebuild the production bundle when changing its environment values.

### 4. Start both services

In the backend environment, set `AUTH_ENABLED=true`, configure the matching Auth0 domain and audience, and add the browser origin to `FRONTEND_ORIGINS`. Start the API using the [backend setup guide](../backend/README.md). The health route at `http://localhost:8000/health` confirms that the API responds.

In a separate terminal, run:

```powershell
npm run dev
```

Open the URL printed by Vite and sign in. If Vite selects a different port, add that exact origin to the Auth0 URL settings and backend CORS allowlist.

## GitHub Pages deployment

Set the repository's GitHub Actions variable `VITE_API_URL` to the deployed HTTPS backend base URL. The Pages workflow uses it at build time.

In Auth0, add the full Pages URL, including the repository path and trailing slash, to **Allowed Callback URLs** and **Allowed Logout URLs**. Add the Pages origin to **Allowed Web Origins** and the deployed backend's `FRONTEND_ORIGINS`.

## Workspace behavior

| Workspace | Available actions |
| --- | --- |
| Researcher | View the overview, upload or open source files in the knowledge library, select documents for a query, create or reopen conversations, and inspect answer citations. |
| Administrator | View the quality and reviews dashboard, inspect pending handoffs with stored drafts and evidence, submit review labels, view calibration metrics, and browse user sessions. |
| Profile | View account and workspace role details and sign out. |

The conversation view can create a session when a question is submitted without an active session. It sends the session ID and selected document IDs to `POST /query/stream`, renders the live query path as milestones arrive, and displays the final answer or handoff status. Query history is loaded separately when a conversation is opened.

Uploads show browser transfer progress followed by a processing state while the API finishes ingestion. The browser rejects empty files and files larger than 200 MiB. The API applies its own configured extension and size limits. Original files are fetched with a bearer token and opened from a browser Blob URL.

A pending review or failed handoff notification is displayed as a query outcome. Withheld drafts are available through the administrator review flow. The health indicator shows API responsiveness. [Workspace implementation](src/App.tsx) · [API contract](../backend/project_documents/frontend-api-contract.md)

## Code layout

| Path | Responsibility |
| --- | --- |
| `index.html` | Browser entry document and React mount element |
| `src/main.tsx` | React bootstrap, Auth0 provider, configuration screen, and render error boundary |
| `src/App.tsx` | Workspace state, navigation, API calls, uploads, conversations, and review UI |
| `src/index.css` and `src/App.css` | Global styles and workspace layouts |
| `public/` and `src/assets/` | Static assets |
| `vite.config.ts` | Vite configuration and React plugin |
| `tsconfig*.json` and `eslint.config.js` | TypeScript and lint configuration |

## Development checks and build

| Command | Purpose |
| --- | --- |
| `npm run dev` | Start Vite for local development. |
| `npm run lint` | Check the frontend with ESLint. |
| `npm run build` | Run the TypeScript build checks and generate the production bundle in `dist/`. |
| `npm run preview` | Serve an existing production build locally for inspection. Run the build first. |

For a manual smoke test, sign in as a researcher, upload a small supported document, and ask a question using a chat session. Confirm that the result and any citations load after reopening the conversation. With an administrator account and a pending handoff, open the review context and verify that labels can be saved.

## Deployment configuration

Build the frontend with the intended `VITE_*` values, then serve `dist/` on the chosen static host. For an HTTPS deployment, use an HTTPS API URL so the browser can load the API. Register the exact frontend origin in Auth0 and the backend's `FRONTEND_ORIGINS`. Keep the API audience and role namespace consistent between environments.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| The sign-in setup screen appears | Confirm all three required Auth0 frontend settings are present. Restart Vite or rebuild after editing them. |
| Auth0 rejects a callback or logout | Verify that the browser origin, including scheme and port, is registered for callback, logout, and web origins. |
| The UI shows the wrong workspace | Check Auth0 role assignment, the deployed Login Action, and the claim namespace. Sign out and sign back in to obtain updated tokens. |
| The API returns 401 or 403 | Verify the token audience and backend Auth0 settings. Review endpoints also require the administrator role. |
| Requests fail in the browser | Verify `VITE_API_URL`, API availability, the exact CORS origin, and HTTPS settings. |
| An upload remains in processing or fails after transfer | Check the backend response and ingestion logs. Browser transfer completion precedes server-side parsing and indexing. |
| A query returns a temporary-unavailability message or handoff status | Check the API response's `answer_status`. The [API contract](../backend/project_documents/frontend-api-contract.md) explains the possible payloads, and the [backend guide](../backend/README.md) covers provider and SMTP troubleshooting. |
