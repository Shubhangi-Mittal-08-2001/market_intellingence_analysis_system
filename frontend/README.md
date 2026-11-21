# MarketLens frontend

React and TypeScript workspace for the Market and Competitive Intelligence API.

## Run locally

1. Install Node dependencies with `npm install`.
2. Configure `frontend/.env` with the Auth0 SPA application and API values. The Vite variables in that file are public browser configuration; never put an Auth0 client secret there.
3. In the Auth0 application, add the frontend origin (for example `http://localhost:5173`) to **Allowed Callback URLs**, **Allowed Logout URLs**, and **Allowed Web Origins**.
4. Set the API audience to match `AUTH0_AUDIENCE` in `backend/.env`.
5. In Auth0, assign each account a role. `admin` and `market_admin` map to administrator access; `user` and `market_user` map to researcher access. Create a **Post Login** Action using `backend/auth0/actions/add_marketlens_role_claim.js`, add it to the Login flow, then deploy it. If you set the Action secret `AUTH0_CUSTOM_NAMESPACE`, use the same value as both `.env` files; the current configured value is `https://stateful-agent.com`.
6. Sign out and back in after deploying the Action. It adds `${AUTH0_CUSTOM_NAMESPACE}/roles` to both tokens: the backend reads the access token, and the frontend uses the ID token to show the correct role-specific navigation.
7. Set `AUTH_ENABLED=True` and `FRONTEND_ORIGINS` in `backend/.env`; the latter is a comma-separated allowlist of frontend origins. Add your deployed frontend origin there before deployment.
8. Start the API from `backend` with `uvicorn main:app --reload`, and start this app with `npm run dev`.

Production builds are created with `npm run build`. Use HTTPS and configure the exact production frontend origin in both Auth0 and the backend CORS allowlist.
