/**
 * Auth0 Post Login Action for MarketLens.
 * Add this Action to the Login flow and assign Auth0 roles named `admin`,
 * `market_admin`, `user`, or `market_user`. The default role is `user` when no
 * administrator role is assigned.
 */
exports.onExecutePostLogin = async (event, api) => {
  const namespace = (
    event.secrets.AUTH0_CUSTOM_NAMESPACE || 'https://stateful-agent.com'
  ).replace(/\/$/, '');

  const assignedRoles = event.authorization?.roles || [];
  const roleNames = assignedRoles.map((role) =>
    String(role).trim().toLowerCase(),
  );
  const roles = roleNames.some((role) =>
    ['admin', 'market_admin'].includes(role),
  )
    ? ['admin']
    : ['user'];
  const claim = `${namespace}/roles`;

  // The API reads the access token; the frontend uses the ID token for nav.
  api.accessToken.setCustomClaim(claim, roles);
  api.idToken.setCustomClaim(claim, roles);
};
