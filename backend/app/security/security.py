# security.py
import asyncio
import os
import time
import logging
import requests
from typing import Dict, Any, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import jwt, JWTError
from sqlalchemy.exc import SQLAlchemyError

from app.config.settings import (
    auth0_domain as AUTH0_DOMAIN,
    auth0_audience as API_AUDIENCE,
    auth0_algorithms as ALGORITHMS,
    auth_enabled as AUTH_ENABLED,
)
from app.observability.tracing import observation
from app.service.query_management.user_identity_repository import save_user_email

logger = logging.getLogger(__name__)

##  the security.py file to handle JWT authentication and authorization.

AUTH0_DOMAIN = AUTH0_DOMAIN
API_AUDIENCE = API_AUDIENCE
ALGORITHMS = ALGORITHMS

if AUTH_ENABLED and (not AUTH0_DOMAIN or not API_AUDIENCE):
    raise RuntimeError("AUTH0_DOMAIN and API_AUDIENCE must be set in environment")

JWKS_URL = f"https://{AUTH0_DOMAIN}/.well-known/jwks.json" if AUTH0_DOMAIN else ""

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")  # tokenUrl not used but required by class

# Simple JWKS cache
_jwks_cache: Dict[str, Any] = {"keys": [], "fetched_at": 0}
JWKS_CACHE_SECONDS = 60 * 60  # 1 hour

def _fetch_jwks(force: bool = False) -> Dict[str, Any]:
    """Fetch JWKS from Auth0 with simple caching."""
    now = time.time()
    if force or not _jwks_cache["keys"] or (now - _jwks_cache["fetched_at"] > JWKS_CACHE_SECONDS):
        with observation(
            "auth.fetch_jwks",
            input={"forced_refresh": force},
            metadata={"forced_refresh": force},
        ) as span:
            resp = requests.get(JWKS_URL, timeout=5)
            resp.raise_for_status()
            _jwks_cache["keys"] = resp.json().get("keys", [])
            _jwks_cache["fetched_at"] = now
            if span is not None:
                span.update(output={"key_count": len(_jwks_cache["keys"])})
    return _jwks_cache


def _get_rsa_key(unverified_header: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    jwks = _fetch_jwks()
    for key in jwks.get("keys", []):
        if key.get("kid") == unverified_header.get("kid"):
            return {
                "kty": key.get("kty"),
                "kid": key.get("kid"),
                "use": key.get("use"),
                "n": key.get("n"),
                "e": key.get("e"),
            }
    return None


def validate_token(token: str = Depends(oauth2_scheme)) -> Dict[str, Any]:
    """
    FastAPI dependency to validate a JWT from Auth0.
    Returns the decoded payload (claims) if validation succeeded.
    Raises HTTPException(401) on failure.
    """
    with observation(
        "auth.validate_token",
        input={"scheme": "Bearer", "token_present": bool(token)},
        as_type="chain",
    ) as span:
        payload = _decode_and_validate_token(token)
        if span is not None:
            span.update(
                output={
                    "valid": True,
                    "subject_present": bool(payload.get("sub")),
                }
            )
        return payload


def _decode_and_validate_token(token: str) -> Dict[str, Any]:
    """Validate token claims without exposing the token to tracing."""
    try:
        unverified_header = jwt.get_unverified_header(token)
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token header.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    rsa_key = _get_rsa_key(unverified_header)
    if not rsa_key:
        # refresh JWKS once and retry (in case key rotated)
        _fetch_jwks(force=True)
        rsa_key = _get_rsa_key(unverified_header)
        if not rsa_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unable to find appropriate key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    try:
        payload = jwt.decode(
            token,
            rsa_key,
            algorithms=ALGORITHMS,
            audience=API_AUDIENCE,
            issuer=f"https://{AUTH0_DOMAIN}/",
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token expired",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except jwt.JWTClaimsError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect claims. Check audience and issuer.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unable to parse authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    subject = payload.get("sub")
    if not isinstance(subject, str) or not subject.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token is missing a valid subject.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload["_raw_token"] = token
    return payload

def get_user_email_from_auth0(
    token: str, *, expected_subject: str | None = None
) -> Optional[str]:
    """
    Fetch user email from Auth0's userinfo endpoint using the access token.
    """
    try:
        userinfo_url = f"https://{AUTH0_DOMAIN}/userinfo"
        headers = {"Authorization": f"Bearer {token}"}
        with observation("auth.fetch_user_profile", input={"endpoint": "/userinfo"}) as span:
            response = requests.get(userinfo_url, headers=headers, timeout=5)
            response.raise_for_status()
            userinfo = response.json()
            if expected_subject is not None and userinfo.get("sub") != expected_subject:
                return None
            if span is not None:
                span.update(output={"email_present": bool(userinfo.get("email"))})
            return userinfo.get("email")
    except Exception:
        return None


def get_user_role(payload: Dict[str, Any]) -> str:
    """
    Extract user role from Auth0 JWT claims.
    Auth0 stores custom claims with namespace: https://stateful-agent.com/roles
    Requires a recognized role claim.
    
    Args:
        payload: Validated JWT payload from validate_token()
        
    Returns:
        User role: 'admin' or 'user'
    """
    # Auth0 stores custom claims with namespace to avoid conflicts
    custom_namespace = os.getenv(
        "AUTH0_CUSTOM_NAMESPACE",
        "https://stateful-agent.com",
    )
    roles_claim = f"{custom_namespace}/roles"
    
    # Get roles array from claims (Auth0 typically returns as list)
    roles = payload.get(roles_claim, [])
    
    # Handle case where roles might be a single string instead of list
    if isinstance(roles, str):
        roles = [roles]
    elif not isinstance(roles, (list, tuple, set)):
        roles = []
    
    normalized_roles = {
        role.strip().lower()
        for role in roles
        if isinstance(role, str) and role.strip()
    }
    if normalized_roles.intersection({"admin", "market_admin"}):
        return "admin"
    if normalized_roles.intersection({"user", "market_user"}):
        return "user"

    available_role_claims = [
        claim
        for claim in payload
        if claim == "roles" or claim.endswith("/roles")
    ]
    logger.warning(
        "Authenticated token has no recognized role claim expected_claim=%s "
        "available_role_claims=%s configured_namespace=%s role_claim_type=%s.",
        roles_claim,
        available_role_claims,
        custom_namespace,
        type(roles).__name__,
    )
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Token does not contain a recognized role.",
    )


def require_role(allowed_roles: list[str]):
    """
    FastAPI dependency factory that requires user to have one of the specified roles.
    
    Usage:
        @router.post("/admin-only")
        async def admin_endpoint(role: str = Depends(require_role(["admin"]))):
            ...
    
    Args:
        allowed_roles: List of allowed role names (e.g., ["admin"])
        
    Returns:
        Dependency function that validates role
    """
    if not AUTH_ENABLED:
        async def _require_role_without_auth() -> str:
            return "anonymous"

        return _require_role_without_auth

    async def _require_role(
        payload: Dict[str, Any] = Depends(validate_token),
    ) -> str:
        user_role = get_user_role(payload)
        if user_role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Insufficient permissions. Required roles: "
                    f"{', '.join(allowed_roles)}. User role: {user_role}"
                ),
            )
        return user_role

    return _require_role


if AUTH_ENABLED:
    async def get_authenticated_user(
        payload: Dict[str, Any] = Depends(validate_token),
    ) -> Dict[str, Any]:
        """Return the authenticated user after token and role validation."""
        with observation(
            "auth.resolve_user",
            input={"subject_present": bool(payload.get("sub"))},
            as_type="chain",
        ) as span:
            user = {
                "user_id": payload.get("sub", "unknown"),
                "email": payload.get("email", "unknown"),
                "role": get_user_role(payload),
                "iss": payload.get("iss"),
                "aud": payload.get("aud"),
            }
            if span is not None:
                span.update(output={"role": user["role"]})
            return user
else:
    async def get_authenticated_user() -> Dict[str, Any]:
        """Return an anonymous user when authentication is disabled."""
        with observation(
            "auth.resolve_user",
            input={"authentication_enabled": False},
            metadata={"authentication": "disabled"},
        ) as span:
            user = {
                "user_id": "anonymous",
                "email": "anonymous",
                "role": "anonymous",
                "iss": None,
                "aud": None,
            }
            if span is not None:
                span.update(output={"role": "anonymous"})
            return user


if AUTH_ENABLED:
    async def get_authenticated_query_user(
        payload: Dict[str, Any] = Depends(validate_token),
    ) -> Dict[str, Any]:
        """Resolve and store the email used for sessions and query handoffs."""
        user = {
            "user_id": payload["sub"],
            "email": payload.get("email"),
            "role": get_user_role(payload),
            "iss": payload.get("iss"),
            "aud": payload.get("aud"),
        }
        if not isinstance(user["email"], str) or not user["email"].strip():
            raw_token = payload.get("_raw_token")
            if isinstance(raw_token, str) and raw_token:
                user["email"] = await asyncio.to_thread(
                    get_user_email_from_auth0,
                    raw_token,
                    expected_subject=user["user_id"],
                )
        email = user["email"]
        if isinstance(email, str) and email.strip():
            user["email"] = email.strip()
            try:
                await asyncio.to_thread(
                    save_user_email, user_id=user["user_id"], email=user["email"]
                )
            except (OSError, SQLAlchemyError) as error:
                logger.warning("Could not persist user email error_type=%s.", type(error).__name__)
        return user
else:
    async def get_authenticated_query_user() -> Dict[str, Any]:
        """Return an anonymous identity when authentication is disabled."""
        return {
            "user_id": "anonymous",
            "email": None,
            "role": "anonymous",
            "iss": None,
            "aud": None,
        }
