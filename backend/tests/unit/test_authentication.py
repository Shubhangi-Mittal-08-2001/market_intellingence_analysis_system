from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

from fastapi import HTTPException
from jose import JWTError

from app.security import security
from app.config import settings


class AuthenticationTests(TestCase):
    def setUp(self):
        self.span = Mock()
        self.enterContext(patch.object(security, "observation", return_value=nullcontext(self.span)))
        self.enterContext(patch.multiple(
            security, AUTH0_DOMAIN="auth.example.test", API_AUDIENCE="test-api", ALGORITHMS=["RS256"],
            JWKS_URL="https://auth.example.test/.well-known/jwks.json", _jwks_cache={"keys": [], "fetched_at": 0},
        ))
        self.clock = self.enterContext(patch.object(security.time, "time", return_value=100))
        self.get = self.enterContext(patch.object(security.requests, "get"))
        self.key = {"kid": "signing-key", "kty": "RSA", "use": "sig", "n": "fixture", "e": "AQAB"}
        self.get.return_value.json.return_value = {"keys": [self.key]}

    def test_jwks_refresh_on_expiry_and_explicit_refresh(self):
        self.assertEqual(security._get_rsa_key({"kid": "signing-key"}), self.key)
        self.assertIsNone(security._get_rsa_key({"kid": "other"}))
        self.get.assert_called_once_with(security.JWKS_URL, timeout=5)
        self.clock.return_value += security.JWKS_CACHE_SECONDS + 1
        self.assertEqual(security._fetch_jwks()["keys"], [self.key])
        security._fetch_jwks(force=True)
        self.assertEqual(self.get.call_count, 3)

    def test_rotated_key_is_refreshed_once_before_decoding_claims(self):
        old_key = {**self.key, "kid": "old"}
        self.get.return_value.json.side_effect = [{"keys": [old_key]}, {"keys": [self.key]}]
        with (
            patch.object(security.jwt, "get_unverified_header", return_value={"kid": "signing-key"}),
            patch.object(security.jwt, "decode", return_value={"sub": "analyst"}) as decode,
        ):
            claims = security.validate_token("fixture-bearer")
        self.assertEqual(claims, {"sub": "analyst", "_raw_token": "fixture-bearer"})
        decode.assert_called_once_with(
            "fixture-bearer", self.key, algorithms=["RS256"], audience="test-api", issuer="https://auth.example.test/",
        )
        self.assertEqual(self.get.call_count, 2)
        self.assertEqual(self.span.update.call_args.kwargs["output"], {"valid": True, "subject_present": True})

    def test_invalid_header_and_unknown_key_never_decode(self):
        with patch.object(security.jwt, "decode") as decode:
            with patch.object(security.jwt, "get_unverified_header", side_effect=JWTError), self.assertRaises(HTTPException) as header:
                security.validate_token("invalid")
            self.assertEqual(header.exception.detail, "Invalid token header.")
            with (
                patch.object(security.jwt, "get_unverified_header", return_value={"kid": "unknown"}),
                self.assertRaises(HTTPException) as key,
            ):
                security.validate_token("fixture")
            self.assertEqual(key.exception.status_code, 401)
            self.assertEqual(key.exception.headers, {"WWW-Authenticate": "Bearer"})
        decode.assert_not_called()

    def test_decode_errors_map_to_public_401_details(self):
        for error, detail in (
            (security.jwt.ExpiredSignatureError("private"), "Token expired"),
            (security.jwt.JWTClaimsError("private"), "Incorrect claims. Check audience and issuer."),
            (JWTError("private"), "Unable to parse authentication token."),
        ):
            with (
                self.subTest(error=type(error).__name__),
                patch.object(security.jwt, "get_unverified_header", return_value={"kid": "signing-key"}),
                patch.object(security.jwt, "decode", side_effect=error),
                self.assertRaises(HTTPException) as raised,
            ):
                security.validate_token("fixture")
            self.assertEqual(raised.exception.status_code, 401)
            self.assertEqual(raised.exception.detail, detail)

    def test_userinfo_returns_optional_email_and_handles_http_failure(self):
        self.get.return_value.json.return_value = {"sub": "owner", "email": "analyst@example.test"}
        self.assertEqual(security.get_user_email_from_auth0("fixture"), "analyst@example.test")
        self.get.assert_called_once_with("https://auth.example.test/userinfo", headers={"Authorization": "Bearer fixture"}, timeout=5)
        self.assertIsNone(security.get_user_email_from_auth0("fixture", expected_subject="other"))
        self.get.return_value.raise_for_status.side_effect = RuntimeError("unavailable")
        self.assertIsNone(security.get_user_email_from_auth0("fixture"))


class AuthorizationTests(IsolatedAsyncioTestCase):
    def load_security(self, *, enabled, domain="auth.example.test"):
        spec = spec_from_file_location("fixture_security", security.__file__)
        module = module_from_spec(spec)
        with patch.multiple(settings, auth_enabled=enabled, auth0_domain=domain, auth0_audience="fixture"):
            spec.loader.exec_module(module)
        return module

    async def test_authentication_mode_controls_identity_and_profile_lookup(self):
        enabled = self.load_security(enabled=True)
        span = Mock()
        claims = {"sub": "owner", "https://stateful-agent.com/roles": ["user"], "_raw_token": "fixture"}
        with (
            patch.dict("os.environ", {"AUTH0_CUSTOM_NAMESPACE": "https://stateful-agent.com"}),
            patch.object(enabled, "observation", return_value=nullcontext(span)),
            patch.object(enabled, "get_user_email_from_auth0", return_value="profile@example.test") as profile,
            patch.object(enabled, "save_user_email") as persist,
        ):
            identity = await enabled.get_authenticated_user(claims)
            self.assertEqual((identity["user_id"], identity["role"], identity["email"]), ("owner", "user", "unknown"))
            self.assertEqual((await enabled.get_authenticated_query_user(claims))["email"], "profile@example.test")
            persist.assert_called_once_with(user_id="owner", email="profile@example.test")
            self.assertEqual((await enabled.get_authenticated_query_user({**claims, "email": "claim@example.test"}))["email"], "claim@example.test")
            persist.assert_called_with(user_id="owner", email="claim@example.test")
            profile.assert_called_once_with("fixture", expected_subject="owner")
            profile.return_value = None
            self.assertIsNone((await enabled.get_authenticated_query_user(claims))["email"])
            self.assertEqual(persist.call_count, 2)
        disabled = self.load_security(enabled=False)
        with patch.object(disabled, "observation", return_value=nullcontext(span)):
            self.assertEqual((await disabled.get_authenticated_user())["role"], "anonymous")
            self.assertIsNone((await disabled.get_authenticated_query_user())["email"])

    def test_enabled_auth_cannot_start_without_domain(self):
        with self.assertRaisesRegex(RuntimeError, "AUTH0_DOMAIN"):
            self.load_security(enabled=True, domain="")

    async def test_role_dependency_uses_configured_namespace_and_admin_precedence(self):
        namespace = "https://roles.example.test"
        with patch.dict("os.environ", {"AUTH0_CUSTOM_NAMESPACE": namespace}), patch.object(security, "AUTH_ENABLED", True):
            require_admin = security.require_role(["admin"])
            self.assertEqual(await require_admin({f"{namespace}/roles": ["market_user", " Market_Admin "]}), "admin")
            for roles in ("market_user", 42, ["unknown"]):
                with self.subTest(roles=roles), self.assertRaises(HTTPException) as raised:
                    await require_admin({f"{namespace}/roles": roles})
                self.assertEqual(raised.exception.status_code, 403)
        with patch.object(security, "AUTH_ENABLED", False):
            self.assertEqual(await security.require_role(["admin"])(), "anonymous")
