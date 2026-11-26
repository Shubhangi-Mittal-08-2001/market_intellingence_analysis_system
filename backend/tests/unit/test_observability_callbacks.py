import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from app.observability import langfuse_callback as callbacks


class LangfuseCallbackTests(TestCase):
    def setUp(self):
        self.handler = self.enterContext(patch.object(callbacks, "CallbackHandler"))
        self.client = self.enterContext(patch.object(callbacks, "Langfuse"))
        self.enterContext(patch.dict(os.environ, {}))
        self.enterContext(patch.multiple(
            callbacks, langfuse_enabled=" YES ", langfuse_host="https://trace.example.test",
            langfuse_public_key="public-fixture", langfuse_secret_key="secret-fixture",
        ))

    def test_disabled_and_unconfigured_callbacks_make_no_sdk_calls(self):
        with patch.object(callbacks, "langfuse_enabled", False):
            self.assertIsNone(callbacks.LangfuseCallbackManager().get_callback_handler())
        with patch.object(callbacks, "langfuse_secret_key", None):
            self.assertIsNone(callbacks.LangfuseCallbackManager().get_callback_handler())
        self.handler.assert_not_called()
        self.client.assert_not_called()

    def test_constructor_compatibility_preserves_explicit_client_and_environment(self):
        handler = SimpleNamespace(client=object())
        self.handler.side_effect = [TypeError("unsupported options"), RuntimeError("SDK error"), handler]
        self.client.return_value.auth_check.side_effect = RuntimeError("check unavailable")
        manager = callbacks.LangfuseCallbackManager(session_id="default-session", user_id="default-user")
        self.assertIs(manager.get_callback_handler(user_id="actual-user", trace_name="query"), handler)
        first, second, third = self.handler.call_args_list
        self.assertEqual(first.kwargs["session_id"], "default-session")
        self.assertEqual(first.kwargs["user_id"], "actual-user")
        self.assertEqual(first.kwargs["trace_name"], "query")
        self.assertEqual(set(second.kwargs), {"public_key", "secret_key", "host"})
        self.assertEqual(third.kwargs, {"public_key": "public-fixture"})
        self.assertEqual(os.environ["LANGFUSE_BASE_URL"], "https://trace.example.test")
        self.assertIs(handler._explicit_langfuse_client, self.client.return_value)
        self.assertIs(handler._langfuse_client, handler.client)

    def test_handler_failure_is_nonfatal_and_manager_is_reused(self):
        self.client.side_effect = RuntimeError("initialization failed")
        self.handler.side_effect = TypeError("unsupported")
        with patch.object(callbacks, "_langfuse_manager", None):
            manager = callbacks.get_langfuse_manager()
            self.assertIs(manager, callbacks.get_langfuse_manager())
            self.assertIsNone(manager.get_callback_handler())
            self.assertIsNone(manager.flush())
        self.assertEqual(self.handler.call_count, 4)
