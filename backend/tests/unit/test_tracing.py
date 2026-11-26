from contextlib import nullcontext
from logging import LogRecord
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch
from uuid import UUID

from app.observability import tracing


class TraceClientTests(TestCase):
    def test_client_is_created_once_with_mask_and_configured_credentials(self):
        client = Mock()
        with (
            patch.multiple(tracing, _langfuse_client=None, _langfuse_unavailable=False,
                           langfuse_enabled=True, langfuse_public_key="public", langfuse_secret_key="secret",
                           langfuse_host="https://trace.example.test"),
            patch("langfuse.Langfuse", return_value=client) as initialize,
        ):
            self.assertIs(tracing.get_langfuse_client(), client)
            self.assertIs(tracing.get_langfuse_client(), client)
        initialize.assert_called_once_with(
            public_key="public", secret_key="secret", base_url="https://trace.example.test",
            mask=tracing._mask_trace_data,
        )

    def test_failed_client_initialization_is_memoized_and_traces_can_flush_safely(self):
        for error in (ImportError("SDK missing"), RuntimeError("initialization failed")):
            with (
                self.subTest(error=type(error).__name__),
                patch.multiple(tracing, _langfuse_client=None, _langfuse_unavailable=False),
                patch.object(tracing, "tracing_enabled", return_value=True),
                patch("langfuse.Langfuse", side_effect=error) as initialize,
                self.assertLogs(tracing.logger, level="WARNING"),
            ):
                self.assertIsNone(tracing.get_langfuse_client())
                self.assertIsNone(tracing.get_langfuse_client())
                tracing.flush_traces()
                initialize.assert_called_once()


class ObservationTests(TestCase):
    def setUp(self):
        self.client = Mock()
        self.span = Mock()
        self.client.start_as_current_observation.return_value = nullcontext(self.span)
        self.get_client = self.enterContext(patch.object(tracing, "get_langfuse_client", return_value=self.client))

    def test_metadata_and_nested_context_survive_updates(self):
        with tracing.observation("outer", model="configured", metadata={"component": "query"}):
            tracing.update_current_observation(metadata={"attempt": 2})
            with tracing.observation("inner", as_type="generation", model="model-a"):
                self.assertEqual(self.client.start_as_current_observation.call_args.kwargs["model"], "model-a")
            tracing.update_current_observation(output={"answer": "available"})
        outer, inner = self.client.start_as_current_observation.call_args_list
        self.assertEqual(outer.kwargs["metadata"], {"component": "query", "configured_model": "configured"})
        self.assertEqual(inner.kwargs["input"], {"operation": "inner"})
        self.assertIn({"status": "completed"}, [call.kwargs.get("output") for call in self.span.update.call_args_list])
        self.span.update.assert_called_with(output={"answer": "available"})
        self.assertIsNone(tracing._current_observation.get())

    def test_error_keeps_existing_trace_output_and_propagates(self):
        error = RuntimeError("operation failed")
        error.status_code = 422
        with self.assertRaises(RuntimeError) as raised:
            with tracing.observation("query") as span:
                span.update(output={"existing": "result"})
                raise error
        self.assertIs(raised.exception, error)
        self.span.update.assert_called_with(
            level="ERROR", status_message="RuntimeError",
            output={"existing": "result", "error_type": "RuntimeError", "status_code": 422},
        )

    def test_errors_capture_missing_or_scalar_results_and_keep_exception_semantics(self):
        for error, output, expected in (
            (RuntimeError(), None, {"status": "failed", "error_type": "RuntimeError"}),
            (KeyboardInterrupt(), None, {"status": "cancelled", "error_type": "KeyboardInterrupt"}),
            (RuntimeError(), "partial", {"result": "partial", "error_type": "RuntimeError"}),
        ):
            with self.subTest(error=type(error).__name__, output=output), self.assertRaises(type(error)):
                with tracing.observation("operation") as observed:
                    if output is not None:
                        observed.update(output=output)
                    raise error
            self.assertEqual(self.span.update.call_args.kwargs["output"], expected)

    def test_start_update_close_and_flush_failures_are_nonfatal(self):
        manager = Mock()
        manager.__enter__ = Mock(return_value=self.span)
        manager.__exit__ = Mock(side_effect=RuntimeError("close failed"))
        self.span.update.side_effect = RuntimeError("update failed")
        self.client.start_as_current_observation.side_effect = [RuntimeError("start failed"), manager]
        with self.assertLogs(tracing.logger, level="ERROR"):
            with tracing.observation("failed start") as failed:
                self.assertIsNone(failed)
            with tracing.observation("failed update") as observation:
                observation.update(output="work completed")
            self.client.flush.side_effect = RuntimeError("flush failed")
            tracing.flush_traces()
        manager.__exit__.assert_called_once()
        self.client.flush.assert_called_once_with()

    def test_trace_mask_redacts_private_fields_and_fails_closed(self):
        self.assertEqual(tracing._mask_trace_data({"password": "fixture", "text": "hello"}), {
            "password": "[redacted]", "text": "hello",
        })
        with patch.object(tracing, "redact_payload", side_effect=RuntimeError):
            self.assertEqual(tracing._mask_trace_data({"text": "private"}), {"redaction_status": "unavailable"})


class RequestTracingTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = Mock()
        self.span = Mock()
        self.client.start_as_current_observation.return_value = nullcontext(self.span)
        self.enterContext(patch.object(tracing, "get_langfuse_client", return_value=self.client))
        self.enterContext(patch.object(tracing, "tracing_enabled", return_value=True))

    async def test_request_id_is_propagated_and_root_trace_includes_rejection(self):
        async def handler(scope, receive, send):
            record = LogRecord("fixture", 20, "", 0, "", (), None)
            self.assertTrue(tracing.RequestIdLogFilter().filter(record))
            self.assertEqual(record.request_id, "client-request")
            tracing.update_request_observation(input={"has_body": True}, output={"handled": True})
            scope["route"] = SimpleNamespace(path="/query")
            scope["state"] = {"guardrail_rejection": "invalid query"}
            await send({"type": "http.response.start", "status": 422, "headers": [(b"x-request-id", b"old")]})
            await send({"type": "http.response.body", "body": b"{}"})

        receiver, sender = AsyncMock(), AsyncMock()
        middleware = tracing.RequestTracingMiddleware(handler)
        await middleware({"type": "http", "method": "POST", "headers": [(b"X-Request-ID", b"client-request")]}, receiver, sender)
        start, body = (call.args[0] for call in sender.await_args_list)
        self.assertEqual(start["headers"], [(b"x-request-id", b"client-request")])
        self.assertEqual(body["body"], b"{}")
        update = self.span.update.call_args.kwargs
        self.assertEqual(update["level"], "WARNING")
        self.assertEqual(update["input"], {"method": "POST", "request_id": "client-request", "has_body": True, "route": "/query"})
        self.assertEqual(update["output"], {
            "status_code": 422, "request_id": "client-request", "response_started": True,
            "detail": "invalid query", "handled": True,
        })
        self.assertIsNone(tracing.request_id_context.get())
        self.client.flush.assert_called_once_with()

    async def test_bad_request_id_replaced_even_when_handler_fails(self):
        error = RuntimeError("handler failed")
        handler = AsyncMock(side_effect=error)
        with patch.object(tracing, "uuid4", return_value=UUID(int=22)), self.assertRaises(RuntimeError) as raised:
            await tracing.RequestTracingMiddleware(handler)(
                {"type": "http", "headers": [(b"x-request-id", b"contains spaces")]},
                AsyncMock(), AsyncMock(),
            )
        self.assertIs(raised.exception, error)
        output = self.span.update.call_args.kwargs["output"]
        self.assertEqual(output["request_id"], str(UUID(int=22)))
        self.assertEqual(output["status_code"], 500)
        self.assertEqual(output["error_type"], "RuntimeError")
        self.assertFalse(output["response_started"])
        self.assertIsNone(tracing.request_id_context.get())

    async def test_non_http_scope_is_forwarded_without_trace(self):
        handler = AsyncMock()
        scope, receive, send = {"type": "websocket"}, AsyncMock(), AsyncMock()
        await tracing.RequestTracingMiddleware(handler)(scope, receive, send)
        handler.assert_awaited_once_with(scope, receive, send)
        self.client.start_as_current_observation.assert_not_called()
