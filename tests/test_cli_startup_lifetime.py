"""CLI ownership/configuration boundaries without importing accelerator runtimes."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tests.cli_server_fixture import cuda_cli_app, cuda_cli_engine

from providerone import cli
from providerone.serve_options import check_numbers


class OpaqueFailure(BaseException):
    def add_note(self, text):
        raise AssertionError("foreign note hook invoked")

    def __repr__(self):
        raise AssertionError("foreign exception formatting invoked")


class FormerSettings(unittest.TestCase):
    def test_a_setting_under_the_former_name_stops_the_start(self):
        ran, errors = [], io.StringIO()
        with (patch.object(cli, "_private_owned_qualification", ran.append), patch("sys.stderr", errors),
              patch.dict("os.environ", {"TENSORFOLD_API_KEY": "secret-value", "TENSORFOLD_CONTEXT": ""})):
            self.assertEqual(cli.main(["serve", "TensorFold/none"]), 1)
        self.assertEqual(ran, [])
        self.assertIn("TENSORFOLD_API_KEY is PROVIDERONE_API_KEY", errors.getvalue())
        self.assertNotIn("CONTEXT", errors.getvalue())           # an empty one sets nothing
        self.assertNotIn("secret-value", errors.getvalue())


class Ownership(unittest.TestCase):
    def test_success_and_independent_cleanup_failure_order(self):
        for failed in (None, "server", "app"):
            order = []
            failure = OpaqueFailure()

            def operation(name):
                order.append(name)
                if name == failed:
                    raise failure

            owners = {
                name: SimpleNamespace(**{method: lambda n=name: operation(n)})
                for name, method in (("server", "server_close"), ("app", "close"))
            }
            if failed is None:
                cli._close_serving(owners, None)
            else:
                with self.assertRaises(OpaqueFailure) as raised:
                    cli._close_serving(owners, None)
                self.assertIs(raised.exception, failure)
            self.assertEqual(order, ["server"] if failed == "server" else ["server", "app"])

    def test_primary_failure_and_failed_drain_retain_owner(self):
        primary, cleanup = OpaqueFailure(), OpaqueFailure()
        order = []

        def fail():
            order.append("app")
            raise cleanup

        owners = {"app": SimpleNamespace(close=fail), "model": object()}
        with self.assertRaises(OpaqueFailure) as raised:
            cli._close_serving(owners, primary)
        self.assertIs(raised.exception, primary)
        self.assertIs(primary.__cause__, cleanup)
        self.assertEqual(order, ["app"])
        self.assertIsNotNone(owners["model"])

    def test_multiple_cleanup_errors_bypass_foreign_note_hook(self):
        primary = OpaqueFailure()

        def fail():
            raise OpaqueFailure()

        with self.assertRaises(OpaqueFailure) as raised:
            cli._close_serving({"server": SimpleNamespace(server_close=fail, handlers_drained=True), "app": SimpleNamespace(close=fail)}, primary)
        self.assertIs(raised.exception, primary)
        self.assertIsInstance(primary.__cause__, BaseExceptionGroup)
        self.assertEqual(len(primary.__cause__.exceptions), 2)

    def test_malformed_notes_cannot_replace_primary_or_drop_cleanup_failures(self):
        primary = OpaqueFailure()
        primary.__notes__ = 123
        failures = [OpaqueFailure(), OpaqueFailure()]

        def fail(index):
            raise failures[index]

        with self.assertRaises(OpaqueFailure) as result:
            cli._close_serving(
                {"server": SimpleNamespace(server_close=lambda: fail(0), handlers_drained=True), "app": SimpleNamespace(close=lambda: fail(1))}, primary
            )
        self.assertIs(result.exception, primary)
        self.assertEqual(primary.__cause__.exceptions, tuple(failures))

    def test_cuda_app_failure_refusal_follow_and_success_all_close_engine(self):
        args = cli.build_parser().parse_args(["serve", "unused", "--no-drafts"])
        server = ModuleType("providerone.cuda.server")
        for phase in ("app", "serve", "follow", "refusal", "success"):
            order = []
            args.tp, args.rank, args.master = (2, 1, "owner") if phase == "follow" else (1, 0, "")
            args.prefill_fp8 = phase == "refusal"
            engine = cuda_cli_engine(
                w=SimpleNamespace(precision="checkpoint", fast_prefill=False), close=lambda: order.append("close")
            )

            def fail_follow():
                order.append("follow")
                raise OpaqueFailure()

            engine.follow = fail_follow

            def app(*unused, **kwargs):
                order.append("app")
                if phase == "app":
                    raise OpaqueFailure()
                return cuda_cli_app(effective_context_window=2048)

            def serve(*unused, **kwargs):
                order.append("serve")
                if phase == "serve":
                    raise OpaqueFailure()

            server.App, server.serve = app, serve
            def http_server(*unused, **kwargs):
                self.assertEqual(kwargs, {"max_connections": None})
                return SimpleNamespace(server_close=lambda: order.append("server-close"), handlers_drained=True)

            server.Server = http_server
            server.make_handler = lambda app: object()
            family = SimpleNamespace(
                title="fixture", model_type="fixture", package=SimpleNamespace(cuda_engine=lambda *a, **k: engine)
            )
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(sys.modules, {server.__name__: server}),
                patch.object(cli.stacks, "arm"),
                patch.object(cli.sys, "setswitchinterval") as switch,
                redirect_stdout(io.StringIO()),
            ):
                if phase == "success":
                    self.assertEqual(cli._serve_cuda(args, family, Path(tmp), 2048), 0)
                else:
                    with self.assertRaises(ValueError if phase == "refusal" else OpaqueFailure):
                        cli._serve_cuda(args, family, Path(tmp), 2048)
            self.assertEqual(order[-1], "close")
            self.assertEqual(order.count("close"), 1)
            switch.assert_called_once_with(5e-4)  # every serving rank, after loading

class Numbers(unittest.TestCase):
    def test_valid_values_and_existing_greedy_temperature_preserved(self):
        args = cli.build_parser().parse_args(["serve", "unused"])
        for name, value in (
            ("temperature", -1.0),
            ("top_p", 0.0),
            ("top_p", 1.0),
            ("decode_share", 0.0),
        ):
            setattr(args, name, value)
            before = dict(vars(args))
            check_numbers(args)
            self.assertEqual(vars(args), before)

    def test_all_float_controls_refuse_nonfinite_and_memory_ranges(self):
        names = (
            "temperature",
            "top_p",
            "min_p",
            "decode_share",
            "mtp_confidence",
            "yarn_factor",
        )
        for name in names:
            for value in (float("nan"), float("inf"), -float("inf"), True, "1"):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    check_numbers(SimpleNamespace(**{name: value}))
        for name in ("decode_share",):
            with self.subTest(name=name), self.assertRaises(ValueError):
                check_numbers(SimpleNamespace(**{name: -1}))
        # top-p as min-p: requests and the CUDA sampler take [0, 1] only, so a default outside it is refused
        # at startup rather than failing every request that inherits it
        for name in ("top_p", "min_p", "mtp_confidence"):
            for value in (-0.1, 1.1, -1.0, 2.0):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    check_numbers(SimpleNamespace(**{name: value}))

    def test_invalid_numbers_fail_before_download_or_background_update(self):
        args = cli.build_parser().parse_args(["serve", "unused", "--decode-share", "nan"])
        with patch.object(cli, "_config_dir", side_effect=AssertionError("config/IO reached")):
            with self.assertRaises(ValueError):
                cli.cmd_serve(args)

    def test_generation_config_validation_and_do_sample_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "generation_config.json"
            for value in ([], {"temperature": float("nan")}, {"do_sample": False, "temperature": float("nan")},
                          {"min_p": 2}, {"top_p": 1.5}, {"top_k": True}):
                path.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    cli._generation_config(Path(tmp))
            # This is valid JSON but not a numeric sampling value. Greedy
            # selection replaces it; non-JSON NaN above is rejected at read.
            path.write_text(json.dumps({"do_sample": False, "temperature": "unused", "top_k": 20}))
            self.assertEqual(cli._generation_config(Path(tmp)), {"temperature": 0.0, "top_k": 20})


if __name__ == "__main__":
    unittest.main()
