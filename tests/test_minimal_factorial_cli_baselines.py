"""CLI wiring of the registered fix-revision calibration gate."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_iclr2027_minimal_factorial.py"
_SPEC = importlib.util.spec_from_file_location("run_iclr2027_minimal_factorial", _SCRIPT)
cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cli)


class BaselinesCliTest(unittest.TestCase):
    def test_baselines_accepts_fix_revision_registration(self) -> None:
        args = cli.build_parser().parse_args(
            ["baselines", "--fix-revision-registration", "reg.yaml"]
        )
        self.assertEqual(args.fix_revision_registration, Path("reg.yaml"))

    def test_baselines_defaults_to_frozen_checkout_gate(self) -> None:
        args = cli.build_parser().parse_args(["baselines"])
        self.assertIsNone(args.fix_revision_registration)

    def test_main_forwards_registration_to_campaign(self) -> None:
        with mock.patch.object(cli, "_run_baselines", return_value="ok") as run:
            cli.main(["baselines", "--fix-revision-registration", "reg.yaml"])
        run.assert_called_once_with(cli.DEFAULT_MANIFEST, Path("reg.yaml"))


if __name__ == "__main__":
    unittest.main()
