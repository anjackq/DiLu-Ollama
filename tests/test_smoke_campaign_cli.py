from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_stress_v3_smoke.py"


def test_full_dry_run_prints_exact_budget_and_writes_nothing(tmp_path: Path) -> None:
    root = tmp_path / "must_not_exist"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--stage",
            "S0,S1,S1F,S2,S3,S3R,S4,S5",
            "--root",
            str(root),
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "direct_model_calls=148" in result.stdout
    assert "llm_simulator_episodes=176" in result.stdout
    assert "non_llm_simulator_episodes=520" in result.stdout
    assert "total_simulator_episodes=696" in result.stdout
    assert "sealed_test_episodes=0" in result.stdout
    assert "planned_work_items=844" in result.stdout
    assert not root.exists()


def test_dry_run_does_not_import_ollama_client(tmp_path: Path) -> None:
    probe = (
        "import importlib.util, json, sys; "
        f"spec=importlib.util.spec_from_file_location('smoke_cli', r'{SCRIPT}'); "
        "module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); "
        f"code=module.main(['--stage','S0,S1','--root',r'{tmp_path / 'none'}','--dry-run']); "
        "forbidden=[name for name in sys.modules if name == 'ollama' or name.startswith('ollama.')]; "
        "print(json.dumps({'code':code,'forbidden':forbidden}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert '"code": 0' in result.stdout
    assert '"forbidden": []' in result.stdout
