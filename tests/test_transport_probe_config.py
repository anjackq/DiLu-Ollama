from pathlib import Path

import pytest
import yaml

from dilu.runtime.transport_probe import probe_config_from_protocol


ROOT = Path(__file__).resolve().parents[1]


def _protocol_constants() -> dict[str, object]:
    return yaml.safe_load(
        (ROOT / "configs" / "iclr2027" / "protocol_constants.yaml").read_text(
            encoding="utf-8"
        )
    )


def test_probe_config_resolves_exact_provisional_runtime_candidate() -> None:
    config = probe_config_from_protocol(
        _protocol_constants(),
        native_endpoint="http://localhost:11434/api/chat",
    )

    assert config.to_dict() == {
        "native_endpoint": "http://localhost:11434/api/chat",
        "generation_seed": 20270713,
        "temperature": 0.0,
        "context_tokens": 4096,
        "max_output_tokens": 64,
        "timeout_sec": 60.0,
        "think_mode": "no_think",
        "retry_policy": {
            "max_transport_unavailable_retries": 1,
            "retry_cooldown_sec": 10.0,
            "retry_on_timeout": False,
            "retry_on_empty_output": False,
            "retry_on_schema_rejection": False,
        },
    }


def test_probe_config_rejects_runtime_placeholder_or_compat_endpoint() -> None:
    drifted = _protocol_constants()
    drifted["fixed_harness"]["retry_policy"]["retry_cooldown_sec"] = 1.0

    with pytest.raises(ValueError, match="10 seconds"):
        probe_config_from_protocol(
            drifted,
            native_endpoint="http://localhost:11434/api/chat",
        )
    with pytest.raises(ValueError, match="native /api/chat"):
        probe_config_from_protocol(
            _protocol_constants(),
            native_endpoint="http://localhost:11434/v1/chat/completions",
        )
    with pytest.raises(ValueError, match="credentials"):
        probe_config_from_protocol(
            _protocol_constants(),
            native_endpoint="http://user:password@localhost:11434/api/chat",
        )
