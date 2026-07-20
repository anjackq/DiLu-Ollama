import os
import re
import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def ensure_parent_dir(file_path: str) -> str:
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return file_path


def timestamped_results_path(
    prefix: str, ext: str = ".json", results_dir: str = "results"
) -> str:
    ensure_dir(results_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(results_dir, f"{prefix}_{ts}{ext}")


def current_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def slugify_model_name(model_name: str) -> str:
    text = (model_name or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unknown_model"


def build_experiment_root(
    results_root: str, experiment_id: Optional[str] = None
) -> str:
    root = results_root or os.path.join("results", "experiments")
    exp_id = (experiment_id or "").strip() or current_timestamp()
    return ensure_dir(os.path.join(root, exp_id))


def build_model_root(experiment_root: str, model_name: str) -> str:
    model_slug = slugify_model_name(model_name)
    return ensure_dir(os.path.join(experiment_root, "models", model_slug))


def build_model_run_dir(
    experiment_root: str, model_name: str, run_id: Optional[str] = None
) -> str:
    rid = (run_id or "").strip() or f"run_{current_timestamp()}"
    model_root = build_model_root(experiment_root, model_name)
    return ensure_dir(os.path.join(model_root, "runs", rid))


def ensure_experiment_layout(
    experiment_root: str, model_names: List[str]
) -> Dict[str, str]:
    ensure_dir(experiment_root)
    ensure_dir(os.path.join(experiment_root, "compare"))

    model_roots: Dict[str, str] = {}
    for model_name in model_names or []:
        model_root = build_model_root(experiment_root, model_name)
        ensure_dir(os.path.join(model_root, "runs"))
        ensure_dir(os.path.join(model_root, "eval"))
        ensure_dir(os.path.join(model_root, "plots"))
        model_roots[str(model_name)] = model_root

    return model_roots


def _json_default(obj):
    # Handle numpy scalars/arrays without taking a hard dependency at import-time.
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    if hasattr(obj, "tolist"):
        try:
            return obj.tolist()
        except Exception:
            pass

    if isinstance(obj, set):
        return list(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")

    return str(obj)


def write_json_atomic(path: str, payload: Any) -> str:
    ensure_parent_dir(path)
    folder = os.path.dirname(path) or "."
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", delete=False, dir=folder, suffix=".tmp"
    ) as tf:
        json.dump(payload, tf, indent=2, default=_json_default)
        tmp_path = tf.name
    os.replace(tmp_path, path)
    return path


def write_jsonl_atomic(path: str | Path, rows: Iterable[Any]) -> str:
    target = os.fspath(path)
    ensure_parent_dir(target)
    folder = os.path.dirname(target) or "."
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            delete=False,
            dir=folder,
            suffix=".tmp",
            newline="\n",
        ) as handle:
            tmp_path = handle.name
            for row in rows:
                encoded = json.dumps(
                    row,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                    allow_nan=False,
                    default=_json_default,
                )
                handle.write(encoded + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
    return target


def read_jsonl(path: str | Path) -> List[Any]:
    records: List[Any] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSONL record at line {line_number}: {path}"
                ) from error
    return records


def read_json(path: str, default: Optional[Dict] = None) -> Dict:
    if not os.path.exists(path):
        return {} if default is None else dict(default)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_json_object_strict(
    path: str | Path,
    *,
    artifact_name: str = "JSON artifact",
) -> Dict[str, Any]:
    def reject_duplicates(pairs: List[tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(
                    f"{artifact_name} contains duplicate JSON field {key!r}."
                )
            result[key] = value
        return result

    def reject_nonfinite(value: str) -> None:
        raise ValueError(f"{artifact_name} contains non-finite JSON value {value!r}.")

    try:
        with open(path, "r", encoding="utf-8") as handle:
            loaded = json.load(
                handle,
                object_pairs_hook=reject_duplicates,
                parse_constant=reject_nonfinite,
            )
    except json.JSONDecodeError as error:
        raise ValueError(f"{artifact_name} is not valid JSON: {path}") from error
    if not isinstance(loaded, dict):
        raise ValueError(f"{artifact_name} must be a JSON object.")
    return loaded
