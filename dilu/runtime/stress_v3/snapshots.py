from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

from ..highway_scenario_spec import normalize_scenario_spec
from ..protocol_locks import document_sha256


@dataclass(frozen=True)
class FrozenJsonObject(Mapping[str, object]):
    _items: tuple[tuple[str, object], ...]

    def __getitem__(self, key: str) -> object:
        for candidate, value in self._items:
            if candidate == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (key for key, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __deepcopy__(self, _memo: dict[int, object]) -> "FrozenJsonObject":
        return self


@dataclass(frozen=True)
class ScenarioDifference:
    path: str
    value_a: object | None
    value_b: object | None
    missing_a: bool = False
    missing_b: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise ValueError("Scenario difference path must be non-empty.")
        if self.missing_a and self.missing_b:
            raise ValueError("A scenario difference cannot be absent on both sides.")


def capture_observable_snapshot(
    scenario_spec: Mapping[str, object],
    *,
    decision_index: int,
) -> FrozenJsonObject:
    _require_nonnegative_int("decision_index", decision_index)
    normalized = normalize_scenario_spec(
        dict(scenario_spec),
        require_explicit_ids=True,
    )
    ego = {
        key: normalized["ego"][key]
        for key in ("lane_rank", "x_m", "speed_mps")
        if key in normalized["ego"]
    }
    vehicles = []
    for vehicle in sorted(normalized["vehicles"], key=lambda item: item["id"]):
        observable = {"track_id": vehicle["id"]}
        for key in ("lane_rank", "lane_offset", "x_m", "x_offset_m", "speed_mps"):
            if key in vehicle:
                observable[key] = vehicle[key]
        vehicles.append(observable)
    return _freeze_json(
        {
            "snapshot_schema": "stress_v3_observable_snapshot_v1",
            "decision_index": decision_index,
            "ego": ego,
            "vehicles": vehicles,
        }
    )


def nuisance_state_hash(
    snapshot: Mapping[str, object],
    *,
    intervention_paths: tuple[str, ...] = (),
) -> str:
    canonical = _snapshot_for_hash(snapshot)
    for path in intervention_paths:
        _delete_path(canonical, path)
    return document_sha256(canonical)


def shared_prefix_hash(snapshots: tuple[Mapping[str, object], ...]) -> str:
    if not isinstance(snapshots, tuple) or not snapshots:
        raise ValueError("Shared prefix snapshots must be a non-empty tuple.")
    canonical = [_snapshot_for_hash(snapshot) for snapshot in snapshots]
    return document_sha256({"observable_prefix": canonical})


def canonical_scenario_diff(
    scenario_a: Mapping[str, object],
    scenario_b: Mapping[str, object],
) -> tuple[ScenarioDifference, ...]:
    left = _canonical_scenario(scenario_a)
    right = _canonical_scenario(scenario_b)
    differences: list[ScenarioDifference] = []
    _collect_differences(left, right, (), differences)
    return tuple(differences)


def _canonical_scenario(value: Mapping[str, object]) -> dict[str, object]:
    normalized = normalize_scenario_spec(dict(value), require_explicit_ids=True)
    canonical = {
        key: _thaw_json(item)
        for key, item in normalized.items()
        if key not in {"vehicles", "events"}
    }
    canonical["vehicles"] = {
        vehicle["id"]: {
            key: _thaw_json(item) for key, item in vehicle.items() if key != "id"
        }
        for vehicle in normalized["vehicles"]
    }
    canonical["events"] = {
        event["id"]: {
            key: _thaw_json(item) for key, item in event.items() if key != "id"
        }
        for event in normalized["events"]
    }
    return _sort_json(canonical)


def _snapshot_for_hash(value: Mapping[str, object]) -> dict[str, object]:
    snapshot = _thaw_json(value)
    if not isinstance(snapshot, dict):
        raise ValueError("Observable snapshot must be a mapping.")
    vehicles = snapshot.get("vehicles")
    if not isinstance(vehicles, list):
        raise ValueError("Observable snapshot vehicles must be a list.")
    by_id: dict[str, object] = {}
    for vehicle in vehicles:
        if not isinstance(vehicle, dict):
            raise ValueError("Observable snapshot vehicle must be a mapping.")
        track_id = vehicle.pop("track_id", None)
        if not isinstance(track_id, str) or not track_id or track_id in by_id:
            raise ValueError("Observable snapshot track IDs must be unique.")
        by_id[track_id] = vehicle
    snapshot["vehicles"] = by_id
    return _sort_json(snapshot)


def _collect_differences(
    left: object,
    right: object,
    path: tuple[str, ...],
    output: list[ScenarioDifference],
) -> None:
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            child_path = (*path, key)
            if key not in left:
                output.append(
                    ScenarioDifference(
                        ".".join(child_path), None, right[key], missing_a=True
                    )
                )
            elif key not in right:
                output.append(
                    ScenarioDifference(
                        ".".join(child_path), left[key], None, missing_b=True
                    )
                )
            else:
                _collect_differences(left[key], right[key], child_path, output)
        return
    if left != right:
        output.append(ScenarioDifference(".".join(path), left, right))


def _delete_path(value: dict[str, object], path: str) -> None:
    if not isinstance(path, str) or not path or path != path.strip():
        raise ValueError("Intervention path must be non-empty canonical text.")
    parts = path.split(".")
    current: object = value
    for part in parts[:-1]:
        if not isinstance(current, dict) or part not in current:
            raise ValueError(f"Unknown intervention path: {path}")
        current = current[part]
    if not isinstance(current, dict) or parts[-1] not in current:
        raise ValueError(f"Unknown intervention path: {path}")
    del current[parts[-1]]


def _freeze_json(value: object) -> object:
    if isinstance(value, Mapping):
        return FrozenJsonObject(
            tuple((str(key), _freeze_json(value[key])) for key in sorted(value))
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise ValueError(f"Unsupported observable snapshot value: {type(value).__name__}")


def _thaw_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(value[key]) for key in value}
    if isinstance(value, (list, tuple)):
        return [_thaw_json(item) for item in value]
    return value


def _sort_json(value: object) -> object:
    if isinstance(value, dict):
        return {key: _sort_json(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sort_json(item) for item in value]
    return value


def _require_nonnegative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")


__all__ = [
    "FrozenJsonObject",
    "ScenarioDifference",
    "canonical_scenario_diff",
    "capture_observable_snapshot",
    "nuisance_state_hash",
    "shared_prefix_hash",
]
