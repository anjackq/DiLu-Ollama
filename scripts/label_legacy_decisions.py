"""Label every decision of a frozen LLM campaign by deterministic replay."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections.abc import Sequence
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dilu.traffic.criticality_report import summarize_labels  # noqa: E402
from dilu.traffic.legacy_replay import campaign_env_config_map, executed_actions_by_episode, replay_job  # noqa: E402

_EPISODE_KEYS = ("episode_attempt_id", "case_id", "model_slot", "condition_id", "steps", "crashed")
_ROW_KEYS = (
    "model_slot", "condition_id", "case_id", "decision_index", "executed_action",
    "label", "idle_suboptimal", "regret_executed", "regret_idle",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True, help="Path to a frozen llm_campaign directory.")
    parser.add_argument("--models", default="", help="Comma-separated model slots (default: all).")
    parser.add_argument("--conditions", default="", help="Comma-separated condition ids (default: all).")
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out", type=Path, required=True, help="Per-decision CSV; summary.json is written next to it.")
    return parser


def _wanted(value: str, selection: str) -> bool:
    return not selection or value in {item.strip() for item in selection.split(",")}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    campaign = args.campaign.resolve()
    manifest = json.loads((campaign / "campaign_manifest.json").read_text(encoding="utf-8"))
    env_map = campaign_env_config_map(manifest)
    case_path = campaign.parents[2] / manifest["manifest"]["case_path"]
    cases = {c["case_id"]: c for c in json.loads(case_path.read_text(encoding="utf-8"))["cases"]}
    actions = executed_actions_by_episode(campaign / "traces" / "decision_traces.jsonl")
    episodes = [json.loads(line) for line in (campaign / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if line]
    jobs = [
        ({k: e[k] for k in _EPISODE_KEYS}, cases[e["case_id"]], env_map, actions[e["episode_attempt_id"]])
        for e in episodes
        if _wanted(e["model_slot"], args.models) and _wanted(e["condition_id"], args.conditions)
        and e["episode_attempt_id"] in actions
    ]
    with Pool(args.processes) as pool:
        results = pool.map(replay_job, jobs, chunksize=1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_ROW_KEYS)
        writer.writeheader()
        for result in results:
            if not result["mismatch"]:
                writer.writerows(result["rows"])

    summary = []
    groups = sorted({(r["episode"]["model_slot"], r["episode"]["condition_id"]) for r in results})
    for model, condition in groups:
        group = [r for r in results if (r["episode"]["model_slot"], r["episode"]["condition_id"]) == (model, condition)]
        kept = [r for r in group if not r["mismatch"]]
        labels = [label for r in kept for label in r["labels"]]
        chosen = [action for r in kept for action in r["chosen"]]
        stats = summarize_labels(labels, chosen)
        idle_regret = [row["regret_idle"] for r in kept for row in r["rows"]]
        summary.append({
            "model_slot": model,
            "condition_id": condition,
            "episodes": len(group),
            "replay_mismatch": len(group) - len(kept),
            "mean_regret_idle": float(np.mean(idle_regret)) if idle_regret else None,
            **stats,
        })
    (args.out.parent / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("| model | cond | episodes | mismatch | decisions | safety-crit | idle-suboptimal | safe on safety-crit | "
          "correct deviation | regret (executed) | regret (idle) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in summary:
        d20 = s["by_delta"][20.0]
        fmt = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
        print(f"| {s['model_slot']} | {s['condition_id']} | {s['episodes']} | {s['replay_mismatch']} | "
              f"{s['n_decisions']} | {d20['label_counts']['safety_critical']} | {fmt(d20['idle_suboptimal_share'])} | "
              f"{fmt(s['safe_action_rate_on_safety_critical'])} | {fmt(s['correct_deviation_rate_on_idle_suboptimal'])} | "
              f"{fmt(s['mean_regret'])} | {fmt(s['mean_regret_idle'])} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
