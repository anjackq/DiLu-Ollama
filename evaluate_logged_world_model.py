import argparse
import sys

from dilu.foresight.logged_scene_eval import (
    load_logged_scene_manifest,
    run_logged_scene_batch,
    write_logged_scene_batch_result,
)
from dilu.runtime import load_runtime_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SteinsGateDrive on logged scenes with an optional world-model sidecar.")
    parser.add_argument("--config", required=True, help="Path to runtime YAML config.")
    parser.add_argument("--scene-manifest", default=None, help="JSON or JSONL manifest of logged scene records.")
    parser.add_argument("--selector-mode", default=None, choices=["llm", "analytical"], help="Whether to use the LLM selector or the analytical survivor.")
    parser.add_argument("--sidecar-command", default=None, help="Command template containing {request} and {response} placeholders.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on the number of scenes.")
    parser.add_argument("--quiet", action="store_true", help="Reduce runtime logging and disable progress-oriented output.")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_runtime_config(args.config)
    manifest_path = args.scene_manifest or str(config.get("world_model_scene_manifest") or "").strip()
    if not manifest_path:
        parser.error("scene manifest is required via --scene-manifest or world_model_scene_manifest in config")
    selector_mode = args.selector_mode or str(config.get("world_model_selector_mode") or "llm")
    scenes = load_logged_scene_manifest(manifest_path)
    payload = run_logged_scene_batch(
        scene_records=scenes,
        config=config,
        selector_mode=selector_mode,
        sidecar_command=args.sidecar_command,
        limit=args.limit,
        quiet=bool(args.quiet),
    )
    output_path = write_logged_scene_batch_result(payload, results_root=str(config.get("results_root") or "results"))
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
