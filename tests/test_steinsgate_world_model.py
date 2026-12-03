import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from dilu.driver_agent.driverAgent import DriverAgent
from dilu.foresight.action_generator import generate_candidate_trajectories
from dilu.foresight.branch_pruner import assign_branch_roles, prune_branch_cards, select_analytical_survivor
from dilu.foresight.logged_scene_loader import planner_state_from_logged_scene
from dilu.foresight.logged_scene_eval import load_logged_scene_manifest, run_logged_scene_batch
from dilu.foresight.selector import build_branch_cards_for_logged_scene, select_logged_scene_branch
from dilu.foresight.schemas import (
    BranchCard,
    CandidateTrajectory,
    EgoState,
    ManeuverMasks,
    NeighborState,
    PlannerState,
    TrajectoryPoint,
    WorldModelResponse,
)
from dilu.foresight.summarizer import branch_card_from_world_model_response
from dilu.foresight.world_model_sidecar import invoke_world_model_sidecar


class _SelectionScenarioStub:
    def available_action_ids(self):
        return [0, 1, 2, 3]

    def preferred_fallback_action_id(self):
        return 1

    def action_catalog_with_descriptions(self):
        return {
            0: {"token": "OVERTAKE_LEFT", "description": "OVERTAKE_LEFT - proactive left pass"},
            1: {"token": "KEEP", "description": "KEEP - stay on the current route"},
            2: {"token": "YIELD", "description": "YIELD - reduce progress to preserve safety"},
            3: {"token": "EMERGENCY_BRAKE", "description": "EMERGENCY_BRAKE - hard safety stop"},
        }

    def scenario_family(self):
        return "highway"


def _sample_planner_state(**mask_overrides):
    masks = ManeuverMasks(
        left_available=mask_overrides.get("left_available", True),
        right_available=mask_overrides.get("right_available", True),
        front_blocked=mask_overrides.get("front_blocked", True),
        rear_threat_left=mask_overrides.get("rear_threat_left", False),
        rear_threat_right=mask_overrides.get("rear_threat_right", False),
        emergency_only=mask_overrides.get("emergency_only", False),
    )
    return PlannerState(
        scene_id="scene-001",
        sample_token="sample-001",
        ego_state=EgoState(
            lane_index=1,
            speed_mps=25.0,
            acceleration_mps2=0.0,
            route_heading_deg=0.0,
        ),
        neighbors=(
            NeighborState(
                actor_id="front_same",
                relative_lane=0,
                longitudinal_gap_m=14.0,
                relative_speed_mps=-2.0,
                interaction_role="front",
            ),
            NeighborState(
                actor_id="rear_left",
                relative_lane=-1,
                longitudinal_gap_m=-18.0,
                relative_speed_mps=3.5,
                interaction_role="rear",
            ),
        ),
        masks=masks,
        route_intent="keep_lane",
    )


def _candidate(semantic_action: str, action_id: int) -> CandidateTrajectory:
    return CandidateTrajectory(
        semantic_action=semantic_action,
        action_id=action_id,
        feasible=True,
        infeasible_reason=None,
        points=(
            TrajectoryPoint(t_sec=0.0, longitudinal_m=0.0, lateral_lane_offset=0.0, speed_mps=25.0),
            TrajectoryPoint(t_sec=1.0, longitudinal_m=20.0, lateral_lane_offset=0.0, speed_mps=24.0),
        ),
        target_lane_index=1,
    )


def _response(semantic_action: str, min_clearance: float, overlap: float, progress: float, comfort: float) -> WorldModelResponse:
    return WorldModelResponse(
        scene_id="scene-001",
        sample_token="sample-001",
        semantic_action=semantic_action,
        occupancy_forecast={"grid_shape": [2, 4, 4]},
        free_space_summary={"min_clearance_m": min_clearance, "blocked_corridor": overlap >= 0.5},
        collision_risk_summary={
            "trajectory_overlap_ratio": overlap,
            "likely_crossing_agent_interference": overlap >= 0.35,
        },
        progress_proxy=progress,
        comfort_proxy=comfort,
        backend_metadata={"backend": "unit-test", "forecast_success": True, "latency_sec": 0.1},
    )


class SteinsGateWorldModelTests(unittest.TestCase):
    def test_logged_scene_loader_builds_planner_state_and_sorts_neighbors(self):
        record = {
            "scene_id": "scene-A",
            "sample_token": "token-A",
            "ego": {
                "lane_index": 1,
                "speed_mps": 20.0,
                "acceleration_mps2": 0.0,
                "route_heading_deg": 90.0,
            },
            "neighbors": [
                {"actor_id": "far", "relative_lane": 0, "longitudinal_gap_m": 40.0, "relative_speed_mps": 0.0, "interaction_role": "front"},
                {"actor_id": "near", "relative_lane": -1, "longitudinal_gap_m": 8.0, "relative_speed_mps": -1.0, "interaction_role": "front"},
                {"actor_id": "mid", "relative_lane": 1, "longitudinal_gap_m": -15.0, "relative_speed_mps": 2.0, "interaction_role": "rear"},
            ],
            "masks": {
                "left_available": False,
                "right_available": True,
                "front_blocked": True,
                "rear_threat_left": True,
                "rear_threat_right": False,
                "emergency_only": False,
            },
        }
        planner_state = planner_state_from_logged_scene(record, max_neighbors=2)
        self.assertEqual(planner_state.scene_id, "scene-A")
        self.assertEqual(len(planner_state.neighbors), 2)
        self.assertEqual(planner_state.neighbors[0].actor_id, "near")
        self.assertEqual(planner_state.neighbors[1].actor_id, "mid")
        self.assertFalse(planner_state.masks.left_available)
        self.assertTrue(planner_state.masks.rear_threat_left)

    def test_candidate_generation_masks_infeasible_actions_and_keeps_four_candidates(self):
        planner_state = _sample_planner_state(left_available=False, rear_threat_left=True)
        candidates = generate_candidate_trajectories(planner_state, horizon_sec=2.0, step_sec=1.0)
        self.assertEqual(len(candidates), 4)
        by_action = {candidate.semantic_action: candidate for candidate in candidates}
        self.assertFalse(by_action["OVERTAKE_LEFT"].feasible)
        self.assertEqual(by_action["OVERTAKE_LEFT"].infeasible_reason, "left_lane_unavailable")
        self.assertTrue(by_action["KEEP"].feasible)
        self.assertTrue(by_action["YIELD"].feasible)
        self.assertTrue(by_action["EMERGENCY_BRAKE"].feasible)

    def test_sidecar_client_round_trips_request_and_response(self):
        planner_state = _sample_planner_state()
        candidate = generate_candidate_trajectories(planner_state, horizon_sec=2.0, step_sec=1.0)[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "mock_sidecar.py"
            script_path.write_text(
                textwrap.dedent(
                    """
                    import argparse
                    import json

                    parser = argparse.ArgumentParser()
                    parser.add_argument("--request", required=True)
                    parser.add_argument("--response", required=True)
                    args = parser.parse_args()

                    with open(args.request, "r", encoding="utf-8") as handle:
                        payload = json.load(handle)

                    response = {
                        "scene_id": payload["scene_id"],
                        "sample_token": payload["sample_token"],
                        "semantic_action": payload["semantic_action"],
                        "occupancy_forecast": {"grid_shape": [2, 4, 4]},
                        "free_space_summary": {"min_clearance_m": 12.5, "blocked_corridor": False},
                        "collision_risk_summary": {
                            "trajectory_overlap_ratio": 0.1,
                            "likely_crossing_agent_interference": False,
                        },
                        "progress_proxy": 0.72,
                        "comfort_proxy": 0.81,
                        "backend_metadata": {"backend": "mock-sidecar", "forecast_success": True},
                    }
                    with open(args.response, "w", encoding="utf-8") as handle:
                        json.dump(response, handle)
                    """
                ),
                encoding="utf-8",
            )
            command_template = f'"{sys.executable}" "{script_path}" --request {{request}} --response {{response}}'
            response = invoke_world_model_sidecar(
                planner_state=planner_state,
                candidate=candidate,
                command_template=command_template,
                timeout_sec=10.0,
                artifacts_dir=tmpdir,
            )
        self.assertEqual(response.semantic_action, "KEEP")
        self.assertEqual(response.backend_metadata["backend"], "mock-sidecar")
        self.assertAlmostEqual(response.free_space_summary["min_clearance_m"], 12.5)

    def test_branch_card_summary_uses_world_model_safety_signals(self):
        safe_card = branch_card_from_world_model_response(
            candidate=_candidate("KEEP", 1),
            response=_response("KEEP", min_clearance=14.0, overlap=0.05, progress=0.55, comfort=0.92),
        )
        risky_card = branch_card_from_world_model_response(
            candidate=_candidate("OVERTAKE_LEFT", 0),
            response=_response("OVERTAKE_LEFT", min_clearance=3.5, overlap=0.55, progress=0.8, comfort=0.6),
        )
        self.assertLess(safe_card.risk_score, risky_card.risk_score)
        self.assertGreater(risky_card.progress_score, safe_card.progress_score)
        self.assertIn("clearance", safe_card.compact_summary.lower())

    def test_pruner_assigns_roles_and_prefers_safe_progress(self):
        cards = assign_branch_roles(
            [
                BranchCard(
                    branch_role="",
                    semantic_action="KEEP",
                    action_id=1,
                    feasible=True,
                    risk_score=0.18,
                    progress_score=0.52,
                    comfort_score=0.95,
                    recoverability_score=0.82,
                    compact_summary="keep lane",
                    evidence_refs={},
                    source="world_model",
                ),
                BranchCard(
                    branch_role="",
                    semantic_action="OVERTAKE_LEFT",
                    action_id=0,
                    feasible=True,
                    risk_score=0.12,
                    progress_score=0.83,
                    comfort_score=0.7,
                    recoverability_score=0.76,
                    compact_summary="overtake left",
                    evidence_refs={},
                    source="world_model",
                ),
                BranchCard(
                    branch_role="",
                    semantic_action="YIELD",
                    action_id=2,
                    feasible=True,
                    risk_score=0.22,
                    progress_score=0.44,
                    comfort_score=0.88,
                    recoverability_score=0.84,
                    compact_summary="yield",
                    evidence_refs={},
                    source="world_model",
                ),
                BranchCard(
                    branch_role="",
                    semantic_action="EMERGENCY_BRAKE",
                    action_id=3,
                    feasible=True,
                    risk_score=0.45,
                    progress_score=0.1,
                    comfort_score=0.15,
                    recoverability_score=0.95,
                    compact_summary="brake",
                    evidence_refs={},
                    source="world_model",
                ),
            ]
        )
        shortlisted = prune_branch_cards(cards, shortlist_size=2)
        analytical = select_analytical_survivor(cards)
        by_role = {card.branch_role: card for card in cards}
        self.assertEqual(by_role["alpha"].semantic_action, "KEEP")
        self.assertEqual(by_role["gamma"].semantic_action, "EMERGENCY_BRAKE")
        self.assertEqual(analytical.semantic_action, "OVERTAKE_LEFT")
        self.assertEqual([card.semantic_action for card in shortlisted], ["OVERTAKE_LEFT", "KEEP"])

    @patch("dilu.driver_agent.driverAgent.ChatOpenAI")
    def test_driver_agent_selects_branch_cards_and_records_selected_role(self, _mock_chat_openai):
        os.environ["OPENAI_API_TYPE"] = "ollama"
        os.environ["OLLAMA_CHAT_MODEL"] = "unit-test-model"
        os.environ["OLLAMA_USE_NATIVE_CHAT"] = "false"
        agent = DriverAgent(_SelectionScenarioStub(), verbose=False)
        cards = [
            BranchCard(
                branch_role="alpha",
                semantic_action="KEEP",
                action_id=1,
                feasible=True,
                risk_score=0.18,
                progress_score=0.52,
                comfort_score=0.95,
                recoverability_score=0.82,
                compact_summary="keep lane",
                evidence_refs={},
                source="world_model",
            ),
            BranchCard(
                branch_role="beta",
                semantic_action="OVERTAKE_LEFT",
                action_id=0,
                feasible=True,
                risk_score=0.12,
                progress_score=0.83,
                comfort_score=0.7,
                recoverability_score=0.76,
                compact_summary="overtake left",
                evidence_refs={},
                source="world_model",
            ),
        ]
        with patch.object(agent, "_invoke_response", return_value=(
            "Selected world line: beta\nSelected action id: 0\nRationale: Safe proactive pass.\nResponse to user:#### 0",
            {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18, "token_count_method": "unit", "token_usage_source": "unit"},
        )):
            action, response, prompt = agent.select_from_branch_cards(cards, fallback_card=cards[0], driving_intensions="Reach the goal safely")
        self.assertEqual(action, 0)
        self.assertIn("Selected world line: beta", response)
        self.assertIn("OVERTAKE_LEFT", prompt)
        self.assertEqual(agent.last_decision_meta["selected_branch_role"], "beta")

    @patch("dilu.driver_agent.driverAgent.ChatOpenAI")
    def test_driver_agent_uses_analytical_fallback_when_selector_times_out(self, _mock_chat_openai):
        os.environ["OPENAI_API_TYPE"] = "ollama"
        os.environ["OLLAMA_CHAT_MODEL"] = "unit-test-model"
        os.environ["OLLAMA_USE_NATIVE_CHAT"] = "false"
        agent = DriverAgent(_SelectionScenarioStub(), verbose=False)
        fallback_card = BranchCard(
            branch_role="alpha",
            semantic_action="KEEP",
            action_id=1,
            feasible=True,
            risk_score=0.1,
            progress_score=0.5,
            comfort_score=0.9,
            recoverability_score=0.8,
            compact_summary="keep lane",
            evidence_refs={},
            source="world_model",
        )
        with patch.object(agent, "_invoke_response", side_effect=TimeoutError("selector timeout")):
            action, response, _prompt = agent.select_from_branch_cards([fallback_card], fallback_card=fallback_card)
        self.assertEqual(action, 1)
        self.assertIn("Selector timeout", response)
        self.assertEqual(agent.last_decision_meta["fallback_reason"], "selector_timeout_analytical_fallback")

    def test_logged_scene_selector_uses_heuristic_branch_builder_without_sidecar(self):
        planner_state = _sample_planner_state()
        branch_cards, meta = build_branch_cards_for_logged_scene(
            planner_state,
            sidecar_command=None,
            horizon_sec=2.0,
            step_sec=1.0,
            shortlist_size=2,
        )
        self.assertEqual(meta["branch_source"], "heuristic_fallback")
        self.assertEqual(len(branch_cards), 2)
        self.assertEqual(branch_cards[0].semantic_action, "OVERTAKE_LEFT")

    def test_logged_scene_selector_returns_steinsgate_result_in_analytical_mode(self):
        planner_state = _sample_planner_state()
        result = select_logged_scene_branch(
            planner_state,
            selector_mode="analytical",
            sidecar_command=None,
            horizon_sec=2.0,
            step_sec=1.0,
            shortlist_size=2,
        )
        self.assertEqual(result.selected_worldline_label, "SteinsGate")
        self.assertEqual(result.selected_semantic_action, "OVERTAKE_LEFT")
        self.assertEqual(result.decision_source, "analytical_only")

    def test_logged_scene_batch_runs_in_analytical_mode_from_jsonl_manifest(self):
        scene_record = {
            "scene_id": "scene-A",
            "sample_token": "token-A",
            "ego": {
                "lane_index": 1,
                "speed_mps": 25.0,
                "acceleration_mps2": 0.0,
                "route_heading_deg": 0.0,
            },
            "neighbors": [
                {"actor_id": "front", "relative_lane": 0, "longitudinal_gap_m": 14.0, "relative_speed_mps": -2.0, "interaction_role": "front"},
                {"actor_id": "left_front", "relative_lane": -1, "longitudinal_gap_m": 22.0, "relative_speed_mps": -1.0, "interaction_role": "front"},
            ],
            "masks": {
                "left_available": True,
                "right_available": True,
                "front_blocked": True,
                "rear_threat_left": False,
                "rear_threat_right": False,
                "emergency_only": False,
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = Path(tmpdir) / "scenes.jsonl"
            manifest_path.write_text(json.dumps(scene_record) + "\n", encoding="utf-8")
            records = load_logged_scene_manifest(str(manifest_path))
            payload = run_logged_scene_batch(
                scene_records=records,
                config={"OPENAI_API_TYPE": "ollama", "results_root": tmpdir},
                selector_mode="analytical",
                sidecar_command=None,
                limit=1,
                quiet=True,
            )
        self.assertEqual(payload["scene_count"], 1)
        self.assertEqual(payload["episodes"][0]["selection"]["selected_worldline_label"], "SteinsGate")
        self.assertEqual(payload["episodes"][0]["branch_meta"]["branch_source"], "heuristic_fallback")


if __name__ == "__main__":
    unittest.main()
