import os
import json
import re
import textwrap
import time
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from rich import print
from typing import List, TYPE_CHECKING
import requests

# UPDATED IMPORTS
from langchain_openai import AzureChatOpenAI, ChatOpenAI
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:
    ChatGoogleGenerativeAI = None
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_community.callbacks import OpenAICallbackHandler

from dilu.scenario.envScenario import EnvScenario
from dilu.runtime.energy_monitor import estimate_generated_tokens
from dilu.runtime.token_usage import (
    combine_token_usage_records,
    build_token_usage_record_from_langchain_message,
    build_token_usage_record_from_ollama_native_payload,
    build_whitespace_estimate_token_usage,
)

if TYPE_CHECKING:
    from dilu.foresight.schemas import BranchCard

delimiter = "####"
ACTION_RECOVERY_PATTERN = re.compile(r"Response to user:\s*\#{4}\s*(?:<[^>]+>\s*)?(-?\d+)\s*$", re.IGNORECASE | re.MULTILINE)
ACTION_ANYWHERE_PATTERN = re.compile(r"\b-?\d+\b")
WORLDLINE_ROLE_PATTERN = re.compile(r"Selected world line:\s*([A-Za-z0-9_\-]+)", re.IGNORECASE)


def _content_to_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = []
        for part in content:
            if isinstance(part, str):
                chunks.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if text is not None:
                    chunks.append(str(text))
                else:
                    chunks.append(str(part))
            else:
                text = getattr(part, "text", None)
                chunks.append(str(text) if text is not None else str(part))
        return "".join(chunks)
    return str(content)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
        return value if value > 0 else default
    except Exception:
        return default


def _is_timeout_exception(exc: Exception) -> bool:
    return isinstance(exc, (TimeoutError, requests.Timeout))


def _normalize_ollama_think_mode(raw: str) -> str:
    mode = str(raw or "auto").strip().lower()
    if mode in {"think", "true", "on", "1"}:
        return "think"
    if mode in {"no_think", "nothink", "no-think", "false", "off", "0"}:
        return "no_think"
    return "auto"


def _ollama_native_chat_url(api_base: str) -> str:
    base = (api_base or "http://localhost:11434/v1").strip()
    if base.endswith("/"):
        base = base[:-1]
    parsed = urlparse(base)
    normalized_path = parsed.path.rstrip("/")
    if normalized_path.endswith("/v1"):
        root_path = normalized_path[:-3]
    elif normalized_path == "/v1":
        root_path = ""
    else:
        root_path = normalized_path
    if not root_path.endswith("/"):
        root_path += "/"
    return f"{parsed.scheme}://{parsed.netloc}{root_path}api/chat"


def _ollama_model_maybe_supports_think(model_name: str) -> bool:
    name = str(model_name or "").strip().lower()
    if not name:
        return False
    # Allow obvious reasoning-oriented models to try native think mode.
    reasoning_markers = (
        "deepseek-r1",
        "qwen",
        "qwen2",
        "qwen2.5",
        "qwen3",
        "qwen3.5",
        "reason",
        "reasoning",
        "qwq",
        "think",
    )
    if any(marker in name for marker in reasoning_markers):
        return True
    # Conservative default for general instruct/base families.
    non_reasoning_prefixes = ("llama", "llama3", "llama3.1", "llama3.2", "mistral", "gemma")
    if any(name.startswith(prefix) for prefix in non_reasoning_prefixes):
        return False
    return False


def _ollama_role_from_message(msg) -> str:
    if isinstance(msg, SystemMessage):
        return "system"
    if isinstance(msg, AIMessage):
        return "assistant"
    return "user"
# ... (Keep example_message and example_answer variables as they are in original) ...
example_message = textwrap.dedent(f"""\
        {delimiter} Driving scenario description:
        You are driving on a road with 4 lanes, and you are currently driving in the second lane from the left. Your speed is 25.00 m/s, acceleration is 0.00 m/s^2, and lane position is 363.14 m. 
        There are other vehicles driving around you, and below is their basic information:
        - Vehicle `912` is driving on the same lane of you and is ahead of you. The speed of it is 23.30 m/s, acceleration is 0.00 m/s^2, and lane position is 382.33 m.
        - Vehicle `864` is driving on the lane to your right and is ahead of you. The speed of it is 21.30 m/s, acceleration is 0.00 m/s^2, and lane position is 373.74 m.
        - Vehicle `488` is driving on the lane to your left and is ahead of you. The speed of it is 23.61 $m/s$, acceleration is 0.00 $m/s^2$, and lane position is 368.75 $m$.

        {delimiter} Your available actions:
        IDLE - remain in the current lane with current speed Action_id: 1
        Turn-left - change lane to the left of the current lane Action_id: 0
        Turn-right - change lane to the right of the current lane Action_id: 2
        Acceleration - accelerate the vehicle Action_id: 3
        Deceleration - decelerate the vehicle Action_id: 4
        """)
example_answer = textwrap.dedent(f"""\
        **Step-by-Step Explanation:**
        1. **Safety Check:** The vehicle directly ahead in my lane (Vehicle 912) is only 19.19 meters away (382.33m - 363.14m), which is under the 25m safety buffer. It is also traveling slower than me (23.30 m/s vs 25.00 m/s). This presents an immediate collision risk.
        2. **Efficiency Consideration:** My current speed is 25.00 m/s, which is close to the 28 m/s target, but safety supersedes efficiency. Accelerating or maintaining speed will cause a rear-end collision.
        3. **Lane Change Feasibility:** Changing lanes is not safe. The left lane is blocked by Vehicle 488 (only 5.61m ahead), and the right lane is blocked by Vehicle 864 (only 10.6m ahead). Both are too close to attempt a safe lane change.
        4. **Conclusion:** Since I cannot safely maintain speed, accelerate, or change lanes due to surrounding traffic, I must decelerate to avoid crashing into Vehicle 912.

        **Answer:**
        Reasoning: The lead car in my lane is critically close (under 25m) and slower, and adjacent lanes are blocked, mandating immediate deceleration.
        Response to user:{delimiter} 4
        """)


class DriverAgent:
    def __init__(
            self, sce: EnvScenario,
            temperature: float = 0, verbose: bool = False
    ) -> None:
        self.sce = sce
        self.verbose = bool(verbose)
        self.quiet_mode = _env_bool("DILU_QUIET_MODE", False)
        self.oai_api_type = os.getenv("OPENAI_API_TYPE")
        self.decision_timeout_sec = _env_float("DILU_DECISION_TIMEOUT_SEC", 60.0)
        # For local Ollama models, invoke mode avoids long stream stalls on small models.
        default_streaming = self.oai_api_type != "ollama"
        self.use_streaming = _env_bool("DILU_USE_STREAMING", default_streaming)
        self.enable_checker_llm = _env_bool("DILU_ENABLE_CHECKER_LLM", True)
        max_tokens_default = 2000
        self.max_tokens = int(os.getenv("DILU_MAX_OUTPUT_TOKENS", str(max_tokens_default)))
        self.ollama_use_native_chat = _env_bool("OLLAMA_USE_NATIVE_CHAT", True)
        self.ollama_think_mode = _normalize_ollama_think_mode(os.getenv("OLLAMA_THINK_MODE", "auto"))
        self.ollama_native_chat_timeout_sec = _env_float("OLLAMA_NATIVE_CHAT_TIMEOUT_SEC", self.decision_timeout_sec)
        self.ollama_chat_url = _ollama_native_chat_url(os.getenv("OLLAMA_API_BASE", "http://localhost:11434/v1"))
        self.ollama_model_name = os.getenv("OLLAMA_CHAT_MODEL")
        self.ollama_api_key = os.getenv("OLLAMA_API_KEY", "ollama")
        self.ollama_native_think_supported = None
        self.ollama_native_timed_out = False
        self.ollama_model_think_heuristic = _ollama_model_maybe_supports_think(self.ollama_model_name)
        self.ollama_think_downgrade_noted = False
        self.last_ollama_transport = "provider_default"
        self.last_ollama_effective_think_mode = self.ollama_think_mode
        self.last_ollama_native_retry_used = False
        self.last_ollama_native_timeout = False
        self.last_ollama_native_timeout_short_circuit = False
        self.last_decision_meta = {
            "timed_out": False,
            "used_fallback": False,
            "fallback_reason": None,
            "parse_mode": "unknown",
            "checker_used": False,
            "selected_action": None,
            "selected_branch_role": None,
            "decision_elapsed_sec": 0.0,
            "ollama_transport": None,
            "ollama_requested_think_mode": None,
            "ollama_effective_think_mode": None,
            "ollama_native_retry_used": False,
            "ollama_native_timeout": False,
            "ollama_native_timeout_short_circuit": False,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "token_count_method": None,
            "token_usage_source": None,
        }
        if self.oai_api_type == "azure":
            self._log_info("Using Azure Chat API")
            self.llm = AzureChatOpenAI(
                callbacks=[
                    OpenAICallbackHandler()
                ],
                deployment_name=os.getenv("AZURE_CHAT_DEPLOY_NAME"),
                temperature=temperature,
                max_tokens=self.max_tokens,
                request_timeout=self.decision_timeout_sec,
                streaming=self.use_streaming,
            )
        elif self.oai_api_type == "openai":
            self._log_info("Use OpenAI API")
            self.llm = ChatOpenAI(
                temperature=temperature,
                callbacks=[
                    OpenAICallbackHandler()
                ],
                model_name=os.getenv("OPENAI_CHAT_MODEL"),
                max_tokens=self.max_tokens,
                request_timeout=self.decision_timeout_sec,
                streaming=self.use_streaming,
            )
        # [ADD] Added support for local Ollama models
        elif self.oai_api_type == "ollama":
            model_name = self.ollama_model_name
            api_base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434/v1")
            api_key = self.ollama_api_key

            if not model_name:
                raise ValueError("OLLAMA_CHAT_MODEL is not configured.")

            self._log_info(f"Using Local Ollama API: {model_name} at {api_base}")
            if self.ollama_use_native_chat:
                effective_mode = self._get_ollama_effective_think_mode()
                self._log_info(
                    f"[yellow]DriverAgent Ollama mode: native /api/chat | think_mode={self.ollama_think_mode} | effective={effective_mode}[/yellow]"
                )

            # Keep OpenAI-compatible client as fallback for native failures.
            self.llm = ChatOpenAI(
                temperature=temperature,
                model_name=model_name,
                openai_api_base=api_base,  # or base_url for newer langchain versions
                openai_api_key=api_key,
                max_tokens=self.max_tokens,
                request_timeout=self.decision_timeout_sec,
                streaming=self.use_streaming,
            )
        elif self.oai_api_type == "gemini":
            if ChatGoogleGenerativeAI is None:
                raise ImportError(
                    "Gemini support requires 'langchain-google-genai'. Install with: pip install langchain-google-genai"
                )
            model_name = os.getenv("GEMINI_CHAT_MODEL")
            api_key = os.getenv("GEMINI_API_KEY")
            if not model_name:
                raise ValueError("GEMINI_CHAT_MODEL is not configured.")
            if not api_key:
                raise ValueError("GEMINI_API_KEY is not configured.")
            self._log_info(f"Using Gemini API: {model_name}")
            self.llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                temperature=temperature,
                max_output_tokens=self.max_tokens,
                timeout=self.decision_timeout_sec,
            )
        else:
            raise ValueError(f"Unknown OPENAI_API_TYPE: {self.oai_api_type}")

    @property
    def _step_logs_enabled(self) -> bool:
        return self.verbose and (not self.quiet_mode)

    def _log_info(self, message: str) -> None:
        if not self.quiet_mode:
            print(message)

    def _log_step(self, message: str, *, end: str = "\n", flush: bool = False) -> None:
        if self._step_logs_enabled:
            print(message, end=end, flush=flush)

    def _log_warn(self, message: str) -> None:
        print(message)

    def _log_error(self, message: str) -> None:
        print(message)

    def set_ollama_native_chat_timeout_sec(self, timeout_sec: float) -> float:
        timeout_sec = max(1.0, float(timeout_sec))
        self.ollama_native_chat_timeout_sec = timeout_sec
        os.environ["OLLAMA_NATIVE_CHAT_TIMEOUT_SEC"] = str(timeout_sec)
        # Allow the next decision to re-attempt native chat using the updated timeout.
        self.ollama_native_timed_out = False
        return timeout_sec

    def set_decision_timeout_sec(self, timeout_sec: float) -> float:
        timeout_sec = max(1.0, float(timeout_sec))
        self.decision_timeout_sec = timeout_sec
        os.environ["DILU_DECISION_TIMEOUT_SEC"] = str(timeout_sec)
        try:
            if hasattr(self.llm, "request_timeout"):
                setattr(self.llm, "request_timeout", timeout_sec)
            if hasattr(self.llm, "timeout"):
                setattr(self.llm, "timeout", timeout_sec)
        except Exception:
            pass
        return timeout_sec

    def _valid_action_ids(self) -> List[int]:
        try:
            return sorted(int(action_id) for action_id in self.sce.available_action_ids())
        except Exception:
            return [0, 1, 2, 3, 4]

    def _fallback_action_id(self) -> int:
        try:
            return int(self.sce.preferred_fallback_action_id())
        except Exception:
            valid = self._valid_action_ids()
            return 4 if 4 in valid else valid[0]

    def _action_descriptions(self) -> dict[int, dict[str, str]]:
        try:
            return self.sce.action_catalog_with_descriptions()
        except Exception:
            return {}

    def _allowed_action_text(self) -> str:
        return ", ".join(str(action_id) for action_id in self._valid_action_ids())

    def _action_table_markdown(self) -> str:
        rows = ["| Action_id | Action Description |", "|-----------|--------------------|"]
        action_descriptions = self._action_descriptions()
        for action_id in self._valid_action_ids():
            description = action_descriptions.get(int(action_id), {}).get("description", f"Action {action_id}")
            rows.append(f"| {action_id} | {description} |")
        return "\n".join(rows)

    def _is_valid_action_id(self, value: int) -> bool:
        return int(value) in set(self._valid_action_ids())

    def _extract_valid_action_from_text(self, text: str) -> int:
        try:
            value = int(str(text).strip())
            if self._is_valid_action_id(value):
                return value
        except Exception:
            pass

        recovered = ACTION_RECOVERY_PATTERN.findall(text or "")
        for token in reversed(recovered):
            value = int(token)
            if self._is_valid_action_id(value):
                return value

        matches = ACTION_ANYWHERE_PATTERN.findall(text or "")
        for token in reversed(matches):
            value = int(token)
            if self._is_valid_action_id(value):
                return value

        raise ValueError("No valid action id found in text")

    def _build_system_message(self, fallback_action_id: int) -> str:
        scenario_family = getattr(self.sce, "scenario_family", lambda: "highway")()
        allowed_actions = self._allowed_action_text()
        if scenario_family == "intersection":
            drive_logic = textwrap.dedent(f"""\
            ### DRIVE LOGIC:
            1. SAFETY: Avoid entering a conflict zone unless the gap is clearly safe. If uncertain, use the safer slower action when available.
            2. PROGRESS: Once a safe gap exists, continue through the intersection without unnecessary hesitation.
            3. NO LANE CHANGES: Treat this as a longitudinal-only decision problem. Do not invent lane changes.
            4. EFFICIENCY: Prefer smooth progress, but only after safety is satisfied.
            """)
            step3 = "3. **Gap Acceptance:** [Analyze whether it is safe to continue, hold speed, or slow down]"
        elif scenario_family == "merge":
            drive_logic = textwrap.dedent(f"""\
            ### DRIVE LOGIC:
            1. SAFETY: Maintain a safe gap to nearby traffic and avoid forcing a merge.
            2. MERGE PROGRESS: If a safe mainline gap exists, prioritize merging smoothly into the target lane.
            3. NO-UNNECESSARY-BRAKING: Avoid full hesitation when a safe merge opportunity is already present.
            4. EFFICIENCY: Preserve stable speed and lane control while completing the merge.
            """)
            step3 = "3. **Merge Feasibility:** [Analyze whether a safe merge gap exists and whether lane change is necessary now]"
        else:
            drive_logic = textwrap.dedent(f"""\
            ### DRIVE LOGIC:
            1. SAFETY: If a lead car is closer than 25m and your speed is higher, you should prefer the safer slower action when available.
            2. NO-UNNECESSARY-LANE-CHANGE: If the lead car in your current lane is not slower than you (or not close enough to block you), do not change lane just for preference.
            3. EFFICIENCY: Maintain a brisk but safe cruising speed.
            4. TRAFFIC RULE (RIGHT-HAND TRAFFIC): Prefer overtaking from the LEFT lane when overtaking is necessary and safe.
            """)
            step3 = "3. **Lane Change Feasibility:** [Analyze if changing lanes is safe or necessary]"

        return textwrap.dedent(f"""\
        You are an autonomous driving decision module. You must strictly follow a Chain of Thought reasoning process before making a decision.

        {drive_logic}
        You MUST format your response EXACTLY like this, using these exact headings:

        **Step-by-Step Explanation:**
        1. **Safety Check:** [Analyze the nearest relevant traffic and collision risk]
        2. **Efficiency Consideration:** [Analyze whether you should maintain, increase, or reduce speed]
        {step3}
        4. **Conclusion:** [Summarize the best course of action]

        **Answer:**
        Reasoning: [1-sentence summary of the conclusion]
        Response to user:{delimiter} {fallback_action_id}

        IMPORTANT:
        - Output one real integer action id from: {allowed_actions}
        - Do NOT output angle brackets like <Action_id_integer>.
        """)

    def _build_branch_selector_system_message(self, fallback_action_id: int) -> str:
        allowed_actions = self._allowed_action_text()
        return textwrap.dedent(f"""\
        You are selecting the safest robust world line for an autonomous driving planner.

        Return exactly four lines:
        Selected world line: <branch_role>
        Selected action id: <action_id>
        Rationale: <one short sentence>
        Response to user:{delimiter} <action_id>

        IMPORTANT:
        - Choose one real action id from: {allowed_actions}
        - Use the branch_role exactly as provided in the candidate list.
        - Do not add any extra headings or analysis outside the four lines.
        - If two options are close, prefer the lower-risk branch.
        - Fallback action id if selection fails: {fallback_action_id}
        """)

    def _extract_branch_role_from_text(self, text: str) -> str | None:
        match = WORLDLINE_ROLE_PATTERN.search(text or "")
        if not match:
            return None
        branch_role = str(match.group(1) or "").strip()
        return branch_role or None

    def _run_with_timeout(self, fn, *args):
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(fn, *args)
        try:
            return future.result(timeout=self.decision_timeout_sec)
        except FuturesTimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"Decision timeout after {self.decision_timeout_sec:.1f}s") from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _invoke_response(self, messages) -> str:
        if self.oai_api_type == "ollama" and self.ollama_use_native_chat:
            content, _thinking, usage = self._ollama_native_invoke(messages)
            return content, usage
        response = self._run_with_timeout(self.llm.invoke, messages)
        return _content_to_text(getattr(response, "content", "")), build_token_usage_record_from_langchain_message(response)

    def _stream_response(self, messages) -> str:
        if self.oai_api_type == "ollama" and self.ollama_use_native_chat:
            content, _thinking, usage = self._ollama_native_stream(messages)
            return content, usage

        def _collect_stream(msgs):
            chunks = []
            token_usage = None
            for chunk in self.llm.stream(msgs):
                chunk_text = _content_to_text(getattr(chunk, "content", ""))
                if chunk_text:
                    chunks.append(chunk_text)
                    self._log_step(chunk_text, end="", flush=True)
                chunk_usage = build_token_usage_record_from_langchain_message(chunk)
                if chunk_usage is not None:
                    token_usage = chunk_usage
            return "".join(chunks), token_usage

        return self._run_with_timeout(_collect_stream, messages)

    def _to_ollama_messages(self, messages) -> list:
        payload_messages = []
        for msg in messages:
            payload_messages.append(
                {
                    "role": _ollama_role_from_message(msg),
                    "content": _content_to_text(getattr(msg, "content", "")),
                }
            )
        return payload_messages

    def _get_ollama_effective_think_mode(self) -> str:
        mode = self.ollama_think_mode
        if mode != "think":
            return mode
        if self.ollama_native_think_supported is False:
            return "auto"
        if self.ollama_native_think_supported is True:
            return "think"
        if not self.ollama_model_think_heuristic:
            self.ollama_native_think_supported = False
            if not self.ollama_think_downgrade_noted:
                self._log_warn(
                    f"[yellow]Native Ollama think flag is likely unsupported for {self.ollama_model_name}. "
                    "Using effective think_mode=auto.[/yellow]"
                )
                self.ollama_think_downgrade_noted = True
            return "auto"
        return "think"

    def _apply_ollama_think_mode(self, payload: dict, mode: str | None = None) -> dict:
        mode = _normalize_ollama_think_mode(mode or self._get_ollama_effective_think_mode())
        if mode == "think":
            payload["think"] = True
        elif mode == "no_think":
            payload["think"] = False
        return payload

    def _ollama_request_headers(self) -> dict:
        return {"Authorization": f"Bearer {self.ollama_api_key}"}

    def _effective_ollama_native_timeout_sec(self) -> float:
        # Decision timeout is the hard cap in timeout-only policy mode.
        return max(1.0, min(float(self.decision_timeout_sec), float(self.ollama_native_chat_timeout_sec)))

    def _ollama_native_invoke_once(self, messages, think_mode: str):
        payload = {
            "model": self.ollama_model_name,
            "messages": self._to_ollama_messages(messages),
            "stream": False,
        }
        payload = self._apply_ollama_think_mode(payload, mode=think_mode)
        response = requests.post(
            self.ollama_chat_url,
            json=payload,
            headers=self._ollama_request_headers(),
            timeout=self._effective_ollama_native_timeout_sec(),
        )
        response.raise_for_status()
        data = response.json()
        msg = data.get("message", {}) or {}
        return (
            _content_to_text(msg.get("content", "")),
            _content_to_text(msg.get("thinking", "")),
            build_token_usage_record_from_ollama_native_payload(data),
        )

    def _ollama_native_stream_once(self, messages, think_mode: str):
        payload = {
            "model": self.ollama_model_name,
            "messages": self._to_ollama_messages(messages),
            "stream": True,
        }
        payload = self._apply_ollama_think_mode(payload, mode=think_mode)
        content_chunks = []
        thinking_chunks = []
        final_usage = None
        with requests.post(
            self.ollama_chat_url,
            json=payload,
            headers=self._ollama_request_headers(),
            timeout=self._effective_ollama_native_timeout_sec(),
            stream=True,
        ) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines():
                if not raw_line:
                    continue
                try:
                    line = raw_line.decode("utf-8")
                    data = json.loads(line)
                except Exception:
                    continue
                msg = data.get("message", {}) or {}
                chunk_text = _content_to_text(msg.get("content", ""))
                chunk_thinking = _content_to_text(msg.get("thinking", ""))
                if chunk_text:
                    content_chunks.append(chunk_text)
                    self._log_step(chunk_text, end="", flush=True)
                if chunk_thinking:
                    thinking_chunks.append(chunk_thinking)
                if data.get("done"):
                    final_usage = build_token_usage_record_from_ollama_native_payload(data)
                    break
        return "".join(content_chunks), "".join(thinking_chunks), final_usage

    def _ollama_native_invoke(self, messages):
        requested_mode = self.ollama_think_mode
        effective_mode = self._get_ollama_effective_think_mode()
        if self.ollama_native_timed_out:
            self.last_ollama_transport = "native_timeout_short_circuit"
            self.last_ollama_effective_think_mode = effective_mode
            self.last_ollama_native_retry_used = False
            self.last_ollama_native_timeout = True
            self.last_ollama_native_timeout_short_circuit = True
            raise TimeoutError(
                f"Native Ollama timeout short-circuit active for {self.ollama_model_name}"
            )
        self.last_ollama_transport = "native"
        self.last_ollama_effective_think_mode = effective_mode
        self.last_ollama_native_retry_used = False
        self.last_ollama_native_timeout = False
        self.last_ollama_native_timeout_short_circuit = False
        try:
            result = self._run_with_timeout(self._ollama_native_invoke_once, messages, effective_mode)
            if effective_mode == "think":
                self.ollama_native_think_supported = True
            return result
        except Exception as exc:
            if _is_timeout_exception(exc):
                self.ollama_native_timed_out = True
                self.last_ollama_transport = "native_timeout"
                self.last_ollama_native_timeout = True
                self._log_warn(
                    f"[yellow]Native Ollama chat timed out for {self.ollama_model_name}. "
                    "Skipping /v1 retry and using timeout safety fallback.[/yellow]"
                )
                raise TimeoutError(str(exc))
            if requested_mode == "think" and effective_mode == "think" and isinstance(exc, requests.HTTPError):
                self.ollama_native_think_supported = False
                self.last_ollama_native_retry_used = True
                self.last_ollama_effective_think_mode = "auto"
                self._log_warn(
                    f"[yellow]Native Ollama rejected think=true for {self.ollama_model_name}. "
                    "Retrying without think flag.[/yellow]"
                )
                try:
                    result = self._run_with_timeout(self._ollama_native_invoke_once, messages, "auto")
                    if not self.ollama_think_downgrade_noted:
                        self._log_warn(
                            f"[yellow]Native Ollama continuing with effective think_mode=auto for "
                            f"{self.ollama_model_name}.[/yellow]"
                        )
                        self.ollama_think_downgrade_noted = True
                    return result
                except Exception as retry_exc:
                    if _is_timeout_exception(retry_exc):
                        self.ollama_native_timed_out = True
                        self.last_ollama_transport = "native_timeout"
                        self.last_ollama_native_timeout = True
                        self._log_warn(
                            f"[yellow]Native Ollama retry without think timed out for {self.ollama_model_name}. "
                            "Skipping /v1 retry and using timeout safety fallback.[/yellow]"
                        )
                        raise TimeoutError(str(retry_exc))
                    self.last_ollama_transport = "openai_compat_fallback"
                    self._log_warn(
                        f"[yellow]Native Ollama retry without think failed ({type(retry_exc).__name__}). "
                        "Falling back to OpenAI-compatible path.[/yellow]"
                    )
                    response = self._run_with_timeout(self.llm.invoke, messages)
                    return (
                        _content_to_text(getattr(response, "content", "")),
                        "",
                        build_token_usage_record_from_langchain_message(response),
                    )
            self.last_ollama_transport = "openai_compat_fallback"
            self._log_warn(
                f"[yellow]Native Ollama chat failed ({type(exc).__name__}). Falling back to OpenAI-compatible path.[/yellow]"
            )
            response = self._run_with_timeout(self.llm.invoke, messages)
            return (
                _content_to_text(getattr(response, "content", "")),
                "",
                build_token_usage_record_from_langchain_message(response),
            )

    def _ollama_native_stream(self, messages):
        requested_mode = self.ollama_think_mode
        effective_mode = self._get_ollama_effective_think_mode()
        if self.ollama_native_timed_out:
            self.last_ollama_transport = "native_timeout_short_circuit"
            self.last_ollama_effective_think_mode = effective_mode
            self.last_ollama_native_retry_used = False
            self.last_ollama_native_timeout = True
            self.last_ollama_native_timeout_short_circuit = True
            raise TimeoutError(
                f"Native Ollama timeout short-circuit active for {self.ollama_model_name}"
            )
        self.last_ollama_transport = "native"
        self.last_ollama_effective_think_mode = effective_mode
        self.last_ollama_native_retry_used = False
        self.last_ollama_native_timeout = False
        self.last_ollama_native_timeout_short_circuit = False
        try:
            result = self._run_with_timeout(self._ollama_native_stream_once, messages, effective_mode)
            if effective_mode == "think":
                self.ollama_native_think_supported = True
            return result
        except Exception as exc:
            if _is_timeout_exception(exc):
                self.ollama_native_timed_out = True
                self.last_ollama_transport = "native_timeout"
                self.last_ollama_native_timeout = True
                self._log_warn(
                    f"[yellow]Native Ollama stream timed out for {self.ollama_model_name}. "
                    "Skipping /v1 retry and using timeout safety fallback.[/yellow]"
                )
                raise TimeoutError(str(exc))
            if requested_mode == "think" and effective_mode == "think" and isinstance(exc, requests.HTTPError):
                self.ollama_native_think_supported = False
                self.last_ollama_native_retry_used = True
                self.last_ollama_effective_think_mode = "auto"
                self._log_warn(
                    f"[yellow]Native Ollama rejected think=true for {self.ollama_model_name}. "
                    "Retrying without think flag.[/yellow]"
                )
                try:
                    result = self._run_with_timeout(self._ollama_native_stream_once, messages, "auto")
                    if not self.ollama_think_downgrade_noted:
                        self._log_warn(
                            f"[yellow]Native Ollama continuing with effective think_mode=auto for "
                            f"{self.ollama_model_name}.[/yellow]"
                        )
                        self.ollama_think_downgrade_noted = True
                    return result
                except Exception as retry_exc:
                    if _is_timeout_exception(retry_exc):
                        self.ollama_native_timed_out = True
                        self.last_ollama_transport = "native_timeout"
                        self.last_ollama_native_timeout = True
                        self._log_warn(
                            f"[yellow]Native Ollama stream retry without think timed out for {self.ollama_model_name}. "
                            "Skipping /v1 retry and using timeout safety fallback.[/yellow]"
                        )
                        raise TimeoutError(str(retry_exc))
                    self.last_ollama_transport = "openai_compat_fallback"
                    self._log_warn(
                        f"[yellow]Native Ollama retry without think failed ({type(retry_exc).__name__}). "
                        "Falling back to OpenAI-compatible stream.[/yellow]"
                    )

                    def _collect_stream(msgs):
                        chunks = []
                        token_usage = None
                        for chunk in self.llm.stream(msgs):
                            chunk_text = _content_to_text(getattr(chunk, "content", ""))
                            if chunk_text:
                                chunks.append(chunk_text)
                                self._log_step(chunk_text, end="", flush=True)
                            chunk_usage = build_token_usage_record_from_langchain_message(chunk)
                            if chunk_usage is not None:
                                token_usage = chunk_usage
                        return "".join(chunks), token_usage

                    content, usage = self._run_with_timeout(_collect_stream, messages)
                    return content, "", usage
            self.last_ollama_transport = "openai_compat_fallback"
            self._log_warn(
                f"[yellow]Native Ollama stream failed ({type(exc).__name__}). Falling back to OpenAI-compatible stream.[/yellow]"
            )

            def _collect_stream(msgs):
                chunks = []
                token_usage = None
                for chunk in self.llm.stream(msgs):
                    chunk_text = _content_to_text(getattr(chunk, "content", ""))
                    if chunk_text:
                        chunks.append(chunk_text)
                        self._log_step(chunk_text, end="", flush=True)
                    chunk_usage = build_token_usage_record_from_langchain_message(chunk)
                    if chunk_usage is not None:
                        token_usage = chunk_usage
                return "".join(chunks), token_usage

            content, usage = self._run_with_timeout(_collect_stream, messages)
            return content, "", usage

    def few_shot_decision(self, scenario_description: str = "Not available", previous_decisions: str = "Not available",
                          available_actions: str = "Not available", driving_intensions: str = "Not available",
                          fewshot_messages: List[str] = None, fewshot_answers: List[str] = None):
        # for template usage refer to: https://python.langchain.com/docs/modules/model_io/prompts/prompt_templates/
        fallback_action_id = self._fallback_action_id()
        valid_action_ids = self._valid_action_ids()
        system_message = self._build_system_message(fallback_action_id)

        human_message = f"""\
        Above messages are some examples of how you make a decision successfully in the past. Those scenarios are similar to the current scenario. You should refer to those examples to make a decision for the current scenario. 

        Here is the current scenario:
        {delimiter} Driving scenario description:
        {scenario_description}
        {delimiter} Driving Intensions:
        {driving_intensions}
        {delimiter} Available actions:
        {available_actions}

        You can stop reasoning once you have a valid action to take. 
        """
        human_message = human_message.replace("        ", "")

        if fewshot_messages is None:
            raise ValueError("fewshot_message is None")
        messages = [
            SystemMessage(content=system_message),
            # HumanMessage(content=example_message),
            # AIMessage(content=example_answer),
        ]
        for i in range(len(fewshot_messages)):
            messages.append(
                HumanMessage(content=fewshot_messages[i])
            )
            messages.append(
                AIMessage(content=fewshot_answers[i])
            )
        messages.append(
            HumanMessage(content=human_message)
        )
        # print("fewshot number:", (len(messages) - 2)/2)
        start_time = time.time()
        decision_meta = {
            "timed_out": False,
            "used_fallback": False,
            "fallback_reason": None,
            "parse_mode": "direct",
            "checker_used": False,
            "selected_action": None,
            "selected_branch_role": None,
            "decision_elapsed_sec": 0.0,
            "ollama_transport": None,
            "ollama_requested_think_mode": self.ollama_think_mode if self.oai_api_type == "ollama" else None,
            "ollama_effective_think_mode": None,
            "ollama_native_retry_used": False,
            "ollama_native_timeout": False,
            "ollama_native_timeout_short_circuit": False,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "token_count_method": None,
            "token_usage_source": None,
        }

        # NOTE: get_openai_callback might return 0 for Ollama
        # with get_openai_callback() as cb:
        # response = self.llm.invoke(messages) # invoke instead of __call__

        self._log_step("[cyan]Agent answer:[/cyan]")
        response_content = ""
        token_usage = None
        try:
            if self.use_streaming:
                response_content, token_usage = self._stream_response(messages)
            else:
                response_content, token_usage = self._invoke_response(messages)
                self._log_step(response_content, end="", flush=True)
            self._log_step("\n")
        except TimeoutError:
            response_content = f"Decision timeout. Response to user:{delimiter} {fallback_action_id}"
            self._log_error(
                f"\n[red]Decision timeout after {self.decision_timeout_sec:.1f}s. "
                f"Fallback action: {fallback_action_id}[/red]"
            )
            decision_meta["timed_out"] = True
            decision_meta["used_fallback"] = True
            decision_meta["fallback_reason"] = "decision_timeout"
            decision_meta["parse_mode"] = "timeout_fallback"
            decision_meta["selected_action"] = fallback_action_id
            decision_meta["decision_elapsed_sec"] = round(time.time() - start_time, 3)
            if self.oai_api_type == "ollama":
                decision_meta["ollama_transport"] = self.last_ollama_transport
                decision_meta["ollama_effective_think_mode"] = self.last_ollama_effective_think_mode
                decision_meta["ollama_native_retry_used"] = bool(self.last_ollama_native_retry_used)
                decision_meta["ollama_native_timeout"] = bool(self.last_ollama_native_timeout)
                decision_meta["ollama_native_timeout_short_circuit"] = bool(self.last_ollama_native_timeout_short_circuit)
            token_usage = build_whitespace_estimate_token_usage(0)
            decision_meta.update(token_usage)
            self.last_decision_meta = decision_meta
            few_shot_answers_store = ""
            for i in range(len(fewshot_messages)):
                few_shot_answers_store += fewshot_answers[i] + "\n---------------\n"
            self._log_step(f"Result: {fallback_action_id}")
            return fallback_action_id, response_content, human_message, few_shot_answers_store

        decision_action = response_content.split(delimiter)[-1]
        try:
            result = self._extract_valid_action_from_text(decision_action)
        except ValueError:
            try:
                result = self._extract_valid_action_from_text(response_content)
                decision_meta["parse_mode"] = "regex_recovered"
                self._log_step(f"[yellow]Recovered action via regex parse:[/yellow] {result}")
            except ValueError:
                if not self.enable_checker_llm:
                    try:
                        result = self._extract_valid_action_from_text(response_content)
                        decision_meta["parse_mode"] = "loose_recovered"
                        self._log_step(f"[yellow]Recovered action from loose parse:[/yellow] {result}")
                    except ValueError:
                        result = fallback_action_id
                        decision_meta["used_fallback"] = True
                        decision_meta["fallback_reason"] = "parse_fallback"
                        decision_meta["parse_mode"] = "parse_fallback"
                        self._log_step(
                            f"[red]Output parse failed. Checker disabled; fallback to action {fallback_action_id}.[/red]"
                        )
                else:
                    decision_meta["checker_used"] = True
                    self._log_step("Output is not a int number, checking the output...")
                    action_table = self._action_table_markdown()
                    allowed_actions = self._allowed_action_text()
                    check_message = f"""
                    You are a output checking assistant who is responsible for checking the output of another agent.

                    The output you received is: {decision_action}

                    Your should just output the right int type of action_id, with no other characters or delimiters.
                    Valid actions are:
                    {action_table}

                    Use only one of these action ids: {allowed_actions}

                    You answer format would be:
                    {delimiter} <correct action_id>
                    """
                    messages = [
                        HumanMessage(content=check_message),
                    ]
                    checker_token_usage = None
                    try:
                        check_response = self._run_with_timeout(self.llm.invoke, messages)
                        checker_token_usage = build_token_usage_record_from_langchain_message(check_response)
                        check_text = _content_to_text(getattr(check_response, "content", "")).strip()
                        if checker_token_usage is None and check_text:
                            checker_token_usage = build_whitespace_estimate_token_usage(
                                estimate_generated_tokens(check_text)
                            )
                    except TimeoutError:
                        check_text = ""
                        decision_meta["timed_out"] = True
                        self._log_step("[yellow]Checker timed out. Applying safe fallback parse.[/yellow]")
                    token_usage = combine_token_usage_records(token_usage, checker_token_usage)

                    tail = check_text.split(delimiter)[-1].strip() if delimiter in check_text else check_text
                    try:
                        result = self._extract_valid_action_from_text(tail)
                        decision_meta["parse_mode"] = "checker_direct"
                    except ValueError:
                        try:
                            result = self._extract_valid_action_from_text(check_text)
                            decision_meta["parse_mode"] = "checker_regex_recovered"
                            self._log_step(f"[yellow]Recovered action from checker output:[/yellow] {result}")
                        except ValueError:
                            try:
                                result = self._extract_valid_action_from_text(check_text)
                                decision_meta["parse_mode"] = "checker_loose_recovered"
                                self._log_step(f"[yellow]Recovered action from loose parse:[/yellow] {result}")
                            except ValueError:
                                result = fallback_action_id
                                decision_meta["used_fallback"] = True
                                decision_meta["fallback_reason"] = "checker_fallback"
                                decision_meta["parse_mode"] = "checker_fallback"
                                self._log_step(
                                    f"[red]Checker output parse failed. Falling back to safe action {fallback_action_id}.[/red]"
                                )

        few_shot_answers_store = ""
        for i in range(len(fewshot_messages)):
            few_shot_answers_store += fewshot_answers[i] + \
                                      "\n---------------\n"
        decision_meta["selected_action"] = int(result)
        decision_meta["decision_elapsed_sec"] = round(time.time() - start_time, 3)
        if self.oai_api_type == "ollama":
            decision_meta["ollama_transport"] = self.last_ollama_transport
            decision_meta["ollama_effective_think_mode"] = self.last_ollama_effective_think_mode
            decision_meta["ollama_native_retry_used"] = bool(self.last_ollama_native_retry_used)
            decision_meta["ollama_native_timeout"] = bool(self.last_ollama_native_timeout)
            decision_meta["ollama_native_timeout_short_circuit"] = bool(self.last_ollama_native_timeout_short_circuit)
        if token_usage is None:
            token_usage = build_whitespace_estimate_token_usage(
                estimate_generated_tokens(response_content)
            )
        decision_meta.update(token_usage)
        self.last_decision_meta = decision_meta
        self._log_step(f"Result: {result}")
        return result, response_content, human_message, few_shot_answers_store

    def select_from_branch_cards(
        self,
        branch_cards: List["BranchCard"],
        *,
        fallback_card: "BranchCard",
        driving_intensions: str = "Drive safely and preserve robust progress",
    ):
        if not branch_cards:
            raise ValueError("branch_cards must not be empty.")

        fallback_action_id = int(fallback_card.action_id)
        system_message = self._build_branch_selector_system_message(fallback_action_id)
        branch_lines = []
        for card in branch_cards:
            branch_lines.append(
                f"- role={card.branch_role or 'candidate'} | action_id={card.action_id} | "
                f"semantic_action={card.semantic_action} | risk={card.risk_score:.2f} | "
                f"progress={card.progress_score:.2f} | comfort={card.comfort_score:.2f} | "
                f"recoverability={card.recoverability_score:.2f} | summary={card.compact_summary}"
            )
        human_message = textwrap.dedent(f"""\
        Driving intention:
        {driving_intensions}

        Candidate world lines:
        {chr(10).join(branch_lines)}

        Choose the most robust feasible branch under the stated intention.
        """)

        messages = [
            SystemMessage(content=system_message),
            HumanMessage(content=human_message),
        ]
        start_time = time.time()
        decision_meta = {
            "timed_out": False,
            "used_fallback": False,
            "fallback_reason": None,
            "parse_mode": "worldline_selector",
            "checker_used": False,
            "selected_action": None,
            "selected_branch_role": None,
            "decision_elapsed_sec": 0.0,
            "ollama_transport": None,
            "ollama_requested_think_mode": self.ollama_think_mode if self.oai_api_type == "ollama" else None,
            "ollama_effective_think_mode": None,
            "ollama_native_retry_used": False,
            "ollama_native_timeout": False,
            "ollama_native_timeout_short_circuit": False,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "token_count_method": None,
            "token_usage_source": None,
        }
        response_content = ""
        token_usage = None
        try:
            if self.use_streaming:
                response_content, token_usage = self._stream_response(messages)
            else:
                response_content, token_usage = self._invoke_response(messages)
        except TimeoutError:
            response_content = (
                "Selector timeout.\n"
                f"Selected world line: {fallback_card.branch_role or 'alpha'}\n"
                f"Selected action id: {fallback_action_id}\n"
                f"Rationale: Timed out, using the top analytical survivor.\n"
                f"Response to user:{delimiter} {fallback_action_id}"
            )
            decision_meta["timed_out"] = True
            decision_meta["used_fallback"] = True
            decision_meta["fallback_reason"] = "selector_timeout_analytical_fallback"
            decision_meta["parse_mode"] = "selector_timeout_fallback"
            decision_meta["selected_action"] = fallback_action_id
            decision_meta["selected_branch_role"] = fallback_card.branch_role or "alpha"
            decision_meta["decision_elapsed_sec"] = round(time.time() - start_time, 3)
            token_usage = build_whitespace_estimate_token_usage(0)
            decision_meta.update(token_usage)
            self.last_decision_meta = decision_meta
            return fallback_action_id, response_content, human_message

        try:
            result = self._extract_valid_action_from_text(response_content)
            branch_role = self._extract_branch_role_from_text(response_content) or fallback_card.branch_role
        except ValueError:
            result = fallback_action_id
            branch_role = fallback_card.branch_role or "alpha"
            response_content = (
                "Selector parse fallback.\n"
                f"Selected world line: {branch_role}\n"
                f"Selected action id: {fallback_action_id}\n"
                "Rationale: Output could not be parsed, using the top analytical survivor.\n"
                f"Response to user:{delimiter} {fallback_action_id}"
            )
            decision_meta["used_fallback"] = True
            decision_meta["fallback_reason"] = "selector_parse_analytical_fallback"
            decision_meta["parse_mode"] = "selector_parse_fallback"

        decision_meta["selected_action"] = int(result)
        decision_meta["selected_branch_role"] = branch_role
        decision_meta["decision_elapsed_sec"] = round(time.time() - start_time, 3)
        if token_usage is None:
            token_usage = build_whitespace_estimate_token_usage(
                estimate_generated_tokens(response_content)
            )
        decision_meta.update(token_usage)
        self.last_decision_meta = decision_meta
        return int(result), response_content, human_message
