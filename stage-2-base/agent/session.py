"""Minimal durable action/observation loop; no exec, eval, auto-search or fallback."""

from contextlib import contextmanager
import fcntl
import hashlib
import math
import os
from pathlib import Path
import tempfile
import time

from astra_api import APIError
from astra_api.contracts import canonical, parse_json, validate_messages
from astra_api.schema import check_schema, validate

UNCERTAIN = frozenset({"request_uncertain", "request_in_progress"})
AMBIGUOUS_MODEL_ERRORS = UNCERTAIN | frozenset({
    "upstream_timeout", "cli_failed", "cli_invalid_json", "cli_reported_error",
    "backend_failed", "session_model_failed", "session_invalid_response",
})
RECOVERABLE_RESPONSE_ERRORS = frozenset({
    "invalid_json", "ambiguous_json", "schema_mismatch", "cli_invalid_result",
    "cli_invalid_json", "cli_structured_output_failed",
})
MAX_OBSERVATION_BYTES = 262144
FATAL_TOOL_ERRORS = frozenset({
    "provenance_mismatch", "invalid_image", "permission",
    "budget_exceeded", "prediction_required", "runtime_source_changed",
})

# The company CLI reports a 200000-token context window and a 32000-token
# output ceiling for the current Astra model.  These defaults are deliberately
# conservative: the model may spend reasoning tokens out of the same budget.
DEFAULT_MAX_CONTEXT_TOKENS = 200000
DEFAULT_RESERVED_OUTPUT_TOKENS = 24000
DEFAULT_SAFETY_MARGIN_TOKENS = 8000
DEFAULT_MAX_TOOL_MESSAGE_BYTES = 12000
DEFAULT_MAX_ASSISTANT_MESSAGE_BYTES = 12000
DEFAULT_MAX_STATE_MESSAGE_BYTES = 48000


def tool_declarations(tools):
    """Validate host tools and return their wire declarations.

    Kept separate from ResearchSession so diagnostic probes use exactly the
    same declaration path as the real research loop.
    """
    declarations = []
    for name, tool in (tools or {}).items():
        if not isinstance(tool, dict) or set(tool) != {"schema", "description", "handler"}:
            raise APIError("invalid_tool", "宿主 tool 定义无效。")
        if not callable(tool["handler"]):
            raise APIError("invalid_tool", "宿主 tool handler 必须可调用。")
        check_schema(tool["schema"])
        declarations.append({"type": "function", "function": {
            "name": name, "description": tool["description"], "parameters": tool["schema"]}})
    return declarations


def _bounded_message(message, *, tool_limit, assistant_limit):
    """Copy one transcript message with oversized payloads clipped for the wire.

    The durable transcript is never modified.  Large observations remain
    retrievable with read_transcript; only the model-visible copy is bounded.
    """
    copy = dict(message)
    content = copy.get("content")
    limit = tool_limit if copy.get("role") == "tool" else assistant_limit
    # The backend parses image envelopes as JSON to extract actual JPEGs.
    # Keep those intact; context selection can reduce other payloads instead.
    image_envelope = (copy.get("role") == "tool" and isinstance(content, str)
                      and '"native_images":' in content)
    if isinstance(content, str) and len(content) > limit and not image_envelope:
        omitted = len(content) - limit
        copy["content"] = (
            content[:limit]
            + f"\n...[context clip: {omitted} bytes omitted; full turn is on disk; "
              "use read_transcript(offset, limit) to retrieve it]"
        )
    calls = copy.get("tool_calls")
    if isinstance(calls, list):
        bounded = []
        for call in calls:
            item = dict(call)
            function = dict(item.get("function") or {})
            arguments = function.get("arguments")
            if isinstance(arguments, str) and len(arguments) > 8000:
                # Historical proposals still need a valid JSON envelope.
                function["arguments"] = canonical({
                    "_historical_arguments_clipped": True,
                    "preview": arguments[:2000],
                    "original_bytes": len(arguments.encode("utf-8")),
                    "note": "Full executed source is in the registered _source.py artifact.",
                }).decode("utf-8")
                item["function"] = function
            bounded.append(item)
        copy["tool_calls"] = bounded
    return copy


def atomic(path, value):
    raw = canonical(value)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + "-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class ResearchSession:
    """One decision per advance(). Unsafe or unknown tool recovery fails closed.

    Registered handlers are trusted host adapters, not code supplied by the LLM.
    Arbitrary Python must not be registered until its OS sandbox is implemented.
    API tokens, account credential files and operator config are never messages.
    """

    def __init__(self, path, client, *, session_id, messages=None, tools=None, max_decisions=10,
                 context_limit_bytes=393216, context_mode="compact", recent_messages=12,
                 max_context_tokens=DEFAULT_MAX_CONTEXT_TOKENS,
                 reserved_output_tokens=DEFAULT_RESERVED_OUTPUT_TOKENS,
                 safety_margin_tokens=DEFAULT_SAFETY_MARGIN_TOKENS,
                 max_tool_message_bytes=DEFAULT_MAX_TOOL_MESSAGE_BYTES,
                 max_assistant_message_bytes=DEFAULT_MAX_ASSISTANT_MESSAGE_BYTES,
                 max_state_message_bytes=DEFAULT_MAX_STATE_MESSAGE_BYTES,
                 context_provider=None, metadata=None):
        # The first character must be alphanumeric: this value prefixes every
        # model request id, whose contract forbids a leading "-" or "_".
        if (not isinstance(session_id, str) or not session_id
                or len(session_id) > 64 or not session_id[0].isalnum()
                or not all(c.isalnum() or c in "-_" for c in session_id)):
            raise APIError("invalid_session", "session_id 格式无效。")
        if isinstance(max_decisions, bool) or not isinstance(max_decisions, int) or not 1 <= max_decisions <= 1000:
            raise APIError("invalid_session", "max_decisions 必须为 1 到 1000 的整数。")
        if (isinstance(context_limit_bytes, bool) or not isinstance(context_limit_bytes, int)
                or not 4096 <= context_limit_bytes <= 1048576):
            raise APIError("invalid_session", "context_limit_bytes 必须为 4096 到 1048576 的整数。")
        if context_mode not in {"full", "compact"}:
            raise APIError("invalid_session", "context_mode 必须是 full 或 compact。")
        if isinstance(recent_messages, bool) or not isinstance(recent_messages, int) \
                or not 2 <= recent_messages <= 200:
            raise APIError("invalid_session", "recent_messages 必须为 2 到 200 的整数。")
        if (isinstance(max_context_tokens, bool) or not isinstance(max_context_tokens, int)
                or not 4096 <= max_context_tokens <= 2000000):
            raise APIError("invalid_session", "max_context_tokens 必须为 4096 到 2000000 的整数。")
        for name, value in (("reserved_output_tokens", reserved_output_tokens),
                            ("safety_margin_tokens", safety_margin_tokens)):
            if (isinstance(value, bool) or not isinstance(value, int)
                    or not 0 <= value < max_context_tokens // 2):
                raise APIError("invalid_session", f"{name} 必须是合理的非负整数。")
        if reserved_output_tokens + safety_margin_tokens >= max_context_tokens:
            raise APIError("invalid_session", "输出预留与安全余量必须小于上下文窗口。")
        for name, value in (("max_tool_message_bytes", max_tool_message_bytes),
                            ("max_assistant_message_bytes", max_assistant_message_bytes),
                            ("max_state_message_bytes", max_state_message_bytes)):
            if (isinstance(value, bool) or not isinstance(value, int)
                    or not 512 <= value <= 1048576):
                raise APIError("invalid_session", f"{name} 必须是 512 到 1048576 的整数。")
        self.context_limit_bytes = context_limit_bytes
        self.context_mode = context_mode
        self.recent_messages = recent_messages
        self.max_context_tokens = max_context_tokens
        self.reserved_output_tokens = reserved_output_tokens
        self.safety_margin_tokens = safety_margin_tokens
        self.max_tool_message_bytes = max_tool_message_bytes
        self.max_assistant_message_bytes = max_assistant_message_bytes
        self.max_state_message_bytes = max_state_message_bytes
        self.context_provider = context_provider
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.client = client
        self.session_id = session_id
        self.tools = dict(tools or {})
        # A host-owned read-only view of the full transcript. The compact context
        # omits old turns, but evidence must remain retrievable by the model.
        if self.tools:
            self.tools.setdefault("read_transcript", {
                "description": "Read a page of the full persisted transcript, including old observations.",
                "schema": {"type": "object", "properties": {
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                }, "additionalProperties": False},
                "handler": self._read_transcript,
            })
        self._current_state = None
        self.declarations = tool_declarations(self.tools)
        self.metadata = metadata or {}
        self.contract = hashlib.sha256(canonical({
            "api": client.settings.contract(), "tools": self.declarations,
            "max_decisions": max_decisions, "context_limit_bytes": context_limit_bytes,
            "context_mode": context_mode, "recent_messages": recent_messages,
            "max_context_tokens": max_context_tokens,
            "reserved_output_tokens": reserved_output_tokens,
            "safety_margin_tokens": safety_margin_tokens,
            "max_tool_message_bytes": max_tool_message_bytes,
            "max_assistant_message_bytes": max_assistant_message_bytes,
            "max_state_message_bytes": max_state_message_bytes,
            "metadata": self.metadata,
        })).hexdigest()
        with self.lock():
            if self.path.exists():
                state = self.load()
                if state["id"] != session_id or state["contract"] != self.contract:
                    raise APIError("session_changed", "恢复时 session_id、工具定义、模型和预算必须一致。")
            else:
                if messages is None:
                    raise APIError("invalid_session", "新会话必须提供初始 messages。")
                atomic(self.path, {"schema_version": 1, "id": session_id, "contract": self.contract,
                                   "messages": validate_messages(messages), "decisions": 0,
                                   "max_decisions": max_decisions, "pending": None, "tools": {},
                                   "abandoned": 0, "events": [], "context_mode": context_mode,
                                   "recent_messages": recent_messages, "token_stats": {},
                                   "context_parameters": {
                                       "max_context_tokens": max_context_tokens,
                                       "reserved_output_tokens": reserved_output_tokens,
                                       "safety_margin_tokens": safety_margin_tokens,
                                       "max_tool_message_bytes": max_tool_message_bytes,
                                       "max_assistant_message_bytes": max_assistant_message_bytes,
                                       "max_state_message_bytes": max_state_message_bytes,
                                   },
                                   "metadata": self.metadata})

    @contextmanager
    def lock(self):
        with self.path.with_suffix(self.path.suffix + ".lock").open("a+b") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def load(self):
        try:
            state = parse_json(self.path.read_bytes())
        except (OSError, APIError):
            raise APIError("session_corrupt", "会话状态无法读取；不会丢弃轨迹后重新开始。") from None
        if not isinstance(state, dict) or state.get("schema_version") != 1:
            raise APIError("session_corrupt", "会话状态版本无效。")
        # Validate the persisted shape so a damaged file cannot KeyError later.
        required = {"schema_version", "id", "contract", "messages", "decisions",
                    "max_decisions", "pending", "tools", "events"}
        if not required.issubset(state) or not isinstance(state["messages"], list) \
                or not isinstance(state["tools"], dict) or not isinstance(state["events"], list):
            raise APIError("session_corrupt", "会话状态结构无效。")
        state.setdefault("token_stats", {})
        # Older runtimes cleared pending even for a local timeout. Do not infer
        # safe delivery from pending=null, or rewrite that historical failure.
        if "last_model_error" not in state:
            for event in reversed(state["events"]):
                if event.get("kind") in {"model_response", "decision_rejected"}:
                    break
                if event.get("kind") in {"model_error", "decision_abandoned"} and event.get("error"):
                    state["last_model_error"] = {
                        "request_id": event["request_id"], "error": event["error"],
                    }
                    break
        return state

    def _provider_state(self):
        """Read the host research state once and bound it for the wire."""
        if not callable(self.context_provider):
            return {}
        try:
            value = self.context_provider()
        except Exception:
            return {"error": "context provider unavailable"}
        if not isinstance(value, dict):
            value = {"value": value}
        raw = canonical(value)
        if len(raw) <= self.max_state_message_bytes:
            return value
        sizes = {}
        for key, item in value.items():
            try:
                sizes[key] = len(canonical(item))
            except Exception:
                sizes[key] = None
        return {
            "truncated": True,
            "original_bytes": len(raw),
            "section_bytes": sizes,
            "note": ("Host state was too large for one message. Use the declared "
                     "research tools (list_data_programs, search_knowledge, "
                     "list_candidates, read_episode, list_research_actions) for details."),
        }

    def _context_messages(self, state, *, recent_messages=None,
                          max_tool_message_bytes=None, max_assistant_message_bytes=None,
                          provider_state=None):
        """Build what the model sees without discarding the durable transcript.

        Compact mode keeps the initial task, a deterministic host research-state
        summary, and the most recent action/observation exchange. Old turns stay
        on disk and are retrievable with read_transcript. Large tool results are
        clipped only in the model-visible copy, never in the durable state.
        """
        messages = state["messages"]
        mode = state.get("context_mode", self.context_mode)
        if mode == "full":
            return list(messages)
        head = []
        index = 0
        while index < len(messages) and messages[index]["role"] in {"system", "developer"}:
            head.append(messages[index])
            index += 1
        if index < len(messages) and messages[index]["role"] == "user":
            head.append(messages[index])
            index += 1
        recent = int(recent_messages if recent_messages is not None
                     else state.get("recent_messages", self.recent_messages))
        start = max(index, len(messages) - recent)
        # A tool result must be preceded by the assistant call that produced it.
        while start > index and messages[start]["role"] == "tool":
            start -= 1
        tail = messages[start:]
        while tail and tail[0]["role"] == "tool":
            # The assistant call that produced this result is outside the
            # window. Drop the orphan result instead of looping forever.
            start += 1
            tail = messages[start:]
        tool_limit = int(max_tool_message_bytes if max_tool_message_bytes is not None
                         else self.max_tool_message_bytes)
        assistant_limit = int(max_assistant_message_bytes
                              if max_assistant_message_bytes is not None
                              else self.max_assistant_message_bytes)
        tail = [_bounded_message(message, tool_limit=tool_limit,
                                 assistant_limit=assistant_limit)
                for message in tail]
        provider = self._provider_state() if provider_state is None else provider_state
        summary = {
            "session_id": self.session_id,
            "decisions": state["decisions"],
            "max_decisions": state["max_decisions"],
            "abandoned": int(state.get("abandoned", 0)),
            "pending": state["pending"] is not None,
            "context_window": {
                "recent_messages": recent,
                "max_tool_message_bytes": tool_limit,
                "max_assistant_message_bytes": assistant_limit,
            },
            "token_stats": state.get("token_stats") or {},
            "recent_events": state["events"][-8:],
            "host_state": provider,
        }
        content = ("Host-maintained research state. Old turns remain on disk; "
                   "use read_transcript(offset, limit) when they are needed. "
                   "Large tool results are clipped in this view only.\n"
                   + canonical(summary).decode("utf-8"))
        return head + [{"role": "developer", "content": content}] + tail

    def _estimate_tokens(self, state, context):
        """Estimate the full CLI prompt, calibrated by the last real response.

        The CLI reports prompt_tokens for the whole prompt (system + transcript
        + declared tools).  Holding the fixed part constant and scaling the
        context delta by the measured tokens-per-byte is more reliable than a
        raw character count, especially for Chinese-heavy research state.
        """
        stats = state.get("token_stats") or {}
        context_bytes = len(canonical(context))
        declaration_bytes = len(canonical(self.declarations))
        previous_tokens = stats.get("prompt_tokens")
        previous_context = stats.get("context_bytes")
        ratio = stats.get("tokens_per_byte")
        if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or ratio <= 0:
            ratio = 0.35
        if (isinstance(previous_tokens, int) and previous_tokens > 0
                and isinstance(previous_context, int)):
            estimate = int(previous_tokens + (context_bytes - previous_context) * ratio)
            calibrated = True
        else:
            # Conservative first-call estimate: mixed Chinese/JSON text is
            # roughly 0.6 tokens per UTF-8 byte, plus the CLI's fixed overhead.
            estimate = int((context_bytes + declaration_bytes) * 0.6) + 12000
            calibrated = False
        soft = self.max_context_tokens - self.reserved_output_tokens - self.safety_margin_tokens
        hard = self.max_context_tokens - self.reserved_output_tokens
        return {
            "estimated_input_tokens": max(0, estimate),
            "context_bytes": context_bytes,
            "declaration_bytes": declaration_bytes,
            "soft_limit_tokens": soft,
            "hard_limit_tokens": hard,
            "calibrated": calibrated,
            "tokens_per_byte": float(ratio),
            "context_window": stats.get("context_window") or self.max_context_tokens,
            "max_output_tokens": stats.get("max_output_tokens") or self.reserved_output_tokens,
        }

    def _select_context(self, state):
        """Choose the largest context that fits the token budget."""
        provider_state = self._provider_state()
        recents = sorted({self.recent_messages, max(4, self.recent_messages // 2), 2},
                         reverse=True)
        # Never enlarge a caller-configured cap while searching for a fit.
        tool_limits = sorted({self.max_tool_message_bytes,
                              min(6000, self.max_tool_message_bytes),
                              min(2000, self.max_tool_message_bytes)}, reverse=True)
        assistant_limits = sorted({self.max_assistant_message_bytes,
                                   min(6000, self.max_assistant_message_bytes),
                                   min(2500, self.max_assistant_message_bytes)}, reverse=True)
        for recent in recents:
            for tool_limit in tool_limits:
                for assistant_limit in assistant_limits:
                    context = self._context_messages(
                        state, recent_messages=recent,
                        max_tool_message_bytes=tool_limit,
                        max_assistant_message_bytes=assistant_limit,
                        provider_state=provider_state,
                    )
                    stats = self._estimate_tokens(state, context)
                    stats.update({"recent_messages": recent,
                                  "max_tool_message_bytes": tool_limit,
                                  "max_assistant_message_bytes": assistant_limit})
                    if (stats["estimated_input_tokens"] <= stats["soft_limit_tokens"]
                            and len(canonical(context)) <= self.context_limit_bytes):
                        stats["compacted"] = (
                            recent != self.recent_messages
                            or tool_limit != self.max_tool_message_bytes
                            or assistant_limit != self.max_assistant_message_bytes
                        )
                        return context, stats
        context = self._context_messages(
            state, recent_messages=2, max_tool_message_bytes=1200,
            max_assistant_message_bytes=2500, provider_state=provider_state)
        stats = self._estimate_tokens(state, context)
        stats.update({"recent_messages": 2, "max_tool_message_bytes": 1200,
                      "max_assistant_message_bytes": 2500, "compacted": True})
        if (stats["estimated_input_tokens"] > stats["hard_limit_tokens"]
                or len(canonical(context)) > self.context_limit_bytes):
            raise APIError(
                "context_full",
                "发送上下文预计超过硬限制，未调用模型："
                f"estimated_input_tokens={stats['estimated_input_tokens']}, "
                f"hard_limit_tokens={stats['hard_limit_tokens']}, "
                f"context_bytes={stats['context_bytes']}, "
                f"context_limit_bytes={self.context_limit_bytes}。"
                "请压缩研究状态或使用新的续研会话，不要删除原轨迹。",
            )
        return context, stats

    @staticmethod
    def _context_stats(messages, sent, mode, token_stats=None):
        result = {"mode": mode,
                  "full_messages": len(messages), "sent_messages": len(sent),
                  "full_bytes": len(canonical(messages)), "sent_bytes": len(canonical(sent))}
        if token_stats:
            result.update(token_stats)
        return result

    def circuit_available(self):
        checker = getattr(self.client, "circuit_available", None)
        return True if not callable(checker) else bool(checker())

    def build_context(self):
        """Public read-only context builder used by diagnostic probes."""
        with self.lock():
            state = self.load()
            if state.get("fatal_error"):
                error = state["fatal_error"]
                raise APIError(error["code"], error["message"])
            self._current_state = state
            context, stats = self._select_context(state)
            return {"messages": context, "stats": stats}

    def preflight(self):
        """Check circuit, context size and token budget without charging a decision."""
        with self.lock():
            state = self.load()
            self._current_state = state
            pending = state["pending"]
            self._check_ambiguous_failure(state)
            if pending is not None:
                context = pending.get("context") or self._select_context(state)[0]
                stats = self._estimate_tokens(state, context)
                stats.update({"pending": True, "recent_messages": None,
                              "max_tool_message_bytes": None,
                              "max_assistant_message_bytes": None,
                              "compacted": False})
                return stats
            if not self.circuit_available():
                raise APIError("circuit_open", "共享 API 熔断已打开；本次请求未预扣预算。")
            if state.get("recovery_admission"):
                self._check_recovery_deadline(state["recovery_admission"]["deadline"])
            elif state.get("recovery_deadline") is not None and state.get("last_model_error"):
                raise APIError("recovery_required", "恢复决策失败；需再次受控准入，不能自动循环。")
            _, stats = self._select_context(state)
            stats["pending"] = False
            return stats

    def _read_transcript(self, arguments, *, call_id=None):
        state = self._current_state
        if state is None:
            raise APIError("session_unavailable", "当前没有可读的会话状态")
        offset = int(arguments.get("offset", 0))
        limit = min(int(arguments.get("limit", 20)), 50)
        messages = state["messages"]
        page = messages[offset:offset + limit]

        def view(message):
            content = message.get("content")
            if isinstance(content, str):
                content = content[:4000]
            calls = []
            for call in message.get("tool_calls", []):
                calls.append({"name": call["function"]["name"],
                              "arguments": call["function"]["arguments"][:2000]})
            return {"role": message["role"], "content": content,
                    "tool_call_id": message.get("tool_call_id"), "tool_calls": calls}

        return {"offset": offset, "total": len(messages), "returned": len(page),
                "messages": [view(message) for message in page]}

    def advance(self):
        """Make at most one model decision and apply explicitly registered host actions."""
        with self.lock():
            state = self.load()
            if state.get("fatal_error"):
                error = state["fatal_error"]
                raise APIError(error["code"], error["message"])
            self._current_state = state
            pending = state["pending"]
            self._check_ambiguous_failure(state)
            if pending is None:
                admission = state.get("recovery_admission")
                if state.get("recovery_deadline") is not None:
                    self._check_recovery_deadline(state["recovery_deadline"])
                    if state.get("last_model_error") and not admission:
                        raise APIError("recovery_required", "恢复决策失败；需再次受控准入，不能自动循环。")
                if not self.circuit_available():
                    raise APIError("circuit_open", "共享 API 熔断已打开；本次请求未预扣预算。")
                if state["decisions"] >= state["max_decisions"]:
                    raise APIError("budget_exceeded", "会话模型决策预算已耗尽。")
                context, token_stats = self._select_context(state)
                stats = self._context_stats(state["messages"], context,
                                            state.get("context_mode", self.context_mode),
                                            token_stats)
                # Reserve a decision before invoking the model, failures included.
                request_id = f"{self.session_id}-d{state['decisions']:04d}"
                state["decisions"] += 1
                state["pending"] = {"request_id": request_id, "response": None,
                                    "context": context, "token_estimate": token_stats}
                if state.get("recovery_deadline") is not None:
                    state["pending"]["recovery_deadline"] = state["recovery_deadline"]
                if admission:
                    state.pop("recovery_admission")
                state["events"].append({"kind": "decision_reserved", "request_id": request_id})
                atomic(self.path, state)
            pending = state["pending"]
            stats = None
            if pending["response"] is None:
                # Retries after a crash must send exactly the same body for the
                # same request id, otherwise the idempotency digest conflicts.
                context = pending.get("context")
                if context is None:
                    context, token_stats = self._select_context(state)
                    pending["context"] = context
                    pending["token_estimate"] = token_stats
                    atomic(self.path, state)
                token_stats = pending.get("token_estimate") or self._estimate_tokens(state, context)
                stats = self._context_stats(state["messages"], context,
                                            state.get("context_mode", self.context_mode),
                                            token_stats)
                try:
                    response = self._request_response(pending, context)
                    try:
                        self._validate_response(response, pending["request_id"])
                    except APIError:
                        # A wrapper may have been damaged *after* the API saved
                        # its valid result. Try that journal once, not the CLI.
                        lookup = getattr(self.client, "recover_response", None)
                        if not callable(lookup):
                            raise
                        response = lookup(context, request_id=pending["request_id"],
                                          tools=self.declarations or None)
                        self._validate_response(response, pending["request_id"])
                except APIError as error:
                    if error.assistant_message is not None:
                        # The model proposed a tool decision we can show it again.
                        # Record the rejected attempt and let the next advance ask
                        # it to repair, instead of ending the loop with no context.
                        state["messages"].append(error.assistant_message)
                        for call in error.assistant_message["tool_calls"]:
                            state["messages"].append({
                                "role": "tool", "tool_call_id": call["id"],
                                "content": canonical({"ok": False, "error": {
                                    "code": error.code, "message": str(error),
                                }, "repair_required": True}).decode("utf-8"),
                            })
                        state["events"].append({"kind": "decision_rejected",
                                                "request_id": pending["request_id"],
                                                "code": error.code})
                        state["pending"] = None
                        state.pop("last_model_error", None)
                        atomic(self.path, state)
                        return {"session_id": self.session_id, "decisions": state["decisions"],
                                "abandoned": int(state.get("abandoned", 0)), "message": None,
                                "rejected": {"code": error.code, "message": str(error),
                                             "repair_required": True},
                                "model_mode": None, "context": stats}
                    self._abandon_decision(state, pending["request_id"], error)
                    raise
                except Exception:
                    error = APIError("session_model_failed", "模型结果不确定；保留请求ID，只可读取持久化结果。",
                                     delivery="unknown")
                    self._abandon_decision(state, pending["request_id"], error)
                    raise error from None
                message = response["choices"][0]["message"]
                pending["response"] = response
                pending.pop("error", None)
                state.pop("last_model_error", None)
                state["messages"].append(message)
                response_meta = response.get("rsi", {})
                usage = response.get("usage") or {}
                prompt_tokens = usage.get("prompt_tokens")
                prompt_bytes = response_meta.get("prompt_bytes")
                if (isinstance(prompt_tokens, int) and prompt_tokens > 0
                        and isinstance(prompt_bytes, int) and prompt_bytes > 0):
                    state["token_stats"] = {
                        "prompt_tokens": prompt_tokens,
                        "prompt_bytes": prompt_bytes,
                        "context_bytes": len(canonical(context)),
                        "tokens_per_byte": prompt_tokens / prompt_bytes,
                        "context_window": response_meta.get("context_window"),
                        "max_output_tokens": response_meta.get("max_output_tokens"),
                    }
                    if stats is not None:
                        stats["pre_call_estimated_input_tokens"] = stats.get(
                            "estimated_input_tokens")
                        stats["actual_input_tokens"] = prompt_tokens
                        stats["estimated_input_tokens"] = prompt_tokens
                        stats["calibrated"] = True
                state["events"].append({
                    "kind": "model_response", "request_id": pending["request_id"],
                    "mode": response_meta.get("mode"),
                    "usage": response.get("usage"),
                    "prompt_bytes": prompt_bytes,
                    "estimated_input_tokens": token_stats.get("estimated_input_tokens"),
                    "duration_ms": response_meta.get("duration_ms"),
                    "cost_usd": response_meta.get("total_cost_usd"),
                })
                atomic(self.path, state)
            if stats is None:
                context = pending.get("context") or self._context_messages(state)
                stats = self._context_stats(
                    state["messages"], context,
                    state.get("context_mode", self.context_mode),
                    pending.get("token_estimate") or self._estimate_tokens(state, context),
                )
            self._validate_response(pending["response"], pending["request_id"])
            message = pending["response"]["choices"][0]["message"]
            for call in message.get("tool_calls", []):
                if (pending.get("recovery_deadline") is not None
                        and state["tools"].get(call["id"], {}).get("status") != "done"
                        and time.time() >= pending["recovery_deadline"]):
                    raise APIError("wallclock_exceeded", "恢复决策的动作准入期限已到；保留响应，未执行新动作。")
                self._apply_call(state, call)
            state["pending"] = None
            atomic(self.path, state)
            return {"session_id": self.session_id, "decisions": state["decisions"],
                    "abandoned": int(state.get("abandoned", 0)), "message": message,
                    "model_mode": pending["response"]["rsi"]["mode"], "context": stats}

    def _request_response(self, pending, context):
        """A response-delivery exception gets one local journal read, never a resend."""
        lookup = getattr(self.client, "recover_response", None)
        if pending.get("error"):
            if not callable(lookup):
                raise APIError("request_uncertain", "模型结果未知且客户端无持久化查询；禁止重发。",
                               delivery="unknown")
            return lookup(context, request_id=pending["request_id"],
                          tools=self.declarations or None)
        if pending.get("recovery_deadline") is not None:
            # A restart after reservation might have a saved API response.
            # Even with no time left, reading it cannot charge or execute work.
            if callable(lookup):
                try:
                    return lookup(context, request_id=pending["request_id"],
                                  tools=self.declarations or None)
                except APIError as error:
                    if error.code != "response_not_found" or error.delivery != "not_sent":
                        raise
            self._check_recovery_deadline(pending["recovery_deadline"])
        try:
            return self.client.chat(context, request_id=pending["request_id"],
                                    tools=self.declarations or None)
        except APIError as error:
            if callable(lookup) and self._delivery_uncertain(error.public()):
                try:
                    return lookup(context, request_id=pending["request_id"],
                                  tools=self.declarations or None)
                except APIError as stored:
                    if stored.code != "response_not_found":
                        raise
            raise
        except Exception:
            if callable(lookup):
                return lookup(context, request_id=pending["request_id"],
                              tools=self.declarations or None)
            raise APIError("session_model_failed", "模型交付异常；上游结果未知，禁止重发。",
                           delivery="unknown") from None

    def _validate_response(self, response, request_id):
        """Validate the wrapper before saving a message or executing any action."""
        try:
            if (not isinstance(response, dict)
                    or not isinstance(response.get("choices"), list)
                    or len(response["choices"]) != 1
                    or not isinstance(response["choices"][0], dict)
                    or not isinstance(response["choices"][0].get("message"), dict)
                    or response["choices"][0]["message"].get("role") != "assistant"
                    or not isinstance(response.get("rsi"), dict)
                    or not isinstance(response["rsi"].get("mode"), str)
                    or response["rsi"].get("request_id", request_id) != request_id
                    or not isinstance(response.get("usage", {}), dict)):
                raise ValueError()
            message = response["choices"][0]["message"]
            validate_messages([message], max_bytes=self.client.settings.response_limit_bytes)
            ids = [call["id"] for call in message.get("tool_calls", [])]
            if len(set(ids)) != len(ids):
                raise ValueError()
        except (APIError, ValueError, TypeError, KeyError):
            raise APIError("session_invalid_response", "响应封装无效；保留请求ID，未执行宿主动作。",
                           delivery="unknown") from None

    def _check_recovery_deadline(self, deadline):
        # Absolute host deadline survives restarts; reserve enough time for the
        # existing CLI timeout, not a new timeout window for each retry.
        if time.time() + self.client.settings.timeout_seconds >= deadline:
            raise APIError("wallclock_exceeded", "剩余宿主期限不足以准入恢复调用；未预留决策或API预算。")

    @staticmethod
    def _delivery_uncertain(error):
        return (error.get("delivery") == "unknown"
                or error.get("delivery") is None and error["code"] in AMBIGUOUS_MODEL_ERRORS)

    def _check_ambiguous_failure(self, state):
        failure = state.get("last_model_error")
        if (state["pending"] is None and failure
                and self._delivery_uncertain(failure["error"])):
            raise APIError("request_uncertain",
                           "历史模型交付未知；保留账本与轨迹，禁止用新ID盲目重复请求。",
                           delivery="unknown", details={"request_id": failure["request_id"]})

    def recover_model_error(self, *, deadline, max_recoveries=1):
        """Queue at most one safe NEW decision; never invoke a model here.

        The launcher must supply its ORIGINAL absolute wallclock/admission
        deadline (including closing reserve), not now + a fresh time budget.
        Unknown delivery requires journal reconciliation/operator adjudication,
        not this method. Existing session/tool/API contracts remain unchanged.
        """
        if (isinstance(deadline, bool) or not isinstance(deadline, (int, float))
                or not math.isfinite(deadline)
                or type(max_recoveries) is not int or not 1 <= max_recoveries <= 3):
            raise APIError("invalid_recovery", "恢复需要有限的绝对宿主期限与1到3的次数上限。")
        with self.lock():
            state = self.load()
            failure = state.get("last_model_error")
            if state.get("fatal_error") or state["pending"] is not None or not failure:
                raise APIError("recovery_unsafe", "待处理/不确定动作或模型交付必须先裁决；不能发送新决策。")
            error = failure["error"]
            safe = (error.get("delivery") == "completed"
                    and error["code"] in RECOVERABLE_RESPONSE_ERRORS
                    or error.get("delivery") == "not_sent"
                    and error["code"] in {"cli_unavailable", "api_busy", "response_not_found"})
            if not safe:
                raise APIError("recovery_unsafe", "没有已完成拒绝响应或未发送的证据；禁止自动恢复。")
            recoveries = [event for event in state["events"] if event["kind"] == "bounded_recovery"]
            if any(event.get("request_id") == failure["request_id"] for event in recoveries):
                # Idempotent admission, including after a launcher restart.
                return {"request_id": failure["request_id"], "queued": True}
            if (len(recoveries) >= max_recoveries
                    or sum(event.get("error", {}).get("code") == error["code"]
                           for event in recoveries) >= 2):
                raise APIError("recovery_exhausted", "会话恢复次数上限已耗尽。")
            if any(record["status"] != "done" for record in state["tools"].values()):
                raise APIError("recovery_unsafe", "存在待裁决工具；不能发送恢复决策。")
            if state["decisions"] >= state["max_decisions"]:
                raise APIError("budget_exceeded", "会话模型决策预算已耗尽。")
            if not self.circuit_available():
                raise APIError("circuit_open", "恢复不会重置共享API熔断。")
            deadline = min(deadline, state.get("recovery_deadline", deadline))
            self._check_recovery_deadline(deadline)
            budget = self.client.store.snapshot()
            from astra_api.config import dollars_to_micro
            units = dollars_to_micro(self.client.settings.max_budget_usd_per_call)
            if (budget["attempts"] >= budget["max_attempts"]
                    or budget["reserved_units"] + units > budget["max_reserved_units"]):
                raise APIError("budget_exceeded", "全局API预算不足以准入恢复决策。")
            state["recovery_deadline"] = deadline
            state["recovery_admission"] = {"deadline": deadline, "request_id": failure["request_id"]}
            state["events"].append({"kind": "bounded_recovery", **failure,
                                    "number": len(recoveries) + 1})
            state["messages"].append({"role": "user", "content": (
                f"Host recovery for {failure['request_id']}: {error['code']}. "
                "No actions from that failed decision were accepted. Its reservation, "
                "if any, remains charged. Continue from the persisted research state "
                "with one complete JSON decision; do not replay completed actions."
            )})
            atomic(self.path, state)
            return {"request_id": failure["request_id"], "queued": True}


    def _apply_call(self, state, call):
        call_id = call["id"]
        previous = state["tools"].get(call_id)
        if previous is not None:
            if previous["status"] == "done":
                return
            # A handler may have run. Do not replay a possibly side-effecting call.
            raise APIError("tool_uncertain", "上次工具执行中断；不能自动重放有副作用的研究动作。")
        name = call["function"]["name"]
        arguments, rejection = None, None
        if name not in self.tools:
            # Reject as an observation so the model can correct itself. Raising
            # here would make every later advance fail with the same message.
            rejection = {"code": "unknown_tool", "message": "该动作没有注册宿主 handler。"}
        else:
            try:
                arguments = parse_json(call["function"]["arguments"])
                validate(arguments, self.tools[name]["schema"])
            except APIError as error:
                rejection = error.public()
        state["tools"][call_id] = {"name": name, "arguments": arguments, "status": "pending"}
        atomic(self.path, state)
        if rejection is not None:
            content = canonical({"ok": False, "error": rejection}).decode("utf-8")
            kind = "tool_rejected"
        else:
            content = self._observe(name, arguments, call_id)
            kind = "tool_observation"
        state["messages"].append({"role": "tool", "tool_call_id": call_id, "content": content})
        state["tools"][call_id].update(status="done", content=content)
        state["events"].append({"kind": kind, "call_id": call_id, "name": name})
        atomic(self.path, state)
        envelope = parse_json(content)
        error = envelope.get("error") or {}
        if not envelope.get("ok") and error.get("code") in FATAL_TOOL_ERRORS:
            state["fatal_error"] = error
            atomic(self.path, state)
            raise APIError(error["code"], error["message"])

    def _observe(self, name, arguments, call_id):
        try:
            observation = self.tools[name]["handler"](arguments, call_id=call_id)
            if len(canonical(observation)) > MAX_OBSERVATION_BYTES:
                raise APIError("tool_too_large", "宿主工具结果超过消息字节上限。")
            return canonical({"ok": True, "observation": observation}).decode("utf-8")
        except APIError as error:
            return canonical({"ok": False, "error": error.public()}).decode("utf-8")
        except Exception as error:
            if isinstance(error, ValueError) and any(word in str(error).lower() for word in (
                    "provenance", "hash mismatch", "version mismatch", "gt geometry",
                    "gt identities", "unauthorized", "unapproved")):
                return canonical({"ok": False, "error": {
                    "code": "provenance_mismatch",
                    "message": "Evidence identity/integrity check failed; stop and inspect host artifacts.",
                }}).decode("utf-8")
            if name in {"forward_capture", "trace_case", "case_intervention"}:
                import traceback
                return canonical({"ok": False, "error": {
                    "code": "capture_request_failed",
                    "message": str(error)[:1200],
                    "details": {
                        "exception_type": type(error).__name__,
                        "modules": arguments.get("modules", arguments.get("capture")),
                        "capture_inputs": arguments.get("capture_inputs"),
                        "mode": arguments.get("mode"),
                        "version": arguments.get("version"),
                        "traceback": traceback.format_exc()[-10000:],
                    },
                }}).decode("utf-8")
            return canonical({"ok": False, "error": {
                "code": "tool_failed", "message": "宿主工具执行失败；未将异常细节送入模型。",
            }}).decode("utf-8")

    def _abandon_decision(self, state, request_id, error):
        """Journal failures. Ambiguous delivery blocks NEW calls as well as resends."""
        uncertain = self._delivery_uncertain(error.public())
        failure = {"request_id": request_id, "error": error.public()}
        pending = state["pending"]
        # Repeated journal-only reads must not grow duplicate failure events.
        if pending is None or pending.get("error") != failure["error"]:
            state["events"].append({"kind": "model_delivery_uncertain" if uncertain else "model_error",
                                    **failure})
        state["last_model_error"] = failure
        if uncertain and pending is not None:
            pending["error"] = failure["error"]
        else:
            state["pending"] = None
        atomic(self.path, state)

    def resolve_uncertain(self, call_id, *, observation):
        """Explicitly adjudicate an interrupted host action, then continue.

        Auto-replay is never allowed because the handler may already have had a
        side effect. Without an explicit operator decision the session would
        raise `tool_uncertain` forever, so this is the only recovery path.
        """
        if not isinstance(call_id, str) or not call_id:
            raise APIError("invalid_tool", "call_id 无效。")
        with self.lock():
            state = self.load()
            record = state["tools"].get(call_id)
            if record is None or record["status"] != "pending":
                raise APIError("tool_not_uncertain", "该动作不是待裁决的中断状态。")
            content = canonical({"ok": True, "observation": observation,
                                 "adjudicated_after_interruption": True}).decode("utf-8")
            if len(content) > MAX_OBSERVATION_BYTES:
                raise APIError("tool_too_large", "裁决结果超过消息字节上限。")
            state["messages"].append({"role": "tool", "tool_call_id": call_id, "content": content})
            record.update(status="done", content=content)
            state["events"].append({"kind": "tool_adjudicated", "call_id": call_id,
                                    "name": record["name"]})
            atomic(self.path, state)
            return {"call_id": call_id, "status": "done"}

    def snapshot(self):
        with self.lock():
            return self.load()
