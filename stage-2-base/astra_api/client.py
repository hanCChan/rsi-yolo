"""Reusable model-only client plus idempotent local HTTP response contract."""

import hashlib
import re
import secrets
import threading
import time

from .config import dollars_to_micro, load_settings
from .contracts import canonical, validate_messages, validate_tools
from .ducc_backend import DuccBackend, MockBackend
from .errors import APIError
from .schema import check_schema, validate
from .store import RequestStore

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")

# These failures indicate the shared upstream/CLI path is unhealthy, not a
# correctable model mistake.  After a few consecutive occurrences the client
# stops sending new requests so four workers cannot burn budget on the same
# broken endpoint.  Schema/protocol mistakes are deliberately excluded.
CIRCUIT_CODES = frozenset({
    "cli_invalid_result", "cli_invalid_json", "cli_reported_error",
    "upstream_timeout", "cli_failed", "backend_failed", "model_mismatch",
    "upstream_too_large",
})


class CircuitBreaker:
    """Small thread-safe consecutive-failure breaker with a cooldown probe."""

    def __init__(self, threshold=3, cooldown_seconds=60.0, clock=time.monotonic):
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1:
            raise ValueError("threshold must be a positive integer")
        if cooldown_seconds <= 0:
            raise ValueError("cooldown_seconds must be positive")
        self.threshold = threshold
        self.cooldown_seconds = float(cooldown_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._open_until = None
        self._probe_in_flight = False
        self._last_code = None

    def allow(self):
        """Allow a call; after cooldown allow exactly one recovery probe."""
        with self._lock:
            if self._open_until is None:
                return True
            if self._clock() < self._open_until or self._probe_in_flight:
                return False
            self._probe_in_flight = True
            return True

    def available(self):
        """Read-only availability check that does not consume the probe."""
        with self._lock:
            return self._open_until is None or (
                self._clock() >= self._open_until and not self._probe_in_flight)

    def success(self):
        with self._lock:
            self._failures = 0
            self._open_until = None
            self._probe_in_flight = False
            self._last_code = None

    def failure(self, code):
        if code not in CIRCUIT_CODES:
            self.release_probe()
            return
        with self._lock:
            self._last_code = code
            self._probe_in_flight = False
            if self._open_until is not None:
                self._open_until = self._clock() + self.cooldown_seconds
                return
            self._failures += 1
            if self._failures >= self.threshold:
                self._open_until = self._clock() + self.cooldown_seconds

    def release_probe(self):
        with self._lock:
            self._probe_in_flight = False

    def reset(self):
        with self._lock:
            self._failures = 0
            self._open_until = None
            self._probe_in_flight = False
            self._last_code = None

    def status(self):
        with self._lock:
            if self._open_until is None:
                state = "closed"
            elif self._clock() < self._open_until:
                state = "open"
            else:
                state = "half_open"
            return {
                "state": state,
                "consecutive_failures": self._failures,
                "threshold": self.threshold,
                "cooldown_seconds": self.cooldown_seconds,
                "retry_after_seconds": max(0.0, (self._open_until or 0.0) - self._clock()),
                "last_code": self._last_code,
            }


class AstraClient:
    def __init__(self, settings=None, *, backend=None, store=None, circuit=None):
        self.settings = settings or load_settings()
        self.model_alias = self.settings.model_alias
        self.backend = backend or (MockBackend(self.settings) if self.settings.backend == "mock"
                                   else DuccBackend(self.settings))
        if self.backend.mode != self.settings.backend:
            raise APIError("invalid_config", "backend 与配置模式不一致，禁止静默模拟回退。")
        state = self.settings.state_dir / self.settings.backend
        self.store = store or RequestStore(
            state / "requests.sqlite3", max_attempts=self.settings.max_calls,
            max_reserved_units=self.settings.max_reserved_cost_microusd, unit="cost_microusd",
        )
        self.upstream_verified = False
        self.slots = threading.BoundedSemaphore(self.settings.max_concurrency)
        self.circuit = circuit or CircuitBreaker()

    def info(self):
        return {"service": "rsi-astra-api", "backend": self.backend.mode,
                "model_alias": self.model_alias, "requested_model": self.settings.model,
                "requested_effort": self.settings.effort,
                "max_concurrency": self.settings.max_concurrency,
                "effort_verification": "cli_argument_only" if self.backend.mode == "ducc_cli" else "not_verified",
                "upstream_verified": self.upstream_verified,
                "circuit": self.circuit.status(),
                "research_loop_started": False, "budget": self.store.snapshot()}

    def circuit_available(self):
        return self.circuit.available()

    def reset_circuit(self):
        self.circuit.reset()
        return self.circuit.status()

    def prepare(self, body):
        fields = {"model", "messages", "stream", "n", "tools", "tool_choice", "response_format"}
        if not isinstance(body, dict) or set(body) - fields:
            raise APIError(
                "unsupported_request", "请求含不支持字段；CLI 接口不接受 max_tokens、temperature 或 reasoning 覆盖。",
            )
        model = body.get("model", self.model_alias)
        if not isinstance(model, str) or model not in {self.model_alias, self.settings.model}:
            raise APIError("invalid_model", "本地 API 只代理配置中的 Astra 模型。")
        if (body.get("stream", False) is not False or body.get("n", 1) != 1
                or type(body.get("n", 1)) is not int):
            raise APIError("unsupported_request", "当前接口只支持 stream=false、n=1。")
        request = {"messages": validate_messages(body.get("messages"),
                                               max_bytes=self.settings.request_limit_bytes)}
        tools = validate_tools(body.get("tools"))
        if tools:
            for tool in tools:
                check_schema(tool["function"].get("parameters", {}))
            request["tools"] = tools
            choice = body.get("tool_choice", "auto")
            if not isinstance(choice, str) or choice not in {"auto", "none", "required"}:
                raise APIError("unsupported_request", "tool_choice 只支持 auto、none、required。")
            request["tool_choice"] = choice
        elif "tool_choice" in body:
            raise APIError("invalid_request", "tool_choice 必须与 tools 一同提供。")
        response_format = body.get("response_format")
        if response_format is not None:
            if (not isinstance(response_format, dict) or set(response_format) != {"type", "json_schema"}
                    or response_format["type"] != "json_schema"):
                raise APIError("unsupported_request", "response_format 只支持 json_schema。")
            definition = response_format["json_schema"]
            if (not isinstance(definition, dict) or set(definition) - {"name", "schema", "strict"}
                    or not isinstance(definition.get("name"), str) or not definition["name"]
                    or not isinstance(definition.get("schema"), dict)
                    or ("strict" in definition and not isinstance(definition["strict"], bool))):
                raise APIError("invalid_request", "response_format.json_schema 格式无效。")
            if tools:
                raise APIError("unsupported_request", "tools 与 response_format 不能同时使用。")
            check_schema(definition["schema"])
            request["response_schema"] = definition["schema"]
        if len(canonical(request)) > self.settings.request_limit_bytes:
            raise APIError("request_too_large", "请求超过字节上限。")
        return request

    @staticmethod
    def _proposal(result):
        """Normalize a malformed tool decision so the model can see and repair it."""
        declarations = result.get("tool_calls") if isinstance(result, dict) else None
        calls = []
        for index, call in enumerate(declarations if isinstance(declarations, list) else []):
            if not isinstance(call, dict):
                continue
            name = call.get("name")
            if not isinstance(name, str) or not name:
                name = "invalid_tool_name"
            try:
                arguments = canonical(call.get("arguments"))
            except APIError:
                arguments = b'{"_unserializable":true}'
            calls.append({"id": f"proposal_{index}", "type": "function", "function": {
                "name": name, "arguments": arguments.decode("utf-8")}})
        content = result.get("content") if isinstance(result, dict) else None
        if not isinstance(content, str):
            content = None
        if not calls:
            return None
        return {"role": "assistant", "content": content, "tool_calls": calls}

    def response(self, answer, request, request_id):
        result = answer["result"]
        calls = []
        if request.get("tools"):
            if not isinstance(result, dict) or set(result) != {"content", "tool_calls"}:
                raise APIError("schema_mismatch", "工具决策必须含 content 与 tool_calls。")
            content, declarations = result["content"], result["tool_calls"]
            if content is not None and not isinstance(content, str):
                raise APIError("schema_mismatch", "工具决策 content 无效。")
            if not isinstance(declarations, list) or len(declarations) > 32:
                raise APIError("schema_mismatch", "工具决策 tool_calls 无效。")
            allowed = {tool["function"]["name"]: tool["function"] for tool in request["tools"]}
            for index, call in enumerate(declarations):
                if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
                    raise APIError("schema_mismatch", "工具决策格式无效。",
                                   assistant_message=self._proposal(result))
                name = call["name"]
                if not isinstance(name, str) or name not in allowed:
                    raise APIError("schema_mismatch",
                                   f"未声明工具 {name!r}；可用工具为 {sorted(allowed)}",
                                   assistant_message=self._proposal(result))
                if not isinstance(call["arguments"], dict):
                    raise APIError("schema_mismatch", "工具参数必须是 JSON 对象。",
                                   assistant_message=self._proposal(result))
                try:
                    validate(call["arguments"], allowed[name].get("parameters", {}))
                except APIError as error:
                    # Correctable protocol error, not a transport failure: return
                    # the proposal so the loop can ask the model to fix it.
                    raise APIError(error.code, str(error),
                                   assistant_message=self._proposal(result)) from None
                calls.append({"id": f"call_{request_id}_{index}", "type": "function",
                              "function": {"name": name, "arguments": canonical(call["arguments"]).decode("utf-8")}})
            if request["tool_choice"] == "none" and calls:
                raise APIError("schema_mismatch", "tool_choice=none 不允许工具调用。")
            if request["tool_choice"] == "required" and not calls:
                raise APIError("schema_mismatch", "tool_choice=required 必须返回工具调用。")
        elif request.get("response_schema") is not None:
            validate(result, request["response_schema"])
            content = canonical(result).decode("utf-8")
        else:
            if not isinstance(result, str):
                raise APIError("schema_mismatch", "模型响应必须是文本。")
            content = result
        if content is None and not calls:
            raise APIError("schema_mismatch", "模型响应不能同时缺少文本和工具调用。")
        message = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = calls
        response = {
            "id": "chatcmpl-" + request_id, "object": "chat.completion", "created": int(time.time()),
            "model": self.settings.model, "choices": [{"index": 0, "message": message,
                                                       "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": answer["usage"], "rsi": {**answer["metadata"], "request_id": request_id,
                "tool_transport": "structured_host_actions_not_cli_builtin_tools",
                "budget_unit": "reserved_cli_cost_microusd"},
        }
        if len(canonical(response)) > self.settings.response_limit_bytes:
            raise APIError("upstream_too_large", "封装后的模型响应超过字节上限。")
        return response

    def complete(self, body, *, request_id=None):
        request_id = request_id or "r-" + secrets.token_hex(16)
        if not isinstance(request_id, str) or not ID.fullmatch(request_id):
            raise APIError("invalid_request_id", "request_id 格式无效。")
        request = self.prepare(body)
        digest = hashlib.sha256(canonical({
            "request": request, "contract": self.settings.contract(),
        })).hexdigest()
        replay = self.store.peek(request_id, digest)
        if replay is not None:
            self.upstream_verified = replay["rsi"]["upstream_verified"]
            return replay
        if not self.slots.acquire(blocking=False):
            raise APIError("api_busy", "本地模型调用并发额度已满；请求未预扣预算。",
                           delivery="not_sent")
        try:
            return self._complete(request, request_id)
        finally:
            self.slots.release()

    def _complete(self, request, request_id):
        digest = hashlib.sha256(canonical({"request": request, "contract": self.settings.contract()})).hexdigest()
        # Crash-recovery replay is always safe and must work even while the
        # upstream circuit is open.
        replay = self.store.peek(request_id, digest)
        if replay is not None:
            self.upstream_verified = replay["rsi"]["upstream_verified"]
            return replay
        if not self.circuit.allow():
            raise APIError("circuit_open",
                           "共享 API 熔断已打开；本次请求未预扣预算。请先运行恢复探针。")
        units = dollars_to_micro(self.settings.max_budget_usd_per_call)
        begun = False
        answered = False
        try:
            outcome = self.store.begin(request_id, digest, units)
            if outcome[0] == "replay":
                self.upstream_verified = outcome[1]["rsi"]["upstream_verified"]
                return outcome[1]
            begun = True
            # One invocation per id, even if old config/error flags request
            # retries. A killed local CLI may still be running/billing upstream.
            # Recovery is a persisted-result read or an explicitly admitted NEW
            # session decision; never another reservation for the same request.
            answer = self.backend.invoke(request)
            answered = True
            self.store.record_accounting(request_id, {
                "reported_cost_usd": answer["metadata"].get("total_cost_usd"),
                **answer["usage"],
            })
            result = self.response(answer, request, request_id)
            self.store.finish(request_id, response=result)
            self.circuit.success()
            self.upstream_verified = result["rsi"]["upstream_verified"]
            return result
        except APIError as error:
            if answered:
                error.delivery = "completed"
            self.circuit.failure(error.code)
            if begun:
                if error.accounting is not None:
                    self.store.record_accounting(request_id, error.accounting)
                self.store.finish(request_id, error=error)
            raise
        except Exception:
            error = APIError("backend_failed", "模型适配器执行失败；未返回未经校验的结果。",
                             delivery="completed" if answered else "unknown")
            self.circuit.failure(error.code)
            if begun:
                self.store.finish(request_id, error=error)
            raise error from None

    def recover_response(self, messages, *, request_id, tools=None):
        """Journal-only lookup: no slot, circuit probe, reservation or backend call."""
        if not isinstance(request_id, str) or not ID.fullmatch(request_id):
            raise APIError("invalid_request_id", "request_id 格式无效。")
        body = {"model": self.model_alias, "messages": messages, "stream": False}
        if tools:
            body.update(tools=tools, tool_choice="auto")
        request = self.prepare(body)
        digest = hashlib.sha256(canonical({
            "request": request, "contract": self.settings.contract(),
        })).hexdigest()
        response = self.store.peek(request_id, digest)
        if response is None:
            # peek already rejects every charged pending id. None therefore
            # proves this client's durable gate never admitted an invocation.
            raise APIError("response_not_found", "该ID没有已预留调用或可恢复响应；未调用模型。",
                           delivery="not_sent", details={"request_id": request_id})
        return response

    def chat(self, messages, *, request_id=None, tools=None, tool_choice="auto", response_format=None):
        body = {"model": self.model_alias, "messages": messages, "stream": False}
        if tools is not None:
            body.update(tools=tools, tool_choice=tool_choice)
        if response_format is not None:
            body["response_format"] = response_format
        return self.complete(body, request_id=request_id)
