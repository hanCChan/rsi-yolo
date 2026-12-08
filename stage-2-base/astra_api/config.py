"""Operator-owned configuration. Account credentials remain inside ducc."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import os
from pathlib import Path
import re

import yaml

from .errors import APIError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "api.yaml"


def dollars_to_micro(value):
    if isinstance(value, bool):
        raise APIError("invalid_config", "美元预算必须是有限正数，最多六位小数。")
    try:
        amount = Decimal(str(value))
        scaled = amount * 1000000
        if not amount.is_finite() or amount <= 0 or scaled != scaled.to_integral_value():
            raise ValueError()
        if scaled > 1000000000000:
            raise ValueError()
        return int(scaled)
    except (InvalidOperation, TypeError, ValueError):
        raise APIError("invalid_config", "美元预算必须是有限正数，最多六位小数。") from None


@dataclass(frozen=True)
class Settings:
    backend: str
    cli: str
    model: str
    model_alias: str
    effort: str
    username: str
    timeout_seconds: int
    max_budget_usd_per_call: str
    max_calls: int
    max_reserved_cost_microusd: int
    max_attempts_per_request: int
    max_concurrency: int
    request_limit_bytes: int
    response_limit_bytes: int
    state_dir: Path
    host: str
    port: int
    token_env: str

    def contract(self):
        # No secret, token, full HOME, or raw environment is ever journaled.
        return {"schema_version": 1, "adapter_contract_version": 2,
                "backend": self.backend, "cli": self.cli,
                "model": self.model, "model_alias": self.model_alias, "effort": self.effort,
                "username": self.username, "timeout_seconds": self.timeout_seconds,
                "max_budget_usd_per_call": self.max_budget_usd_per_call}


def load_settings(path=CONFIG, *, mode=None, environ=None):
    env = os.environ if environ is None else environ
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            value = yaml.safe_load(stream)
    except (OSError, yaml.YAMLError):
        raise APIError("invalid_config", "无法读取宿主 API 配置。") from None
    fields = {"schema_version", "backend", "cli", "model", "model_alias", "effort", "username_env",
              "timeout_seconds", "max_budget_usd_per_call", "max_calls", "max_reserved_usd",
              "max_attempts_per_request", "max_concurrency", "request_limit_bytes",
              "response_limit_bytes", "state_dir", "local"}
    # `type(...) is not int` because True == 1 would let `schema_version: true` through.
    if (not isinstance(value, dict) or set(value) != fields
            or type(value["schema_version"]) is not int or value["schema_version"] != 1):
        raise APIError("invalid_config", "宿主 API 配置字段或版本无效。")
    backend = mode or value["backend"]
    if backend not in {"ducc_cli", "mock"}:
        raise APIError("invalid_config", "backend 必须为 ducc_cli 或明确标记的 mock。")
    for name in ("cli", "model", "model_alias", "effort", "username_env", "state_dir"):
        if not isinstance(value[name], str) or not value[name] or "\x00" in value[name]:
            raise APIError("invalid_config", f"{name} 配置无效。")
    if value["effort"] not in {"low", "medium", "high", "max"}:
        raise APIError("invalid_config", "effort 必须是 CLI 公布的档位。")
    username = env.get(value["username_env"], "")
    if backend == "ducc_cli" and not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", username):
        raise APIError("missing_account", f"请在宿主环境设置 {value['username_env']} 为自己的公司账号。")
    if backend == "mock":
        username = "mock-no-login"
    for name, maximum in (("timeout_seconds", 3600), ("max_calls", 100000),
                          ("max_attempts_per_request", 3), ("max_concurrency", 8),
                          ("request_limit_bytes", 10485760),
                          ("response_limit_bytes", 16777216)):
        number = value[name]
        if isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= maximum:
            raise APIError("invalid_config", f"{name} 配置无效。")
    local = value["local"]
    if not isinstance(local, dict) or set(local) != {"host", "port", "token_env"}:
        raise APIError("invalid_config", "local 配置格式无效。")
    if local["host"] != "127.0.0.1":
        raise APIError("unsafe_bind", "只能监听 127.0.0.1。")
    if (isinstance(local["port"], bool) or not isinstance(local["port"], int)
            or not 1 <= local["port"] <= 65535 or not isinstance(local["token_env"], str)):
        raise APIError("invalid_config", "本地端口或 token_env 配置无效。")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", local["token_env"]):
        raise APIError("invalid_config", "本地 token 环境变量名称无效。")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", value["username_env"]):
        raise APIError("invalid_config", "账号环境变量名称无效。")
    state = (ROOT / value["state_dir"]).resolve()
    if not state.is_relative_to(ROOT) or state == ROOT:
        raise APIError("unsafe_state_dir", "API 状态目录必须位于 stage-2-base 内。")
    call_micro = dollars_to_micro(value["max_budget_usd_per_call"])
    total_micro = dollars_to_micro(value["max_reserved_usd"])
    if call_micro > total_micro:
        raise APIError("invalid_config", "单次预算不能大于总预留预算。")
    return Settings(
        backend=backend, cli=value["cli"], model=value["model"], model_alias=value["model_alias"],
        effort=value["effort"], username=username, timeout_seconds=value["timeout_seconds"],
        max_budget_usd_per_call=format(Decimal(call_micro) / 1000000, "f"),
        max_calls=value["max_calls"], max_reserved_cost_microusd=total_micro,
        max_attempts_per_request=value["max_attempts_per_request"],
        max_concurrency=value["max_concurrency"],
        request_limit_bytes=value["request_limit_bytes"], response_limit_bytes=value["response_limit_bytes"],
        state_dir=state, host=local["host"], port=local["port"], token_env=local["token_env"],
    )
