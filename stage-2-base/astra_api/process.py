"""Finite subprocess execution for the trusted company CLI, not a Python sandbox."""

import os
from pathlib import Path
import selectors
import signal
import subprocess
import threading
import time

from .errors import APIError
from .contracts import parse_json


def _capture_streams():
    """Open opt-in raw stdout/stderr capture files for diagnostics.

    Disabled by default.  Set RSI_CLI_CAPTURE_DIR to a private directory when
    diagnosing a CLI failure; the files contain the model response and CLI
    stderr, so treat them as research data, not as a public artifact.
    """
    raw = os.environ.get("RSI_CLI_CAPTURE_DIR")
    if not raw:
        return None, None
    try:
        directory = Path(raw)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        stem = f"cli-{os.getpid()}-{threading.get_ident()}-{time.time_ns()}"
        stdout = (directory / f"{stem}.stdout.json").open("wb")
        stderr = (directory / f"{stem}.stderr.txt").open("wb")
        return stdout, stderr
    except OSError:
        return None, None


def run_bounded(command, prompt, *, cwd, env, timeout, output_limit):
    started = time.monotonic()
    capture_out, capture_err = _capture_streams()
    try:
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, start_new_session=True, close_fds=True,
        )
    except (OSError, ValueError):
        for stream in (capture_out, capture_err):
            if stream:
                stream.close()
        raise APIError("cli_unavailable", "无法启动已配置的公司 CLI。",
                       delivery="not_sent") from None
    selector = selectors.DefaultSelector()
    output = bytearray()
    total_output = 0
    stderr_tail = bytearray()
    remaining = memoryview(prompt)
    stdin_written = 0

    def details(category, **extra):
        value = {"category": category, "stdout_bytes": len(output),
                 "stderr_bytes": total_output - len(output),
                 "stdin_bytes_written": stdin_written,
                 "diagnostics_available": bool(capture_out and capture_err), **extra}
        if capture_out and capture_err:
            value.update(stdout_file=str(Path(capture_out.name).resolve()),
                         stderr_file=str(Path(capture_err.name).resolve()))
        return value

    def timeout_error(phase):
        return APIError(
            "upstream_timeout", "公司 CLI 调用超时；上游是否完成或取消未知，禁止自动重发。",
            delivery="unknown",
            details=details("local_timeout", phase=phase, timeout_seconds=timeout,
                            elapsed_seconds=time.monotonic() - started,
                            upstream_cancellation_confirmed=False),
        )
    try:
        for stream in (process.stdin, process.stdout, process.stderr):
            os.set_blocking(stream.fileno(), False)
        selector.register(process.stdout, selectors.EVENT_READ, "stdout")
        selector.register(process.stderr, selectors.EVENT_READ, "stderr")
        selector.register(process.stdin, selectors.EVENT_WRITE, "stdin")
        while selector.get_map():
            if time.monotonic() - started >= timeout:
                raise timeout_error("stream_io")
            for key, _ in selector.select(timeout=min(0.1, max(0.01, timeout - (time.monotonic() - started)))):
                stream = key.fileobj
                if key.data == "stdin":
                    if remaining:
                        try:
                            sent = os.write(stream.fileno(), remaining[:8192])
                            stdin_written += sent
                            remaining = remaining[sent:]
                        except BlockingIOError:
                            continue
                        except BrokenPipeError:
                            remaining = memoryview(b"")
                    if not remaining:
                        selector.unregister(stream)
                        stream.close()
                else:
                    try:
                        chunk = os.read(stream.fileno(), 8192)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(stream)
                        stream.close()
                        continue
                    total_output += len(chunk)
                    if total_output > output_limit:
                        raise APIError("upstream_too_large", "公司 CLI 输出超过字节上限。",
                                       delivery="unknown")
                    if key.data == "stdout":
                        output.extend(chunk)
                        if capture_out:
                            capture_out.write(chunk)
                    else:
                        stderr_tail.extend(chunk)
                        stderr_tail = stderr_tail[-8192:]
                        if capture_err:
                            capture_err.write(chunk)
                    # Never retain stderr in exceptions; the opt-in capture file
                    # is the only place raw CLI diagnostics can be inspected.
        try:
            code = process.wait(timeout=max(0.01, timeout - (time.monotonic() - started)))
        except subprocess.TimeoutExpired:
            raise timeout_error("wait_exit") from None
        if code:
            # ducc exits nonzero even for a valid error result envelope. Let its
            # adapter classify that envelope and retain reported fees/tokens.
            try:
                lines = [parse_json(line) for line in bytes(output).splitlines() if line.strip()]
                results = [item for item in lines if isinstance(item, dict)
                           and item.get("type") == "result"]
                if len(results) == 1 and results[0].get("is_error") is True:
                    return bytes(output)
            except APIError:
                pass
            text = stderr_tail.decode("utf-8", errors="replace").lower()
            category = "unknown"
            if any(word in text for word in ("unauthorized", "forbidden", "permission denied", "login required")):
                category = "authentication_or_permission"
            elif any(word in text for word in ("rate limit", "429", "503", "connection reset", "econnreset")):
                category = "transient_transport"
            raise APIError("cli_failed", "公司CLI非零退出；原因类别与私有诊断位置见details，不能仅凭退出码认定权限问题。",
                           status=code, details=details(category, exit_code=code),
                           delivery="unknown")
        return bytes(output)
    finally:
        selector.close()
        for stream in (capture_out, capture_err):
            if stream:
                try:
                    stream.flush()
                    stream.close()
                except OSError:
                    pass
        # Only signal a still-running group. After a successful wait() the pid
        # has been reaped, so its process-group id may already be reused by an
        # unrelated process; killing it then would hit an innocent task.
        if process.poll() is None:
            # Trusted CLI children normally stay in this group; this is NOT the
            # adversarial process-tree guarantee required by the research sandbox.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream and not stream.closed:
                stream.close()
        if process.poll() is None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
