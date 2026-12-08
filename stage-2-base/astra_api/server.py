"""Loopback-only project API; never accepts code, credentials, or upstream URLs."""

import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import secrets
import socket
import threading

from .contracts import parse_json
from .errors import APIError

REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")


class ProjectServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, address, client, token, *, request_limit_bytes=524288,
                 input_deadline_seconds=15):
        if address[0] != "127.0.0.1":
            raise APIError("unsafe_bind", "服务仅允许监听 127.0.0.1；外部发布需要另行配置可信网关。")
        if not isinstance(token, str) or len(token.encode("utf-8")) < 32:
            raise APIError("missing_local_token", "RSI_API_TOKEN 至少需要 32 个 UTF-8 字节。")
        self.client = client
        self.token_digest = hashlib.sha256(token.encode("utf-8")).digest()
        self.request_limit_bytes = request_limit_bytes
        self.input_deadline_seconds = input_deadline_seconds
        self.connection_slots = threading.BoundedSemaphore(16)
        super().__init__(address, Handler)

    def process_request(self, request, client_address):
        if not self.connection_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.connection_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connection_slots.release()

    def handle_error(self, request, client_address):
        # Socketserver's default prints an arbitrary exception and traceback.
        # Unexpected failures are not an excuse to leak request/credential data.
        return

    def authorized(self, authorization):
        if not isinstance(authorization, str) or not authorization.startswith("Bearer "):
            return False
        supplied = hashlib.sha256(authorization[7:].encode("utf-8")).digest()
        return hmac.compare_digest(self.token_digest, supplied)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "RSI-Astra/1"
    sys_version = ""

    def setup(self):
        super().setup()
        self.connection.settimeout(15)
        self.input_timer = threading.Timer(self.server.input_deadline_seconds, self.abort_input)
        self.input_timer.daemon = True
        self.input_timer.start()

    def abort_input(self):
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def stop_input_timer(self):
        self.input_timer.cancel()

    def finish(self):
        self.stop_input_timer()
        super().finish()

    def log_message(self, format, *args):
        # The base class logs request lines; ours intentionally logs no headers,
        # query strings, prompts, exception text or model response.
        return

    def reply(self, status, value):
        self.stop_input_timer()
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.close_connection = True
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass

    def reject(self, status, code, message):
        self.reply(status, {"error": {"code": code, "message": message}})

    def check_auth(self):
        if self.headers.get_all("Authorization", []) == []:
            self.reject(401, "unauthorized", "需要本地 API Bearer token。")
            return False
        if len(self.headers.get_all("Authorization", [])) != 1:
            self.reject(401, "unauthorized", "本地 API 认证失败。")
            return False
        if not self.server.authorized(self.headers["Authorization"]):
            self.reject(401, "unauthorized", "本地 API 认证失败。")
            return False
        # Avoid browser-origin access to a local credentialed API.
        if self.headers.get("Origin"):
            self.reject(403, "browser_origin", "此 API 不接受浏览器跨源请求。")
            return False
        return True

    def do_GET(self):
        self.stop_input_timer()  # Full headers have been read; no body is accepted.
        if not self.check_auth():
            return
        if self.path == "/healthz":
            self.reply(200, self.server.client.info())
        elif self.path == "/v1/models":
            self.reply(200, {"object": "list", "data": [{
                "id": self.server.client.model_alias, "object": "model", "owned_by": "company-adapter",
            }]})
        else:
            self.reject(404, "not_found", "接口不存在。")

    def do_POST(self):
        if not self.check_auth():
            return
        if self.path != "/v1/chat/completions":
            self.reject(404, "not_found", "接口不存在。")
            return
        # No chunked transfer, duplicate lengths or implicit read-to-EOF.
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or self.headers.get("Transfer-Encoding"):
            self.reject(400, "invalid_length", "请求必须带唯一 Content-Length。")
            return
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            self.reject(415, "content_type", "Content-Type 必须是 application/json。")
            return
        try:
            length = int(lengths[0])
        except ValueError:
            length = -1
        if not 1 <= length <= self.server.request_limit_bytes:
            self.reject(413, "request_too_large", "请求为空或超过字节上限。")
            return
        request_id = self.headers.get("X-Request-Id", "r-" + secrets.token_hex(16))
        if not REQUEST_ID.fullmatch(request_id):
            self.reject(400, "invalid_request_id", "X-Request-Id 格式无效。")
            return
        try:
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise APIError("incomplete_request", "请求体不完整。")
            self.stop_input_timer()  # Model duration is separately bounded by the adapter.
            body = parse_json(raw)
            result = self.server.client.complete(body, request_id=request_id)
            self.reply(200, result)
        except APIError as error:
            status = {
                "budget_exceeded": 429, "request_conflict": 409,
                "api_busy": 503,
                "request_uncertain": 409, "request_in_progress": 409,
                "upstream_timeout": 504, "upstream_connection": 502,
                "upstream_http_error": 502,
            }.get(error.code, 400 if error.code.startswith(("invalid_", "unsupported_"))
                  or error.code in {"request_too_large", "incomplete_request"} else 502)
            self.reply(status, {"error": error.public(), "request_id": request_id})
        except (socket.timeout, ConnectionResetError):
            self.reject(408, "request_timeout", "本地请求读取超时或中断。")
        except Exception:
            # Do not expose traceback, paths, secrets or arbitrary exception text.
            self.reject(500, "internal_error", "本地 API 内部错误；请检查宿主侧验收状态。")

    def do_OPTIONS(self):
        self.reject(405, "method_not_allowed", "不支持浏览器预检。")


def serve(client, token, *, port=8765):
    with ProjectServer(("127.0.0.1", port), client, token,
                       request_limit_bytes=client.settings.request_limit_bytes) as server:
        print(f"RSI Astra API listening on http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever(poll_interval=0.25)
