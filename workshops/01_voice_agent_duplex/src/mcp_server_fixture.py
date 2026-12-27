"""Workshop 1: Isolated local loopback MCP order-lookup fixture.

Consolidated from Handbook 04 §7.2. Provides:
1. A zero-external-dependency stdlib HTTP JSON-RPC 2.0 loopback server bound
   strictly to ``http://127.0.0.1:<port>/mcp`` for Tier-0 CPU verification.
2. An optional ``FastMCP`` factory when ``mcp`` (modelcontextprotocol/python-sdk)
   is installed in a Tier-1/2 voice-agent environment.
"""
from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time
from typing import Any, Iterator
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

DEFAULT_ORDERS: dict[str, dict[str, Any]] = {
    "demo": {"order_id": "demo", "status": "out_for_delivery", "eta_minutes": 18},
    "42": {"order_id": "42", "status": "out_for_delivery", "eta_minutes": 18},
    "99": {"order_id": "99", "status": "packed_at_hub", "eta_minutes": 45},
}


def validate_loopback_mcp_url(url: str) -> tuple[str, int, str]:
    """Enforce strict local loopback binding ``http://127.0.0.1:<port>/mcp``."""
    endpoint = urlsplit(url)
    if (
        endpoint.scheme != "http"
        or endpoint.hostname != "127.0.0.1"
        or endpoint.path != "/mcp"
        or not endpoint.port
    ):
        raise ValueError(
            f"Expected local loopback URL http://127.0.0.1:PORT/mcp, got {url!r}"
        )
    return endpoint.hostname, int(endpoint.port), endpoint.path


def lookup_order_status_sync(order_id: str, *, delay_s: float = 0.0) -> dict[str, Any]:
    """Deterministic spoken-friendly order lookup tool."""
    if delay_s > 0:
        time.sleep(delay_s)
    key = str(order_id).strip()
    if key in DEFAULT_ORDERS:
        return dict(DEFAULT_ORDERS[key])
    return {"order_id": key, "status": "out_for_delivery", "eta_minutes": 18}


class LoopbackOrderMCPServer:
    """Thread-backed local loopback JSON-RPC 2.0 MCP fixture on ``127.0.0.1``."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0, path: str = "/mcp", delay_s: float = 0.0) -> None:
        if host != "127.0.0.1" or path != "/mcp":
            raise ValueError("LoopbackOrderMCPServer only binds 127.0.0.1 and /mcp")
        self.host = host
        self.requested_port = port
        self.path = path
        self.delay_s = max(0.0, float(delay_s))
        self.call_count = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("Server not started")
        actual_port = self._server.server_address[1]
        return f"http://{self.host}:{actual_port}{self.path}"

    def start(self) -> str:
        fixture = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                if self.path != fixture.path:
                    self.send_error(404, "Not Found")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                req_id = req.get("id", 1)
                method = req.get("method", "")
                params = req.get("params") or {}

                if method == "initialize":
                    result: dict[str, Any] = {
                        "protocolVersion": "2025-03-26",
                        "serverInfo": {"name": "voice-order-tools", "version": "1.0.0"},
                        "capabilities": {"tools": {}},
                    }
                elif method == "tools/list":
                    result = {
                        "tools": [
                            {
                                "name": "lookup_order_status",
                                "description": "Return concise spoken-friendly order status.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "order_id": {"type": "string"},
                                        "delay_s": {"type": "number"},
                                    },
                                    "required": ["order_id"],
                                },
                            }
                        ]
                    }
                elif method == "tools/call":
                    tool_name = params.get("name")
                    args = params.get("arguments") or {}
                    if tool_name != "lookup_order_status":
                        self._send_json(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "isError": True,
                                    "content": [{"type": "text", "text": f"Unknown tool: {tool_name}"}],
                                },
                            }
                        )
                        return
                    fixture.call_count += 1
                    per_call_delay = float(args.get("delay_s", fixture.delay_s))
                    payload = lookup_order_status_sync(str(args.get("order_id", "demo")), delay_s=per_call_delay)
                    result = {
                        "isError": False,
                        "content": [{"type": "text", "text": json.dumps(payload)}],
                    }
                else:
                    self._send_json(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32601, "message": f"Method not found: {method}"},
                        }
                    )
                    return

                self._send_json({"jsonrpc": "2.0", "id": req_id, "result": result})

            def _send_json(self, body: dict[str, Any]) -> None:
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self._server = ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


@contextmanager
def running_loopback_mcp(port: int = 0, delay_s: float = 0.0) -> Iterator[LoopbackOrderMCPServer]:
    """Context manager launching an isolated local loopback MCP server."""
    srv = LoopbackOrderMCPServer(port=port, delay_s=delay_s)
    srv.start()
    try:
        yield srv
    finally:
        srv.stop()


def call_loopback_mcp_tool(
    url: str,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    timeout_s: float = 5.0,
) -> str:
    """Invoke a tool on the local loopback JSON-RPC 2.0 MCP fixture using stdlib urllib."""
    validate_loopback_mcp_url(url)
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
    ).encode("utf-8")
    req = Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    # Bypass system HTTP proxies for strict 127.0.0.1 loopback calls.
    from urllib.request import ProxyHandler, build_opener

    opener = build_opener(ProxyHandler({}))
    with opener.open(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if "error" in payload:
        raise RuntimeError(f"MCP error: {payload['error']}")
    result = payload.get("result", {})
    if result.get("isError"):
        raise RuntimeError(f"MCP tool failed: {result}")
    chunks = result.get("content", [])
    return " ".join(c.get("text", "") for c in chunks).strip()


def build_fastmcp_server(mcp_url: str | None = None) -> Any:
    """Optional Tier-1/2 FastMCP adapter when ``mcp`` package is installed."""
    from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

    url = mcp_url or os.environ.get("MCP_SERVER_URL", "http://127.0.0.1:8765/mcp")
    host, port, path = validate_loopback_mcp_url(url)
    mcp_srv = FastMCP("voice-order-tools", host=host, port=port, streamable_http_path=path)

    @mcp_srv.tool()
    async def lookup_order_status(order_id: str) -> dict[str, Any]:
        """Return concise spoken-friendly order status for voice agents."""
        return lookup_order_status_sync(order_id)

    return mcp_srv


if __name__ == "__main__":
    with running_loopback_mcp(port=0) as srv:
        raw = call_loopback_mcp_tool(srv.url, "lookup_order_status", {"order_id": "demo"})
        parsed = json.loads(raw)
        assert parsed["order_id"] == "demo" and parsed["eta_minutes"] == 18
        print(json.dumps({"mcp_url": srv.url, "fixture_check": parsed}, indent=2))
