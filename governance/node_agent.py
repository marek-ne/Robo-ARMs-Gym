"""Node-side gym runner agent.

Talks OpenAI-style chat completions so the AI gateway can admit or wait.
Optional reserve/release hooks drain and restore whatever holds the card.
Public JSON never includes host names or process lists.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from governance.admit import MIN_FREE_MIB, card_busy, query_gpu
from governance.public import PROBE_PUBLIC, WORKER, publicize_receipt, scrub

GpuQuery = Callable[[], dict[str, Any]]
RunCmd = Callable[[list[str]], Any]


def lease_path() -> Path:
    raw = os.environ.get("ROBOARM_LEASE") or ""
    if raw:
        return Path(raw)
    return Path(os.environ.get("TMPDIR") or "/tmp") / "robo-arm-gym-lease.json"


def read_lease(path: Path | None = None) -> dict[str, Any] | None:
    dest = path or lease_path()
    if not dest.is_file():
        return None
    try:
        data = json.loads(dest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    until = float(data.get("until") or 0)
    if until and until < time.time():
        dest.unlink(missing_ok=True)
        return None
    return data


def write_lease(payload: dict[str, Any], path: Path | None = None) -> None:
    dest = path or lease_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def clear_lease(path: Path | None = None, *, run_id: str | None = None) -> None:
    dest = path or lease_path()
    current = read_lease(dest)
    if run_id and current and str(current.get("run_id") or "") not in {"", run_id}:
        return
    dest.unlink(missing_ok=True)


def _run_hook(command: str | None, *, run: RunCmd | None = None) -> dict[str, Any]:
    if not command:
        return {"ran": False, "ok": True}
    runner = run or subprocess.run
    completed = runner(command, shell=True, capture_output=True, text=True, check=False)
    code = getattr(completed, "returncode", 1)
    return {"ran": True, "ok": code == 0, "code": code}


def status(*, gpu: GpuQuery | None = None, min_free_mib: int = MIN_FREE_MIB) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "admitted": False,
        "reason": "busy",
        "worker": WORKER,
        "model": PROBE_PUBLIC,
        "route": "ai-gateway",
    }
    lease = read_lease()
    try:
        stats = (gpu or query_gpu)()
    except FileNotFoundError:
        receipt["reason"] = "runner-unready"
        return publicize_receipt(receipt)
    except Exception:
        receipt["reason"] = "busy"
        return publicize_receipt(receipt)
    busy = card_busy(stats, min_free_mib=min_free_mib)
    if busy:
        if lease:
            receipt["reason"] = "busy"
            receipt["lease"] = "held"
        return publicize_receipt(receipt)
    receipt["admitted"] = True
    receipt["reason"] = "ok"
    if lease:
        receipt["lease"] = "held"
    return publicize_receipt(receipt)


def begin_reserve(run_id: str, *, run: RunCmd | None = None) -> dict[str, Any]:
    """Start draining this runner once. Does not wait for the card to be free."""
    current = read_lease()
    if current and str(current.get("run_id") or "") == run_id and current.get("state") in {"draining", "held"}:
        return {"ok": True, "started": False, "state": current.get("state")}
    write_lease(
        {
            "run_id": run_id,
            "state": "draining",
            "until": time.time() + float(os.environ.get("ROBOARM_ADMIT_TIMEOUT_S") or 2700),
            "worker": WORKER,
        }
    )
    hook = _run_hook(os.environ.get("ROBOARM_GPU_RESERVE_CMD"), run=run)
    return {"ok": bool(hook.get("ok", True)), "started": True, "hook": hook}


def reserve(
    run_id: str,
    *,
    gpu: GpuQuery | None = None,
    timeout_s: float | None = None,
    interval_s: float = 5.0,
    sleep_fn: Callable[[float], None] | None = None,
    now_fn: Callable[[], float] | None = None,
    run: RunCmd | None = None,
) -> dict[str, Any]:
    """Ask this runner to become free. Runs the optional reserve hook, then waits."""
    timeout = float(timeout_s if timeout_s is not None else os.environ.get("ROBOARM_ADMIT_TIMEOUT_S") or 2700)
    sleep = sleep_fn or time.sleep
    now = now_fn or time.time
    deadline = now() + timeout
    write_lease(
        {
            "run_id": run_id,
            "state": "draining",
            "until": deadline,
            "worker": WORKER,
        }
    )
    _run_hook(os.environ.get("ROBOARM_GPU_RESERVE_CMD"), run=run)
    while True:
        current = status(gpu=gpu)
        if current.get("admitted"):
            write_lease(
                {
                    "run_id": run_id,
                    "state": "held",
                    "until": now() + timeout,
                    "worker": WORKER,
                }
            )
            current["waited_s"] = round(timeout - max(0.0, deadline - now()), 1)
            return current
        if now() >= deadline:
            current["reason"] = "capacity-timeout"
            current["admitted"] = False
            return publicize_receipt(current)
        sleep(interval_s)


def release(run_id: str | None = None, *, run: RunCmd | None = None) -> dict[str, Any]:
    clear_lease(run_id=run_id)
    hook = _run_hook(os.environ.get("ROBOARM_GPU_RELEASE_CMD"), run=run)
    return {"ok": True, "worker": WORKER, "released": True, "hook": hook.get("ok", True)}


def parse_run_id(message: str) -> str:
    for part in message.replace(",", " ").split():
        if part.lower().startswith("reserve:"):
            return part.split(":", 1)[-1].strip()
    return ""


def completion_body(*, content: str, model: str = PROBE_PUBLIC) -> dict[str, Any]:
    return {
        "id": "gym-probe",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def handle_probe(
    payload: dict[str, Any],
    *,
    gpu: GpuQuery | None = None,
    run: RunCmd | None = None,
) -> tuple[int, dict[str, Any]]:
    messages = payload.get("messages") or []
    text = ""
    if messages and isinstance(messages[-1], dict):
        text = str(messages[-1].get("content") or "")
    run_id = parse_run_id(text) or str(payload.get("run_id") or "")
    current = status(gpu=gpu)
    if current.get("admitted"):
        if run_id:
            write_lease(
                {
                    "run_id": run_id,
                    "state": "held",
                    "until": time.time() + float(os.environ.get("ROBOARM_ADMIT_TIMEOUT_S") or 2700),
                    "worker": WORKER,
                }
            )
        return 200, completion_body(content="ready")
    if run_id:
        begin_reserve(run_id, run=run)
    return 503, {"error": {"message": "busy", "type": "capacity"}}


def make_handler(*, gpu: GpuQuery | None = None) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys_stderr = __import__("sys").stderr
            sys_stderr.write("%s - %s\n" % (self.address_string(), scrub(fmt % args)))

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path in {"/health", "/v1/health"}:
                self._send(200, status(gpu=gpu))
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path.rstrip("/")
            if not path.endswith("chat/completions"):
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send(400, {"error": "invalid json"})
                return
            if not isinstance(payload, dict):
                self._send(400, {"error": "invalid json"})
                return
            code, body = handle_probe(payload, gpu=gpu)
            self._send(code, body)

    return Handler


def serve(
    *,
    host: str | None = None,
    port: int | None = None,
    gpu: GpuQuery | None = None,
) -> None:
    bind = host or os.environ.get("ROBOARM_AGENT_BIND") or "127.0.0.1"
    listen = int(port if port is not None else os.environ.get("ROBOARM_AGENT_PORT") or 14021)
    httpd = ThreadingHTTPServer((bind, listen), make_handler(gpu=gpu))
    print(json.dumps({"worker": WORKER, "bind": bind, "port": httpd.server_address[1]}))
    httpd.serve_forever()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gym runner node agent")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    res = sub.add_parser("reserve")
    res.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID") or "local")
    rel = sub.add_parser("release")
    rel.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID") or "")
    srv = sub.add_parser("serve")
    srv.add_argument("--bind", default=None)
    srv.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)
    if args.cmd == "status":
        print(json.dumps(status(), indent=2))
        return 0 if status().get("admitted") else 2
    if args.cmd == "reserve":
        receipt = reserve(str(args.run_id))
        print(json.dumps(receipt, indent=2))
        return 0 if receipt.get("admitted") else 2
    if args.cmd == "release":
        print(json.dumps(release(str(args.run_id) or None), indent=2))
        return 0
    serve(host=args.bind, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
