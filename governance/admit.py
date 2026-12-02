"""Admit a gym runner through the AI gateway, then confirm the card is free.

The virtual key stays in the process environment. It is never written to the receipt.
A cloud fallback model is a refusal: the probe alias must be the one with no fallback.
If the runner is busy, wait until it is free (or until the wait budget ends).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from governance.public import PERMANENT_REASONS, PROBE_PUBLIC, WORKER, public_reason, publicize_receipt

DEFAULT_BASE = "https://ai-gateway.fimpo.net/v1"
DEFAULT_MODEL = "robo-arm-gpu-probe"
MIN_FREE_MIB = 8192
CLOUD_MARKERS = (
    "gemini",
    "gpt-",
    "gpt4",
    "claude",
    "openrouter",
    "anthropic",
    "openai",
    "moonshot",
    "kimi",
)

GpuQuery = Callable[[], dict[str, Any]]
Probe = Callable[[str, str, str], dict[str, Any]]
OnWait = Callable[[dict[str, Any]], None]


def _cloud(name: str) -> bool:
    lowered = name.lower()
    return any(marker in lowered for marker in CLOUD_MARKERS)


def _local(name: str, requested: str) -> bool:
    lowered = name.lower()
    if _cloud(lowered):
        return False
    req = requested.lower()
    if lowered in {req, DEFAULT_MODEL, PROBE_PUBLIC}:
        return True
    if "gpu-probe" in lowered or "gym-probe" in lowered:
        return True
    # Backend aliases used by the gateway. Never copied onto GitHub receipts.
    if "node-d" in lowered or "node-d" in req:
        return True
    return False


def parse_memory(text: str) -> int:
    line = ""
    for raw in text.splitlines():
        if raw.strip():
            line = raw.strip()
            break
    if not line:
        raise ValueError("gpu query returned no memory row")
    free = int(line.split(",")[0].strip())
    return free


def parse_processes(text: str) -> list[str]:
    names: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("process_name"):
            continue
        names.append(line.split(",")[0].strip())
    return names


def _busy_substrings() -> tuple[str, ...]:
    raw = os.environ.get("ROBOARM_BUSY_PROCESS", "vllm")
    return tuple(part.strip().lower() for part in raw.split(",") if part.strip())


def card_busy(stats: dict[str, Any], *, min_free_mib: int = MIN_FREE_MIB) -> str | None:
    processes = [str(name) for name in stats.get("processes") or []]
    needles = _busy_substrings()
    if any(any(needle in name.lower() for needle in needles) for name in processes):
        return "busy"
    free = stats.get("free_mib")
    if free is None or int(free) < min_free_mib:
        return "busy"
    return None


def query_gpu(run: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Read free MiB and compute-app names via the local GPU tool."""
    import subprocess

    runner = run or subprocess.run

    def _call(args: list[str]) -> str:
        completed = runner(args, capture_output=True, text=True, check=False)
        if isinstance(completed, str):
            return completed
        code = getattr(completed, "returncode", 1)
        if code != 0:
            err = getattr(completed, "stderr", "") or ""
            raise RuntimeError(err.strip() or f"gpu query exited {code}")
        return getattr(completed, "stdout", "") or ""

    memory = _call(
        ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"]
    )
    apps = _call(
        ["nvidia-smi", "--query-compute-apps=process_name,used_gpu_memory", "--format=csv,noheader"]
    )
    return {"free_mib": parse_memory(memory), "processes": parse_processes(apps)}


def probe_gateway(
    base_url: str,
    key: str,
    model: str,
    *,
    timeout: float = 30.0,
    run_id: str | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"
    content = "Reply with the single word ready."
    rid = run_id or os.environ.get("GITHUB_RUN_ID") or ""
    if rid:
        content += f" reserve:{rid}"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 8,
            "temperature": 0,
            "metadata": {
                "tenant": "robo-arm",
                "app": "robo-arm",
                "paas": "fimpo",
                "stage": "train",
                "run_id": rid,
            },
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (compatible; RoboARMsGym/1.0)",
        },
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
            headers = {k.lower(): v for k, v in response.headers.items()}
            status = getattr(response, "status", 200)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        if exc.code in {408, 409, 425, 429, 500, 502, 503, 504}:
            raise RuntimeError(f"gateway HTTP {exc.code}: busy") from exc
        raise RuntimeError(f"gateway HTTP {exc.code}: {detail}") from exc
    latency_ms = (time.perf_counter() - started) * 1000.0
    served = str(payload.get("model") or "")
    header_model = str(headers.get("x-litellm-model-id") or "")
    return {
        "status": status,
        "model": served,
        "header_model": header_model,
        "request_id": str(headers.get("x-litellm-call-id") or headers.get("x-request-id") or ""),
        "probe_latency_ms": round(latency_ms, 1),
    }


def admit(
    *,
    base_url: str | None = None,
    key: str | None = None,
    model: str | None = None,
    gpu: GpuQuery | None = None,
    probe: Probe | None = None,
    min_free_mib: int = MIN_FREE_MIB,
) -> dict[str, Any]:
    """Return a public receipt. ``admitted`` is true only when both checks pass."""
    requested = model or os.environ.get("ROBOARM_GPU_MODEL") or DEFAULT_MODEL
    gateway = base_url or os.environ.get("AI_GATEWAY_BASE_URL") or DEFAULT_BASE
    token = key if key is not None else os.environ.get("AI_GATEWAY_KEY") or ""
    receipt: dict[str, Any] = {
        "admitted": False,
        "reason": "unconfigured",
        "requested_model": requested,
        "model": "",
        "worker": WORKER,
        "request_id": "",
        "probe_latency_ms": None,
        "route": "unconfigured",
    }
    if not token:
        receipt["reason"] = "gateway-key-missing"
        return publicize_receipt(receipt)

    do_probe = probe or (lambda base, token_, requested_: probe_gateway(base, token_, requested_))
    try:
        probed = do_probe(gateway, token, requested)
    except Exception as exc:
        detail = str(exc).replace(token, "***")
        receipt["reason"] = "busy" if "busy" in detail.lower() or "503" in detail else "probe-failed"
        receipt["route"] = "ai-gateway"
        receipt["error"] = detail
        return publicize_receipt(receipt)

    served = str(probed.get("model") or "")
    header_model = str(probed.get("header_model") or "")
    receipt["model"] = served
    receipt["request_id"] = str(probed.get("request_id") or "")
    receipt["probe_latency_ms"] = probed.get("probe_latency_ms")
    if _cloud(served) or (header_model and _cloud(header_model)):
        receipt["reason"] = "cloud-fallback"
        receipt["route"] = "cloud"
        return publicize_receipt(receipt)
    if not _local(served, requested):
        receipt["reason"] = "unexpected-model"
        receipt["route"] = "other"
        return publicize_receipt(receipt)
    receipt["route"] = "ai-gateway"
    receipt["worker"] = WORKER

    try:
        stats = (gpu or query_gpu)()
    except FileNotFoundError:
        receipt["reason"] = "runner-unready"
        return publicize_receipt(receipt)
    except Exception as exc:
        receipt["reason"] = "busy"
        receipt["error"] = str(exc)
        return publicize_receipt(receipt)

    busy = card_busy(stats, min_free_mib=min_free_mib)
    if busy:
        receipt["reason"] = "busy"
        return publicize_receipt(receipt)
    receipt["admitted"] = True
    receipt["reason"] = "ok"
    return publicize_receipt(receipt)


def wait_for_capacity(
    *,
    timeout_s: float | None = None,
    interval_s: float | None = None,
    admit_fn: Callable[..., dict[str, Any]] | None = None,
    reserve_fn: Callable[[], Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    now_fn: Callable[[], float] | None = None,
    on_wait: OnWait | None = None,
    **admit_kwargs: Any,
) -> dict[str, Any]:
    """Poll the gateway until a runner is free, or until the wait budget ends."""
    timeout = float(timeout_s if timeout_s is not None else os.environ.get("ROBOARM_ADMIT_TIMEOUT_S") or 2700)
    interval = float(interval_s if interval_s is not None else os.environ.get("ROBOARM_ADMIT_INTERVAL_S") or 30)
    sleep = sleep_fn or time.sleep
    now = now_fn or time.time
    started = now()
    deadline = started + timeout
    do_admit = admit_fn or (lambda: admit(**admit_kwargs))
    attempts = 0
    last: dict[str, Any] = {"admitted": False, "reason": "busy", "worker": WORKER, "model": PROBE_PUBLIC}
    while True:
        attempts += 1
        last = do_admit()
        last["attempts"] = attempts
        last["waited_s"] = round(max(0.0, now() - started), 1)
        if last.get("admitted"):
            return publicize_receipt(last) if "worker" in last else last
        reason = public_reason(last.get("reason"))
        last["reason"] = reason
        if reason in PERMANENT_REASONS:
            return last
        if now() >= deadline:
            last["admitted"] = False
            last["reason"] = "capacity-timeout"
            return publicize_receipt(last)
        if reserve_fn is not None:
            try:
                reserve_fn()
            except Exception:
                pass
        if on_wait is not None:
            on_wait(last)
        sleep(interval)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AI gateway gym-runner admit")
    parser.add_argument("--receipt", help="Write the public receipt JSON here")
    parser.add_argument("--wait", action="store_true", help="Wait until a runner is free")
    parser.add_argument("--pr", default="", help="Pull request number for status comments")
    args = parser.parse_args(argv)

    on_wait = None
    last_comment = {"t": 0.0}
    if args.pr:
        from governance.github_agent import post_comment, render

        def on_wait(receipt: dict[str, Any], pr: str = args.pr) -> None:
            now = time.time()
            if last_comment["t"] and now - last_comment["t"] < 600:
                return
            last_comment["t"] = now
            kind = "timeout" if receipt.get("reason") == "capacity-timeout" else "waiting"
            post_comment(pr, render(kind, waited_s=receipt.get("waited_s") or 0, reason=receipt.get("reason")))

    reserve_fn = None
    if args.wait:
        from governance.node_agent import begin_reserve

        run_id = os.environ.get("GITHUB_RUN_ID") or "local"

        def reserve_fn() -> Any:
            return begin_reserve(run_id)

    receipt = wait_for_capacity(on_wait=on_wait, reserve_fn=reserve_fn) if args.wait else admit()
    if args.pr and receipt.get("admitted"):
        from governance.github_agent import post_comment, render

        post_comment(args.pr, render("admitted", waited_s=receipt.get("waited_s") or 0))
    if args.pr and receipt.get("reason") == "capacity-timeout":
        from governance.github_agent import post_comment, render

        post_comment(args.pr, render("timeout", waited_s=receipt.get("waited_s") or 0))
    text = json.dumps(receipt, indent=2)
    print(text)
    if args.receipt:
        from pathlib import Path

        Path(args.receipt).write_text(text + "\n", encoding="utf-8")
    return 0 if receipt.get("admitted") else 2


if __name__ == "__main__":
    raise SystemExit(main())
