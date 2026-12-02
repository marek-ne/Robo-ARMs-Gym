"""Public names for receipts and GitHub comments. Lab host names stay off GitHub."""

from __future__ import annotations

import re
from typing import Any

from governance.redact import public_mapping

WORKER = "gym-runner"
PROBE_PUBLIC = "gym-probe"

_LAB = re.compile(
    r"(node[\s_-]*d|captiva(?:-pc)?|vllm|nvidia-smi|\bnvidia\b|\b\d{1,3}(?:\.\d{1,3}){3}\b)",
    re.IGNORECASE,
)

_REASON = {
    "ok": "ok",
    "busy": "busy",
    "queued": "busy",
    "vllm-holding-gpu": "busy",
    "gpu-memory": "busy",
    "gpu-query-failed": "busy",
    "nvidia-smi-missing": "runner-unready",
    "capacity-timeout": "capacity-timeout",
    "probe-failed": "probe-failed",
    "cloud-fallback": "cloud-fallback",
    "unexpected-model": "unexpected-model",
    "gateway-key-missing": "gateway-key-missing",
    "unconfigured": "unconfigured",
    "runner-unready": "runner-unready",
}

PERMANENT_REASONS = frozenset(
    {"cloud-fallback", "unexpected-model", "gateway-key-missing", "unconfigured"}
)


def scrub(text: str) -> str:
    """Replace lab host and device strings so comments stay portable."""
    return _LAB.sub("runner", text)


def public_reason(reason: str | None) -> str:
    raw = str(reason or "unconfigured")
    return _REASON.get(raw, _REASON.get(raw.lower(), "busy" if raw else "unconfigured"))


def publicize_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    """Drop secrets, device stats, and lab names from a gateway receipt."""
    out = public_mapping(receipt)
    out["worker"] = WORKER
    out["reason"] = public_reason(out.get("reason"))
    model = str(out.get("model") or "")
    if not model or "probe" in model.lower() or "node" in model.lower():
        out["model"] = PROBE_PUBLIC if (out.get("admitted") or model) else ""
        if out.get("admitted"):
            out["model"] = PROBE_PUBLIC
    out.pop("gpu_free_mib", None)
    out.pop("requested_model", None)
    route = out.get("route")
    if route in {"node-d", "other", ""} or (isinstance(route, str) and "node" in route):
        out["route"] = "ai-gateway" if out.get("admitted") or out["reason"] not in {
            "unconfigured",
            "gateway-key-missing",
        } else "unconfigured"
    elif out.get("admitted"):
        out["route"] = "ai-gateway"
    for key, value in list(out.items()):
        if isinstance(value, str):
            out[key] = scrub(value)
    return out
