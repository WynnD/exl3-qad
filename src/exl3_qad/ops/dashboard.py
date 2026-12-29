"""Live telemetry payload builder and pusher for EXL3 PTQ/QAD dashboards."""

from __future__ import annotations

import copy
import http.client
import json
import os
import re
import socket
import ssl
import urllib.parse
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")


def validate_slug(slug: str) -> str:
    if not SLUG_RE.match(slug):
        raise ValueError(
            f"invalid dashboard slug {slug!r}; must match {SLUG_RE.pattern}"
        )
    return slug


def load_ingest_token(
    *,
    env_var: str = "QAD_INGEST_TOKEN",
    token_file: Path | None = None,
) -> str:
    """Read bearer token from environment variable or user-specified token file."""
    env_tok = os.environ.get(env_var, "").strip()
    if env_tok:
        return env_tok
    if token_file is not None and token_file.is_file():
        tok = token_file.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise RuntimeError(f"no dashboard ingest token found in ${env_var} or {token_file}")


def _fmt_tok(n: int | float | None) -> str:
    if not n:
        return "0"
    val = float(n)
    if val >= 1e6:
        return f"{val / 1e6:.2f}M"
    if val >= 1e3:
        return f"{val / 1e3:.1f}K"
    return str(int(val))


def apply_pipeline_overlay(
    state: Mapping[str, Any], overlay: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge a dynamic ``pipeline.json`` overlay into a collected dashboard state.

    Supports ``auto_progress`` bindings on stages:
      - ``"training"``: reads ``state["training"]`` step/eval metrics
      - ``"teacher_cache"``: reads ``state["teacher_cache"]`` shard counts
      - ``"ptq"``: reads ``state["ptq"]`` block progress
    """
    out: dict[str, Any] = copy.deepcopy(dict(state))
    for key in (
        "title",
        "subtitle",
        "goal",
        "metrics_cards",
        "summary_bullets",
        "chart_ref_lines",
        "chart_tips",
        "active_stage",
        "status_kind",
    ):
        if key in overlay and overlay[key] is not None:
            out[key] = copy.deepcopy(overlay[key])

    pipe_raw = overlay.get("pipeline")
    if isinstance(pipe_raw, Mapping):
        pipe = copy.deepcopy(dict(pipe_raw))
        stages = pipe.get("stages")
        tr = out.get("training") if isinstance(out.get("training"), Mapping) else {}
        tc = out.get("teacher_cache") if isinstance(out.get("teacher_cache"), Mapping) else {}
        ptq = out.get("ptq") if isinstance(out.get("ptq"), Mapping) else {}

        if isinstance(stages, list) and stages:
            pcts: list[float] = []
            for st in stages:
                if not isinstance(st, dict):
                    continue
                auto = st.get("auto_progress")
                if auto == "training":
                    cur = int(tr.get("cur_step") or 0)
                    tot = int(tr.get("total_steps") or 0)
                    pct = round(min(100.0, (cur / tot) * 100.0), 1) if tot > 0 else 0.0
                    st["pct"] = pct
                    best_a = tr.get("best_assistant_eval")
                    lat_a = tr.get("latest_eval")
                    ev = best_a if isinstance(best_a, Mapping) else (
                        lat_a if isinstance(lat_a, Mapping) else None
                    )
                    kld_val = ev.get("assistant_kld") if ev else None
                    t1_val = ev.get("assistant_top1") if ev else None
                    if st.get("metric") in (None, "", "auto"):
                        if kld_val is not None:
                            st["metric"] = f"step {cur}/{tot} · {float(kld_val):.5f} KLD"
                        else:
                            st["metric"] = f"step {cur}/{tot}"
                    if st.get("detail") in (None, "", "auto"):
                        wave = int(tr.get("wave") or 0)
                        toks = _fmt_tok(tr.get("tokens_seen"))
                        t1_txt = f" · top-1 {float(t1_val) * 100:.2f}%" if t1_val is not None else ""
                        st["detail"] = f"Wave {wave} · {toks} tok{t1_txt}"
                elif auto == "teacher_cache":
                    cur = int(tc.get("shard_cur") or 0)
                    tot = int(tc.get("shard_total") or 0)
                    pct = (
                        round(min(100.0, (cur / tot) * 100.0), 1)
                        if tot > 0
                        else float(st.get("pct") or 0.0)
                    )
                    st["pct"] = pct
                    if st.get("metric") in (None, "", "auto") and tot > 0:
                        st["metric"] = f"{cur}/{tot} · {round(float(tc.get('tok_s') or 0))} tok/s"
                elif auto == "ptq":
                    done = int(ptq.get("blocks_done") or 0)
                    tot = int(ptq.get("blocks_total") or 0)
                    pct = (
                        round(min(100.0, (done / tot) * 100.0), 1)
                        if tot > 0
                        else float(st.get("pct") or 0.0)
                    )
                    st["pct"] = pct
                    if st.get("metric") in (None, "", "auto") and tot > 0:
                        st["metric"] = f"{done}/{tot} blocks"
                pcts.append(float(st.get("pct") or 0.0))

            if pipe.get("overall_pct") in (None, "auto") and pcts:
                pipe["overall_pct"] = round(sum(pcts) / len(pcts), 1)
        out["pipeline"] = pipe
    return out


def build_dashboard_payload(
    *,
    slug: str,
    title: str,
    state: Mapping[str, Any],
    overlay: Mapping[str, Any] | None = None,
    status_kind: str | None = None,
    active_stage: str | None = None,
) -> dict[str, Any]:
    """Build a complete JSON payload ready for dashboard ingestion."""
    validate_slug(slug)
    merged = apply_pipeline_overlay(state, overlay) if overlay else copy.deepcopy(dict(state))
    merged.setdefault("title", title)
    if status_kind is not None:
        merged["status_kind"] = status_kind
    if active_stage is not None:
        merged["active_stage"] = active_stage
    merged["slug"] = slug
    merged["updated_utc"] = datetime.now(timezone.utc).isoformat()
    return merged


def push_dashboard_snapshot(
    *,
    ingest_base_url: str,
    slug: str,
    payload: Mapping[str, Any],
    token: str,
    fallback_ip: str | None = None,
    timeout: float = 10.0,
    method: str = "PUT",
    path_template: str = "/runs/{slug}",
) -> tuple[int, str]:
    """Push a telemetry snapshot over HTTPS with optional TLS-SNI IP fallback."""
    validate_slug(slug)
    parsed = urllib.parse.urlparse(ingest_base_url.rstrip("/"))
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"invalid ingest_base_url: {ingest_base_url!r}")
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = f"{parsed.path.rstrip('/')}{path_template.format(slug=slug)}"
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
        "Host": host,
    }

    connect_host = host
    try:
        socket.getaddrinfo(host, port)
    except OSError:
        if not fallback_ip:
            raise
        connect_host = fallback_ip

    if parsed.scheme == "https":
        ctx = ssl.create_default_context()
        raw_sock = socket.create_connection((connect_host, port), timeout=timeout)
        try:
            tls_sock = ctx.wrap_socket(raw_sock, server_hostname=host)
        except Exception:
            raw_sock.close()
            raise
        conn = http.client.HTTPSConnection(host, port=port, timeout=timeout, context=ctx)
        conn.sock = tls_sock
    else:
        conn = http.client.HTTPConnection(connect_host, port=port, timeout=timeout)

    try:
        conn.request(method.upper(), path, body=body, headers=headers)
        resp = conn.getresponse()
        resp_body = resp.read().decode("utf-8", errors="replace")
        return resp.status, resp_body
    finally:
        conn.close()


__all__ = [
    "SLUG_RE",
    "apply_pipeline_overlay",
    "build_dashboard_payload",
    "load_ingest_token",
    "push_dashboard_snapshot",
    "validate_slug",
]
