"""GPU fence wrapper for llama-swap (backup, SIGHUP fence, VRAM check, auto-restore + warmup)."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..teacher.launcher import check_gpus_vram_free

FENCED_LLAMA_SWAP_CONFIG = "# Temporarily fenced by exl3-qad GPU fence\nmodels: {}\n"


@dataclass
class GPUFenceConfig:
    """Configuration for fencing a local inference proxy (such as llama-swap) during GPU jobs."""

    config_path: Path
    backup_path: Path
    service_pid_cmd: tuple[str, ...] = ("pgrep", "-f", "llama-swap")
    max_used_mib: int = 2048
    gpu_indices: tuple[int, ...] | None = None
    clear_timeout_sec: float = 30.0
    poll_interval_sec: float = 1.0
    warmup_url: str | None = None
    warmup_model: str | None = None
    dry_run: bool = False


@dataclass
class GPUFenceAuditLog:
    """Records exact lifecycle steps executed by ``GPUFence`` (useful for tests & audit)."""

    events: list[str] = field(default_factory=list)


class GPUFence:
    """Context manager that backs up proxy config, fences GPUs via SIGHUP, and guarantees restore.

    Registers ``SIGINT``/``SIGTERM`` handlers while active so interrupted jobs
    always restore the original config and reload the proxy.
    """

    def __init__(self, cfg: GPUFenceConfig) -> None:
        self.cfg = cfg
        self.audit = GPUFenceAuditLog()
        self._active = False
        self._backed_up = False
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None

    def _signal_proxy_sighup(self) -> None:
        if self.cfg.dry_run:
            self.audit.events.append("dry_run:sighup_proxy")
            return
        proc = subprocess.run(
            list(self.cfg.service_pid_cmd),
            check=False,
            capture_output=True,
            text=True,
        )
        pids = [int(tok) for tok in proc.stdout.split() if tok.isdigit()]
        sent = 0
        for pid in pids:
            try:
                os.kill(pid, signal.SIGHUP)
                sent += 1
            except (ProcessLookupError, PermissionError):
                continue
        self.audit.events.append(f"sighup_sent:{sent}")

    def _wait_for_gpus_clear(self) -> None:
        if self.cfg.dry_run:
            self.audit.events.append("dry_run:gpu_clear_check")
            return
        deadline = time.monotonic() + float(self.cfg.clear_timeout_sec)
        last_violations: list[str] = []
        while time.monotonic() <= deadline:
            ok, violations = check_gpus_vram_free(
                max_used_mib=self.cfg.max_used_mib,
                gpu_indices=self.cfg.gpu_indices,
            )
            if ok:
                self.audit.events.append("gpus_clear")
                return
            last_violations = violations
            time.sleep(self.cfg.poll_interval_sec)
        raise RuntimeError(
            "GPUs did not clear below threshold after fencing: "
            + "; ".join(last_violations)
        )

    def _warmup_proxy(self) -> None:
        if not self.cfg.warmup_url or not self.cfg.warmup_model:
            return
        if self.cfg.dry_run:
            self.audit.events.append(f"dry_run:warmup:{self.cfg.warmup_model}")
            return
        payload = json.dumps(
            {
                "model": self.cfg.warmup_model,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.cfg.warmup_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0):
                self.audit.events.append(f"warmup_ok:{self.cfg.warmup_model}")
        except Exception as exc:
            self.audit.events.append(f"warmup_warn:{type(exc).__name__}")

    def acquire(self) -> None:
        """Back up proxy config, write fenced config, send SIGHUP, and verify GPUs are free."""
        if not self.cfg.config_path.is_file():
            raise FileNotFoundError(f"proxy config not found: {self.cfg.config_path}")
        self.cfg.backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.cfg.config_path, self.cfg.backup_path)
        self._backed_up = True
        self.audit.events.append(f"backup:{self.cfg.backup_path.name}")

        if self.cfg.dry_run:
            self.audit.events.append("dry_run:write_fenced_config")
        else:
            tmp = self.cfg.config_path.parent / f".{self.cfg.config_path.name}.fence.tmp"
            tmp.write_text(FENCED_LLAMA_SWAP_CONFIG, encoding="utf-8")
            tmp.replace(self.cfg.config_path)
            self.audit.events.append("write_fenced_config")

        self._signal_proxy_sighup()
        self._wait_for_gpus_clear()
        self._active = True

    def release(self) -> None:
        """Restore proxy config from backup, send SIGHUP, and trigger optional warmup."""
        if not self._backed_up:
            return
        if self.cfg.backup_path.is_file():
            if self.cfg.dry_run:
                self.audit.events.append("dry_run:restore_config")
            else:
                tmp = self.cfg.config_path.parent / f".{self.cfg.config_path.name}.restore.tmp"
                shutil.copy2(self.cfg.backup_path, tmp)
                tmp.replace(self.cfg.config_path)
                self.audit.events.append("restore_config")
            self._signal_proxy_sighup()
            self._warmup_proxy()
        self._active = False
        self._backed_up = False

    def __enter__(self) -> GPUFence:
        def _handler(signum: int, _frame: Any) -> None:
            self.release()
            raise SystemExit(128 + signum)

        self._prev_sigint = signal.getsignal(signal.SIGINT)
        self._prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)
        try:
            self.acquire()
        except Exception:
            self.release()
            signal.signal(signal.SIGINT, self._prev_sigint)
            signal.signal(signal.SIGTERM, self._prev_sigterm)
            raise
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        try:
            self.release()
        finally:
            if self._prev_sigint is not None:
                signal.signal(signal.SIGINT, self._prev_sigint)
            if self._prev_sigterm is not None:
                signal.signal(signal.SIGTERM, self._prev_sigterm)


__all__ = [
    "FENCED_LLAMA_SWAP_CONFIG",
    "GPUFence",
    "GPUFenceAuditLog",
    "GPUFenceConfig",
]
