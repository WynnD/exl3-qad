"""Multi-GPU independent-OS-process teacher cache launcher and VRAM free guard."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GPUVramStatus:
    index: int
    used_mib: int


def parse_nvidia_smi_vram(csv_output: str) -> list[GPUVramStatus]:
    """Parse ``nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits``."""
    out: list[GPUVramStatus] = []
    for raw in csv_output.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        out.append(GPUVramStatus(index=int(parts[0]), used_mib=int(parts[1])))
    return out


def check_gpus_vram_free(
    *,
    max_used_mib: int = 2048,
    gpu_indices: Sequence[int] | None = None,
    smi_output: str | None = None,
) -> tuple[bool, list[str]]:
    """Fail-closed GPU VRAM check before launching teacher cache / PTQ / QAD stages."""
    if smi_output is None:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                return False, [f"nvidia-smi exited with code {proc.returncode}"]
            smi_output = proc.stdout
        except FileNotFoundError:
            return False, ["nvidia-smi not found on PATH"]

    statuses = parse_nvidia_smi_vram(smi_output)
    if not statuses:
        return False, ["nvidia-smi returned no GPU status rows"]
    by_idx = {st.index: st for st in statuses}
    wanted = sorted(set(gpu_indices)) if gpu_indices is not None else sorted(by_idx)
    violations: list[str] = []
    for idx in wanted:
        st = by_idx.get(idx)
        if st is None:
            violations.append(f"requested GPU {idx} not reported by nvidia-smi")
            continue
        if st.used_mib >= max_used_mib:
            violations.append(
                f"GPU {st.index} has {st.used_mib} MiB VRAM in use (>= {max_used_mib} MiB)"
            )
    return len(violations) == 0, violations


def build_independent_worker_commands(
    *,
    python_exe: str | Path,
    entrypoint_module: str,
    devices: Sequence[str],
    common_args: Sequence[str],
) -> list[list[str]]:
    """Build one independent OS process command per GPU to avoid Python GIL contention."""
    world = len(devices)
    if world <= 0:
        raise ValueError("devices must be non-empty")
    cmds: list[list[str]] = []
    for rank, dev in enumerate(devices):
        cmd = [
            str(python_exe),
            "-m",
            entrypoint_module,
            *common_args,
            "--devices",
            str(dev),
            "--worker-rank",
            str(rank),
            "--worker-world",
            str(world),
        ]
        cmds.append(cmd)
    return cmds


def launch_multi_gpu_workers(
    commands: Sequence[Sequence[str]],
    *,
    log_dir: Path,
    dry_run: bool = False,
) -> list[int]:
    """Launch independent worker OS processes and wait for all to exit cleanly."""
    if dry_run:
        return [0 for _ in commands]
    log_dir.mkdir(parents=True, exist_ok=True)
    procs: list[tuple[subprocess.Popen[bytes], Any]] = []
    try:
        for rank, cmd in enumerate(commands):
            fh = (log_dir / f"worker{rank}.log").open("wb")
            try:
                proc = subprocess.Popen(list(cmd), stdout=fh, stderr=subprocess.STDOUT)
            except Exception:
                fh.close()
                raise
            procs.append((proc, fh))
        return [proc.wait() for proc, _ in procs]
    except Exception:
        for proc, _fh in procs:
            if proc.poll() is None:
                proc.terminate()
        raise
    finally:
        for _proc, fh in procs:
            fh.close()
