"""Unified layer-streaming BF16 teacher cache engine."""

from .launcher import (
    GPUVramStatus,
    build_independent_worker_commands,
    check_gpus_vram_free,
    launch_multi_gpu_workers,
    parse_nvidia_smi_vram,
)
from .slab import DEFAULT_ALIGNMENT_BYTES, DEFAULT_SLAB_BYTES, PinnedSlabAllocator, SlabAllocationStats
from .stats import (
    PassSpec,
    build_pass_specs,
    build_seq_group_ids,
    group_pending_passes,
    merge_pass_stats,
    pending_passes_for_worker,
    save_safetensors_atomic,
    write_pass_stats_atomic,
)
from .streaming import (
    BF16ShardReader,
    TeacherCacheConfig,
    commit_pass_group_outputs,
    compute_sorted_orig_order,
    plan_teacher_cache_run,
    precompute_trimmed_ple_batched,
    record_layer_tensors_on_stream,
)

__all__ = [
    "BF16ShardReader",
    "DEFAULT_ALIGNMENT_BYTES",
    "DEFAULT_SLAB_BYTES",
    "GPUVramStatus",
    "PassSpec",
    "PinnedSlabAllocator",
    "SlabAllocationStats",
    "TeacherCacheConfig",
    "build_independent_worker_commands",
    "build_pass_specs",
    "build_seq_group_ids",
    "check_gpus_vram_free",
    "commit_pass_group_outputs",
    "compute_sorted_orig_order",
    "group_pending_passes",
    "launch_multi_gpu_workers",
    "merge_pass_stats",
    "parse_nvidia_smi_vram",
    "pending_passes_for_worker",
    "plan_teacher_cache_run",
    "precompute_trimmed_ple_batched",
    "record_layer_tensors_on_stream",
    "save_safetensors_atomic",
    "write_pass_stats_atomic",
]
