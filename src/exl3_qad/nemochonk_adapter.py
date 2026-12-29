"""NemoChonk EXL3 <-> Hugging Face key/parameter adapter helpers."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from torch import Tensor

from .checkpoint_io import _is_replaceable_exl3_base
from .nemochonk_schema import (
    PRESERVED_MTP_PREFIX,
    PRESERVED_VISION_PREFIXES,
    NemoChonkArchConfig,
    classify_checkpoint_key,
)

_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.ffn\.experts)\.(?P<expert>\d+)\."
    r"(?P<projection>w[12])\.(?P<suffix>[^.]+)$"
)
_STACKED_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.ffn\.experts)\.(?P<projection>w[12])\.(?P<suffix>[^.]+)$"
)
_FUSED_CONV1D_RE = re.compile(r"^(?P<prefix>.*)\.mixer\.conv1d\.(?P<suffix>weight|bias)$")
_SPLIT_CONV1D_RE = re.compile(
    r"^(?P<prefix>.*)\.mixer\.(?P<part>[qkv])_conv1d(?:\.(?P<suffix>weight|bias))?$"
)


def _is_protected_key(key: str) -> bool:
    if key.startswith(PRESERVED_VISION_PREFIXES + (PRESERVED_MTP_PREFIX,)):
        return True
    if key.endswith((".trellis", ".mul1", ".mcg")):
        return True
    return bool(
        (".embed_tokens." in key or key.startswith("embed_tokens."))
        and key.endswith(".signs")
    )


class KeyMapper:
    """Map between turboderp EXL3 and mrfakename NemoChonk HF key layouts."""

    def __init__(self, arch_config: NemoChonkArchConfig | None = None) -> None:
        self.arch_config = arch_config or NemoChonkArchConfig()

    @staticmethod
    def exl3_to_hf(key: str) -> str | list[str]:
        """Convert a turboderp EXL3 key into its HF module key(s).

        Fused ``mixer.conv1d.weight`` expands to the three split convolution
        keys.  Per-expert keys map to stacked expert tensors (without the
        ``.experts.E.`` index); ``mixer.o_norm.weight`` maps to the HF bare
        ``o_norm`` parameter.
        """

        match = _EXPERT_KEY_RE.match(key)
        if match:
            return (
                f"{match.group('prefix')}."
                f"{match.group('projection')}.{match.group('suffix')}"
            )

        match = _FUSED_CONV1D_RE.match(key)
        if match:
            prefix = match.group("prefix")
            suffix = match.group("suffix")
            return [
                f"{prefix}.mixer.{part}_conv1d.{suffix}"
                for part in ("q", "k", "v")
            ]

        if key.endswith(".mixer.o_norm.weight"):
            return key[: -len(".weight")]

        return key

    @staticmethod
    def hf_to_exl3(key: str, expert_index: int | None = None) -> str:
        """Convert an HF module key into its turboderp EXL3 key.

        Stacked expert keys require ``expert_index`` because the HF tensor
        stores all experts as one tensor.  Split ``q/k/v_conv1d`` keys all map
        to the fused ``mixer.conv1d`` key.
        """

        match = _STACKED_EXPERT_KEY_RE.match(key)
        if match and not _EXPERT_KEY_RE.match(key):
            if expert_index is None:
                raise ValueError(
                    f"expert_index is required to map stacked expert key {key!r}"
                )
            return (
                f"{match.group('prefix')}.{int(expert_index)}."
                f"{match.group('projection')}.{match.group('suffix')}"
            )

        match = _SPLIT_CONV1D_RE.match(key)
        if match:
            suffix = match.group("suffix") or "weight"
            return (
                f"{match.group('prefix')}.mixer.conv1d.{suffix}"
            )

        if key.endswith(".mixer.o_norm"):
            return f"{key}.weight"

        return key

    @staticmethod
    def turboderp_to_hf(key: str) -> str | list[str]:
        return KeyMapper.exl3_to_hf(key)

    @staticmethod
    def hf_to_turboderp(key: str, expert_index: int | None = None) -> str:
        return KeyMapper.hf_to_exl3(key, expert_index=expert_index)

    @staticmethod
    def to_hf(key: str) -> str | list[str]:
        return KeyMapper.exl3_to_hf(key)

    @staticmethod
    def to_exl3(key: str, expert_index: int | None = None) -> str:
        return KeyMapper.hf_to_exl3(key, expert_index=expert_index)

    @staticmethod
    def map_exl3_to_hf(key: str) -> str | list[str]:
        return KeyMapper.exl3_to_hf(key)

    @staticmethod
    def map_hf_to_exl3(key: str, expert_index: int | None = None) -> str:
        return KeyMapper.hf_to_exl3(key, expert_index=expert_index)

    @staticmethod
    def map_key(
        key: str,
        direction: str = "exl3_to_hf",
        expert_index: int | None = None,
    ) -> str | list[str]:
        normalized = direction.lower().replace("-", "_")
        if normalized in ("exl3_to_hf", "turboderp_to_hf", "to_hf"):
            return KeyMapper.exl3_to_hf(key)
        if normalized in ("hf_to_exl3", "hf_to_turboderp", "to_exl3"):
            return KeyMapper.hf_to_exl3(key, expert_index=expert_index)
        raise ValueError(f"unknown mapping direction {direction!r}")

    @staticmethod
    def expert_index(key: str) -> int | None:
        match = _EXPERT_KEY_RE.match(key)
        return int(match.group("expert")) if match else None

    @staticmethod
    def stacked_expert_key(key: str) -> str:
        match = _EXPERT_KEY_RE.match(key)
        if not match:
            raise ValueError(f"not a per-expert EXL3 key: {key!r}")
        return (
            f"{match.group('prefix')}."
            f"{match.group('projection')}.{match.group('suffix')}"
        )

    @staticmethod
    def destack_expert_key(key: str, expert_index: int) -> str:
        return KeyMapper.hf_to_exl3(key, expert_index=expert_index)


def build_parameter_role_map(
    named_params: Iterable[tuple[str, Tensor]],
) -> dict[str, list[str]]:
    """Group parameter names into trainable and frozen QAD roles."""

    role_map: dict[str, list[str]] = {
        "suh_svh": [],
        "carriers": [],
        "routers_indexers": [],
        "frozen": [],
    }

    for item in named_params:
        if isinstance(item, str):
            name = item
        else:
            name = item[0]
        role = classify_checkpoint_key(name)
        if role == "wave1_exl3_scale":
            role_map["suh_svh"].append(name)
        elif role == "wave1_carrier":
            role_map["carriers"].append(name)
        elif role == "wave2_router_indexer":
            role_map["routers_indexers"].append(name)
        else:
            role_map["frozen"].append(name)

    # Belt-and-suspenders invariant: no preserved/frozen parameter may leak
    # into any trainable group, even if classification evolves.
    for group_name in ("suh_svh", "carriers", "routers_indexers"):
        leaked = [name for name in role_map[group_name] if _is_protected_key(name)]
        if leaked:
            raise ValueError(
                f"protected parameters leaked into trainable group {group_name}: {leaked}"
            )

    return role_map


def validate_vision_and_mtp_invariants(
    src_keys: set[str],
    dst_keys: set[str],
    updated_keys: set[str],
    *,
    replaced_exl3_bases: set[str] | None = None,
) -> None:
    """Ensure vision, multimodal, MTP, and discrete-code tensors are untouched.

    Non-protected dense/attention/shared/latent/``lm_head`` bases listed in
    ``replaced_exl3_bases`` may drop their ``.trellis/.mul1/.mcg/.signs`` keys
    only when the replacement ``<base>.weight`` exists in ``dst_keys``.
    """

    src_set = set(src_keys)
    dst_set = set(dst_keys)
    updated_set = set(updated_keys)
    replaced_set = set(replaced_exl3_bases or ())

    for base in sorted(replaced_set):
        if not _is_replaceable_exl3_base(base):
            raise ValueError(f"protected EXL3 base cannot be replaced: {base}")

    for key in src_set:
        if _is_protected_key(key) and key not in dst_set:
            allowed_drop = False
            for suffix in (".trellis", ".mul1", ".mcg", ".signs"):
                if key.endswith(suffix):
                    base = key[: -len(suffix)]
                    if (
                        base in replaced_set
                        and _is_replaceable_exl3_base(base)
                        and f"{base}.weight" in dst_set
                    ):
                        allowed_drop = True
                    break
            if not allowed_drop:
                raise ValueError(f"protected key dropped from destination: {key}")

    for key in updated_set:
        if _is_protected_key(key):
            raise ValueError(f"protected key cannot be updated: {key}")


def make_key_mapper(config: NemoChonkArchConfig | None = None) -> KeyMapper:
    """Convenience factory used by callers that do not need class import."""

    return KeyMapper(config)


def summarize_key_mapping(key: str) -> dict[str, Any]:
    """Small diagnostic helper for key-shape inspection."""

    mapper = KeyMapper()
    return {
        "key": key,
        "role": classify_checkpoint_key(key),
        "hf": mapper.exl3_to_hf(key),
        "expert_index": mapper.expert_index(key),
    }
