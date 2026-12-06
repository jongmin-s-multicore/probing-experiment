"""Planning precision switch (notes/specs/planning_precision_tf32.md).

Top-level config key ``planning_precision: tf32 | fp32``; a missing key means ``fp32``. ``apply`` is called at the start of
a planning-type unit process, before any model is built or loaded, and sets
``torch.backends.cuda.matmul.allow_tf32`` and ``torch.backends.cudnn.allow_tf32`` to ``precision == "tf32"``. Train,
evaluate and rollout_long units never call it (torch defaults stay).
"""
from typing import Any, Dict, Optional

VALUES = ("tf32", "fp32")


def precision_of(cfg: Dict[str, Any]) -> str:
    value = cfg.get("planning_precision", "fp32")
    if value not in VALUES:
        raise ValueError(f"planning_precision must be one of {VALUES}, got {value!r}")
    return value


def apply(cfg: Dict[str, Any], planning: bool = True) -> Optional[Dict[str, Any]]:
    """Sets the TF32 flags in this process and returns the record for the unit json; None (nothing touched) if not ``planning``."""
    if not planning:
        return None
    import torch

    value = precision_of(cfg)
    torch.backends.cuda.matmul.allow_tf32 = value == "tf32"
    torch.backends.cudnn.allow_tf32 = value == "tf32"
    return {"planning_precision": value,
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32)}
