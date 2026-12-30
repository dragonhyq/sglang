"""Batch-invariant operations for MLU."""

from __future__ import annotations

import os
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from torch.mlu import (
        disable_batch_invariant_mode as _torch_mlu_disable_bi,
        enable_batch_invariant_mode as _torch_mlu_enable_bi,
        is_batch_invariant_mode_enabled as _torch_mlu_is_bi_enabled,
        set_batch_invariant_mode,
    )
except ImportError:
    from torch_mlu.utils.batch_invariant import (
        disable_batch_invariant_mode as _torch_mlu_disable_bi,
        enable_batch_invariant_mode as _torch_mlu_enable_bi,
        is_batch_invariant_mode_enabled as _torch_mlu_is_bi_enabled,
        set_batch_invariant_mode,
    )

_PREV_MLU_BI_MODE: Optional[bool] = None
_PREV_MLU_ALLOW_TF32: Optional[bool] = None


def enable_mlu_batch_invariant_mode() -> None:
    """Enable native CNNL/BANG batch-invariant mode in torch_mlu (2.14.1+).

    Uses native CNNL/torch batch-invariant ops (mm, matmul, addmm, linear,
    softmax, log_softmax, F.rms_norm, F.layer_norm) without ATen Triton swaps.
    bmm is not overridden yet.
    """
    global _PREV_MLU_BI_MODE, _PREV_MLU_ALLOW_TF32
    _PREV_MLU_BI_MODE = _torch_mlu_is_bi_enabled()
    _torch_mlu_enable_bi()

    # Disable TF32 matmul override to avoid non-deterministic FP32 rounding.
    os.environ["TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE"] = "0"
    if hasattr(torch.backends, "mlu") and hasattr(torch.backends.mlu, "matmul"):
        _PREV_MLU_ALLOW_TF32 = torch.backends.mlu.matmul.allow_tf32
        torch.backends.mlu.matmul.allow_tf32 = False


def disable_mlu_batch_invariant_mode() -> None:
    """Restore native torch_mlu batch-invariant mode and TF32 setting."""
    global _PREV_MLU_BI_MODE, _PREV_MLU_ALLOW_TF32
    if _PREV_MLU_BI_MODE:
        _torch_mlu_enable_bi()
    else:
        _torch_mlu_disable_bi()
    _PREV_MLU_BI_MODE = None

    if (
        _PREV_MLU_ALLOW_TF32 is not None
        and hasattr(torch.backends, "mlu")
        and hasattr(torch.backends.mlu, "matmul")
    ):
        torch.backends.mlu.matmul.allow_tf32 = _PREV_MLU_ALLOW_TF32
    _PREV_MLU_ALLOW_TF32 = None


def rms_norm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    *,
    residual: Optional[torch.Tensor] = None,
    post_residual_addition: Optional[torch.Tensor] = None,
    orig_dtype: Optional[torch.dtype] = None,
    fp32_residual: bool = False,
    cast_x_before_out_mul: bool = False,
    variance_size_override: Optional[int] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Compute batch-invariant RMSNorm using native torch_mlu F.rms_norm.

    NOTE: Must call ``F.rms_norm`` (patched by torch_mlu to
    ``torch_mlu::rms_norm_mlu``), NOT ``torch.rms_norm`` which bypasses the
    MLU BANG batch-invariant kernel for FP32 inputs.
    """
    out_dtype = orig_dtype or x.dtype
    if x.numel() == 0:
        if residual is not None:
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            return x, residual
        return x

    hidden_size = x.shape[-1]
    if residual is not None:
        x_f32 = x.to(torch.float32) + residual.to(torch.float32)
        if post_residual_addition is not None:
            x_f32 = x_f32 + post_residual_addition.to(torch.float32)
        residual_out = x_f32.clone() if fp32_residual else x_f32.to(out_dtype)
        x_in = x_f32
    else:
        x_in = x

    if variance_size_override is not None:
        raise NotImplementedError(
            "Batch-invariant RMSNorm with variance_size_override is not supported on MLU yet."
        )

    if cast_x_before_out_mul:
        normed = F.rms_norm(x_in, (hidden_size,), None, eps).to(out_dtype)
        out = weight * normed if weight is not None else normed
    else:
        out = F.rms_norm(x_in, (hidden_size,), weight, eps).to(out_dtype)

    if residual is None:
        return out
    return out, residual_out


def softmax(
    input: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute batch-invariant softmax along the last dimension.

    Accepts a floating-point tensor and returns probabilities with the same
    shape, dtype and device. If provided, out must match these properties;
    the result is written to and returned from that buffer. Passing input
    itself as out computes the result in place.
    """
    with set_batch_invariant_mode():
        return torch.softmax(input, dim=-1, out=out)


def log_softmax(input: torch.Tensor) -> torch.Tensor:
    """Compute batch-invariant log-softmax along the last dimension."""
    with set_batch_invariant_mode():
        return torch.nn.functional.log_softmax(input, dim=-1)


@triton.jit
def _row_sums_kernel(
    input_ptr,
    output_ptr,
    input_row_stride,
    input_col_stride,
    num_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    acc = 0.0
    for col_offset in range(0, num_cols, BLOCK_SIZE):
        col_offsets = col_offset + tl.arange(0, BLOCK_SIZE)
        values = tl.load(
            input_ptr + row_idx * input_row_stride + col_offsets * input_col_stride,
            mask=col_offsets < num_cols,
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(values, axis=0)
    tl.store(output_ptr + row_idx, acc)


def row_sums(input: torch.Tensor) -> torch.Tensor:
    """Compute batch-invariant row sums along dim=1.

    Accepts a 2D floating-point tensor [batch_size, num_cols] and returns an FP32
    tensor [batch_size, 1] on the same device. Each row is reduced in fixed-size
    chunks to keep the reduction order independent of the batch size.
    """
    num_rows, num_cols = input.shape
    sums = torch.empty((num_rows, 1), dtype=torch.float32, device=input.device)
    _row_sums_kernel[(num_rows,)](
        input,
        sums,
        input.stride(0),
        input.stride(1),
        num_cols,
        BLOCK_SIZE=8192,
        num_warps=1,
        num_stages=2,
    )
    return sums


def cumsum(input: torch.Tensor) -> torch.Tensor:
    """Compute batch-invariant cumulative sums along dim=1.

    Accepts a 2D floating-point tensor [batch_size, num_cols] and returns an FP32
    tensor of the same shape. Each row is scanned separately to keep the scan
    shape fixed, avoiding MLU's rounding differences when the batch size changes.
    """
    if input.shape[0] > 1:
        return torch.cat(
            [row.cumsum(dim=1, dtype=torch.float32) for row in input.split(1)]
        )
    return input.cumsum(dim=1, dtype=torch.float32)
