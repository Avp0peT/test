"""基于 torch.ao.fx 的静态 INT8 量化实现，使用高效内核运行推理。"""

from __future__ import annotations

import copy
from typing import Iterable

import torch
from torch import nn
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

__all__ = ["load_int8_quantized_model"]


def _calibrate_model(
    prepared_model: nn.Module,
    calibration_batches: Iterable[torch.Tensor],
    max_batches: int,
) -> None:
    """将少量样本通过量化前的模型运行一遍，收集统计量。"""

    prepared_model.eval()
    with torch.no_grad():
        for idx, batch in enumerate(calibration_batches):
            prepared_model(batch)
            if idx + 1 >= max_batches:
                break


def load_int8_quantized_model(
    base_model: nn.Module,
    calibration_loader,
    num_calibration_batches: int = 64,
) -> nn.Module:
    """复制模型并利用 torch.ao.fx 转换为 INT8 静态量化版本。

    该流程依赖 FBGEMM/QNNPACK 内核，只能在 CPU 上运行。
    """

    if not calibration_loader:
        raise ValueError("calibration_loader 不能为空，用于提供量化校准数据。")

    model = copy.deepcopy(base_model).to("cpu")
    model.eval()

    qconfig_mapping = get_default_qconfig_mapping("fbgemm")
    example_batch = next(iter(calibration_loader))
    example_inputs = example_batch["pixel_values"]

    prepared = prepare_fx(model, qconfig_mapping, example_inputs)

    calibration_iter = (
        batch["pixel_values"].to("cpu") for batch in calibration_loader
    )
    _calibrate_model(prepared, calibration_iter, num_calibration_batches)

    quantized_model = convert_fx(prepared)
    quantized_model.eval()
    return quantized_model

