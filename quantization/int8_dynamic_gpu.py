"""支持 GPU 的 INT8 动态量化实现。

与静态量化不同，动态量化不需要校准数据，且可以在 GPU 上运行。
虽然精度可能略低于静态量化，但提供了 GPU 加速能力。
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.ao.quantization import convert_dynamic, quantize_dynamic

__all__ = ["load_int8_dynamic_gpu_model"]


def load_int8_dynamic_gpu_model(
    base_model: nn.Module, device: torch.device
) -> nn.Module:
    """将模型转换为 INT8 动态量化版本（支持 GPU）。

    动态量化特点：
    - 仅量化权重（Linear 和 LSTM/GRU），激活值保持浮点
    - 不需要校准数据，量化过程更快
    - 支持 GPU 运行
    - 精度可能略低于静态量化，但推理速度更快

    Args:
        base_model: 基础 FP32 模型
        device: 目标设备（可以是 GPU）

    Returns:
        INT8 动态量化后的模型
    """
    # 深拷贝避免修改原模型
    model = copy.deepcopy(base_model)
    model = model.to(device)
    model.eval()

    # 动态量化：仅量化 Linear 层（Conv2d 在动态量化中通常不量化）
    # 如果需要量化 Conv2d，需要使用静态量化（但静态量化不支持 GPU）
    quantized_model = quantize_dynamic(
        model, qconfig_spec={nn.Linear}, dtype=torch.qint8
    )

    return quantized_model

