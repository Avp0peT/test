"""bf16 精度模型加载实现。"""

from __future__ import annotations

import copy

import torch
from torch import nn

__all__ = ["load_bf16_model"]


def load_bf16_model(base_model: nn.Module, device: torch.device) -> nn.Module:
    """以 bf16 精度复制模型；若硬件不支持则回退 FP32。"""

    model = copy.deepcopy(base_model)
    if device.type == "cpu":
        print("警告：CPU 平台不完全支持 bf16，自动回退为 FP32。")
        dtype = torch.float32
    else:
        dtype = torch.bfloat16

    # 通过拷贝后的模型切换 dtype，确保与 FP32 版本互不干扰。
    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model

