"""FP32（基线）模型加载实现。"""

from __future__ import annotations

import copy

import torch
from torch import nn

__all__ = ["load_fp32_model"]


def load_fp32_model(base_model: nn.Module, device: torch.device) -> nn.Module:
    """复制并转换模型为 FP32 精度。"""

    # 使用 deepcopy 以免破坏原始模型的权重，为不同量化试验提供统一起点。
    model = copy.deepcopy(base_model)
    model = model.to(device=device, dtype=torch.float32)
    model.eval()
    return model

