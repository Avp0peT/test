"""支持 GPU 的 INT8 权重量化实现（权重缓存方案）。

该实现将模型权重量化到 INT8 并缓存反量化结果，可以在 GPU 上高效运行。
与静态量化不同，该方案不依赖特定的量化后端，可以在任何设备上运行。
"""

from __future__ import annotations

import copy
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["load_int8_weight_only_gpu_model"]


def _compute_channel_scale(weight: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """计算按输出通道划分的缩放系数。"""

    out_channels = weight.shape[0]
    flattened = weight.reshape(out_channels, -1)
    max_val = flattened.abs().amax(dim=1, keepdim=True).clamp_(min=eps)
    return max_val.squeeze(1)


def quantize_weight_int8(
    weight: torch.Tensor, dim: int = 0, eps: float = 1e-8
) -> Tuple[torch.Tensor, torch.Tensor]:
    """将权重量化到 INT8（对称量化）。

    Args:
        weight: 待量化的权重张量
        dim: 按哪个维度计算缩放系数（0 表示按输出通道）
        eps: 防止除零的最小值

    Returns:
        (qweight, scale): 量化后的 INT8 权重和每通道缩放系数
    """
    channel_max = _compute_channel_scale(weight, eps=eps)

    scale = (channel_max / 127.0).clamp_(min=eps)
    scale_view = scale.view(-1, *([1] * (weight.dim() - 1)))

    qweight = (weight / scale_view).round().clamp_(-128, 127).to(torch.int8)

    return qweight, scale


def dequantize_weight_int8(
    qweight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """从 INT8 权重和缩放系数恢复浮点权重。

    Args:
        qweight: 量化后的 INT8 权重
        scale: 每通道缩放系数

    Returns:
        反量化后的浮点权重
    """
    scale = scale.to(qweight.device)
    scale_view = scale.view(-1, *([1] * (qweight.dim() - 1)))

    weight = qweight.float() * scale_view

    return weight


def _quantize_and_cache_linear_int8(
    module: nn.Linear, device: torch.device
) -> nn.Linear:
    """量化 Linear 层权重到 INT8 并缓存反量化结果。"""
    # 直接在目标设备上获取权重
    weight = module.weight.detach().to(device)
    qweight, scale = quantize_weight_int8(weight, dim=0)

    # 反量化并缓存（在同一设备上操作）
    cached_weight = dequantize_weight_int8(qweight, scale)

    # 创建新模块，使用缓存的权重
    new_module = nn.Linear(
        module.in_features, module.out_features, bias=module.bias is not None
    ).to(device)
    new_module.weight.data = cached_weight
    if module.bias is not None:
        new_module.bias.data = module.bias.detach().to(device)
    else:
        new_module.bias = None

    return new_module


def _quantize_and_cache_conv2d_int8(
    module: nn.Conv2d, device: torch.device
) -> nn.Conv2d:
    """量化 Conv2d 层权重到 INT8 并缓存反量化结果。"""
    # 直接在目标设备上获取权重
    weight = module.weight.detach().to(device)
    qweight, scale = quantize_weight_int8(weight, dim=0)

    # 反量化并缓存
    cached_weight = dequantize_weight_int8(qweight, scale)

    # 创建新模块，使用缓存的权重
    new_module = nn.Conv2d(
        module.in_channels,
        module.out_channels,
        module.kernel_size,
        stride=module.stride,
        padding=module.padding,
        dilation=module.dilation,
        groups=module.groups,
        bias=module.bias is not None,
    ).to(device)
    new_module.weight.data = cached_weight
    if module.bias is not None:
        new_module.bias.data = module.bias.detach().to(device)
    else:
        new_module.bias = None

    return new_module


def _replace_modules_with_int8_cached(
    module: nn.Module, device: torch.device
) -> None:
    """递归替换模型中的 Linear 和 Conv2d 为 INT8 量化版本（权重缓存）。"""
    # 收集所有需要量化的层
    linear_layers = []
    conv2d_layers = []

    def collect_layers(m: nn.Module, prefix: str = ""):
        for name, child in m.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                linear_layers.append((full_name, child))
            elif isinstance(child, nn.Conv2d):
                conv2d_layers.append((full_name, child))
            else:
                collect_layers(child, full_name)

    collect_layers(module)

    # 批量替换 Linear 层
    for name, layer in linear_layers:
        parts = name.split(".")
        parent = module
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(
            parent, parts[-1], _quantize_and_cache_linear_int8(layer, device)
        )

    # 批量替换 Conv2d 层
    for name, layer in conv2d_layers:
        parts = name.split(".")
        parent = module
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(
            parent, parts[-1], _quantize_and_cache_conv2d_int8(layer, device)
        )


def load_int8_weight_only_gpu_model(
    base_model: nn.Module, device: torch.device, use_compile: bool = False
) -> nn.Module:
    """将模型转换为 INT8 权重量化版本（支持 GPU，权重缓存方案）。

    该实现通过以下方式提供 GPU 支持：
    1. 使用对称 INT8 量化（-128 到 127）
    2. 缓存反量化后的浮点权重，避免每次前向都重新计算
    3. 支持 torch.compile 图优化（如果可用）

    Args:
        base_model: 基础 FP32 模型
        device: 目标设备（可以是 GPU）
        use_compile: 是否使用 torch.compile 优化（PyTorch 2.0+）

    Returns:
        INT8 量化后的模型（权重已缓存为浮点，但来自 INT8 量化）
    """
    # 深拷贝避免修改原模型
    model = copy.deepcopy(base_model)
    model = model.to(device)
    model.eval()

    # 递归替换所有 Linear 和 Conv2d 层
    _replace_modules_with_int8_cached(model, device)

    # 如果支持且启用，使用 torch.compile 进行图优化
    if use_compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="reduce-overhead")
        except Exception as exc:
            print(f"警告：torch.compile 加速失败（{exc}），已回退未编译版本。")

    return model

