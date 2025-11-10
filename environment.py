from __future__ import annotations

import os
import random
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional

import numpy as np
import torch


__all__ = [
    "EnvironmentConfig",
    "create_data_loader_generator",
    "make_worker_init_fn",
    "reseed_everything",
    "reset_device_state",
    "synchronize_device",
]


def _set_python_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def _set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def reseed_everything(seed: int) -> None:
    """重置 Python、NumPy 与 PyTorch 的随机种子，确保结果可复现。"""

    _set_python_seed(seed)
    _set_torch_seed(seed)


def _configure_torch_backends(
    cudnn_benchmark: bool,
    cudnn_deterministic: bool,
    allow_tf32: bool,
) -> None:
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = cudnn_benchmark
        torch.backends.cudnn.deterministic = cudnn_deterministic
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = allow_tf32

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high" if allow_tf32 else "medium")

    try:
        torch.use_deterministic_algorithms(cudnn_deterministic)
    except Exception:
        # 某些旧版本 PyTorch 不支持该接口，或部分算子无法保证确定性。
        pass


@dataclass
class EnvironmentConfig:
    """统一测试环境的配置项。"""

    seed: int = 2024
    torch_threads: Optional[int] = None
    cudnn_benchmark: bool = False
    cudnn_deterministic: bool = True
    allow_tf32: bool = False

    def apply(self) -> None:
        """根据配置统一测试环境，确保所有量化方法处于相同设置。"""

        if self.seed is not None:
            reseed_everything(self.seed)

        if self.torch_threads is not None and self.torch_threads > 0:
            torch.set_num_threads(self.torch_threads)

        _configure_torch_backends(
            cudnn_benchmark=self.cudnn_benchmark,
            cudnn_deterministic=self.cudnn_deterministic,
            allow_tf32=self.allow_tf32,
        )


def _worker_init_impl(worker_id: int, base_seed: int) -> None:
    worker_seed = base_seed + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(worker_seed)


def make_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """创建 DataLoader 的 worker_init_fn，保证多进程加载的一致性。"""

    return partial(_worker_init_impl, base_seed=base_seed)


def create_data_loader_generator(seed: int) -> torch.Generator:
    """创建带固定种子的 DataLoader 随机数生成器。"""

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def synchronize_device(device: torch.device) -> None:
    """在计时前后同步设备，避免异步执行影响测量结果。"""

    if device.type == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.synchronize(device)
        except Exception:
            torch.cuda.synchronize()


def reset_device_state(device: torch.device) -> None:
    """清理设备状态，确保不同方法在相同前提下开始测试。"""

    if device.type == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.synchronize(device)
        except Exception:
            torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "reset_peak_memory_stats"):
            try:
                torch.cuda.reset_peak_memory_stats(device)
            except Exception:
                torch.cuda.reset_peak_memory_stats()

