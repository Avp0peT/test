"""
量化演示脚本（Human Parsing 数据集）
===================================

该脚本基于位于 ``D:\\test_gpu\\humanparsing`` 的数据集，
演示如何：
1. 构建用于语义分割的 PyTorch 数据加载器；
2. 使用本地实现的 SimpleUNet 模型进行基线（FP32）推理；
3. 构建两种量化基线：INT4 权重缓存方案与基于 torch.ao.fx 的 INT8 静态量化；
4. 加载 bf16 精度模型并比较精度；
5. 输出像素精度与速度统计，并生成“不同方式随时间变化”对比图。

运行方式（Windows PowerShell）::

    D:\\torch\\Scripts\\python .\\quantize_humanparsing_demo.py --root D:\\test_gpu\\humanparsing

INT8 量化仅在 CPU 上运行，其余精度会根据实际硬件自动选择设备；INT4 权重量化为缓存方案，可在任意设备上对比精度表现。
"""

from __future__ import annotations

import argparse
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from environment import (
    EnvironmentConfig,
    create_data_loader_generator,
    make_worker_init_fn,
    reset_device_state,
    synchronize_device,
)
from models import create_model
from quantization import (
    load_bf16_model,
    load_fp32_model,
    load_int4_weight_only_model,
    load_int8_quantized_model,
    load_int8_weight_only_gpu_model,
)

try:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
except (ImportError, ModuleNotFoundError):  # pragma: no cover - 可选依赖
    plt = None
    font_manager = None

try:
    from tqdm.auto import tqdm
except (ImportError, ModuleNotFoundError):  # pragma: no cover - 可选依赖
    tqdm = None


# ---------------------------------------------------------------------------
# 数据集定义
# ---------------------------------------------------------------------------


class HumanParsingDataset(Dataset):
    """Human Parsing 数据集封装。

    目录结构::

        root/
          JPEGImages/
            *.jpg              # 原始 RGB 图片
          SegmentationClassAug/
            *.png              # 语义分割 mask（与图片同名）

    每次迭代输出标准化后的 `pixel_values` 与 `labels`。
    """

    def __init__(
        self,
        root: Path,
        image_size: int = 512,
        max_samples: Optional[int] = 64,
        seed: int = 2024,
        mean: Optional[List[float]] = None,
        std: Optional[List[float]] = None,
    ) -> None:
        self.root = Path(root)
        self.image_dir = self.root / "JPEGImages"
        self.mask_dir = self.root / "SegmentationClassAug"
        self.image_size = image_size
        self.mean = mean or [0.485, 0.456, 0.406]
        self.std = std or [0.229, 0.224, 0.225]

        if not self.image_dir.is_dir() or not self.mask_dir.is_dir():
            raise FileNotFoundError(
                f"数据目录不完整，请确认包含 JPEGImages 和 SegmentationClassAug：{self.root}"
            )

        image_names = {p.stem for p in self.image_dir.glob("*.jpg")}
        mask_names = {p.stem for p in self.mask_dir.glob("*.png")}
        common = sorted(image_names & mask_names)
        if not common:
            raise RuntimeError("未找到匹配的图片与 mask，请检查文件命名是否一致。")

        if max_samples and max_samples < len(common):
            random.seed(seed)
            random.shuffle(common)
            self.samples = common[:max_samples]
        else:
            self.samples = common

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        stem = self.samples[index]
        image_path = self.image_dir / f"{stem}.jpg"
        mask_path = self.mask_dir / f"{stem}.png"

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)

        # 将图像缩放到统一尺寸，保证模型与量化方法使用同一输入。
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)

        # 转换为张量并根据 ImageNet 统计量做标准化，方便复现。
        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, mean=self.mean, std=self.std)

        # mask 直接转换为整型张量，保持类别编号不变。
        mask_np = np.array(mask, dtype=np.int64)
        labels = torch.from_numpy(mask_np).long()

        return {"pixel_values": image_tensor, "labels": labels}


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """简单批处理函数，将列表打包成 batch。"""

    pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0)
    labels = torch.stack([item["labels"] for item in batch], dim=0)
    return {"pixel_values": pixel_values, "labels": labels}


# ---------------------------------------------------------------------------
# 模型构建
# ---------------------------------------------------------------------------


def build_base_model(
    in_channels: int,
    num_classes: int,
    base_channels: int,
    checkpoint: Optional[Path],
) -> nn.Module:
    """创建基础模型并加载本地权重。"""

    model = create_model(
        in_channels=in_channels, num_classes=num_classes, base_channels=base_channels
    )

    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        if checkpoint.is_file():
            state = torch.load(checkpoint, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            missing = model.load_state_dict(state, strict=False)
            if missing.missing_keys:
                print(f"提示：权重文件缺少以下参数：{missing.missing_keys}")
            if missing.unexpected_keys:
                print(f"提示：权重文件含有未使用参数：{missing.unexpected_keys}")
            print(f"已加载本地权重：{checkpoint}")
        else:
            print(f"警告：未找到 checkpoint {checkpoint}，将使用随机初始化权重。")
    else:
        print("提示：未提供 checkpoint，将使用随机初始化权重。")

    model.eval()
    return model


# ---------------------------------------------------------------------------
# 评估逻辑
# ---------------------------------------------------------------------------


@dataclass
class EvalResult:
    pixel_accuracy: float
    avg_latency: float
    fps: float
    batch_accuracies: List[float]
    cumulative_accuracies: List[float]
    cumulative_times: List[float]
    batch_sizes: List[int]


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    progress_label: str,
) -> EvalResult:
    """执行前向推理，统计像素精度、平均延迟与 Frame Per Second。"""

    model.eval()
    total_correct = 0.0
    total_pixels = 0.0
    latencies: List[float] = []
    batch_accuracies: List[float] = []
    cumulative_accuracies: List[float] = []
    cumulative_times: List[float] = []
    batch_sizes: List[int] = []

    running_time = 0.0

    target_dtype: Optional[torch.dtype] = None

    iterator = dataloader
    if tqdm is not None:
        iterator = tqdm(dataloader, desc=f"{progress_label} 推理进度", leave=False)

    with torch.no_grad():
        for batch in iterator:
            if target_dtype is None:
                target_dtype = infer_input_dtype(
                    model, default=batch["pixel_values"].dtype
                )
            pixel_values = batch["pixel_values"].to(device=device, dtype=target_dtype)
            labels = batch["labels"].to(device)

            # 记录每个 batch 的推理耗时，用于绘制“精度-时间”曲线。
            synchronize_device(device)
            start = time.perf_counter()
            logits = model(pixel_values)
            synchronize_device(device)
            duration = time.perf_counter() - start
            latencies.append(duration)

            if logits.shape[-2:] != labels.shape[-2:]:
                logits = F.interpolate(
                    logits,
                    size=labels.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            preds = logits.argmax(dim=1)

            valid_mask = labels != 255  # 忽略标注中 255 的无效像素
            batch_correct = (preds[valid_mask] == labels[valid_mask]).sum().item()
            batch_total = valid_mask.sum().item()

            total_correct += batch_correct
            total_pixels += batch_total

            batch_acc = batch_correct / max(batch_total, 1)
            batch_accuracies.append(batch_acc)

            cumulative_acc = total_correct / max(total_pixels, 1)
            cumulative_accuracies.append(cumulative_acc)

            running_time += duration
            cumulative_times.append(running_time)
            batch_sizes.append(pixel_values.size(0))

    pixel_accuracy = total_correct / max(total_pixels, 1)
    avg_latency = float(np.mean(latencies)) if latencies else float("nan")
    fps = 1.0 / avg_latency if avg_latency > 0 else float("nan")
    batch_accuracies = [float(acc) for acc in batch_accuracies]
    cumulative_times = [float(t) for t in cumulative_times]
    cumulative_accuracies = [float(acc) for acc in cumulative_accuracies]
    if cumulative_times:
        cumulative_times.insert(0, 0.0)
        cumulative_accuracies.insert(0, 0.0)
    if tqdm is not None and hasattr(iterator, "close"):
        iterator.close()

    return EvalResult(
        pixel_accuracy=pixel_accuracy,
        avg_latency=avg_latency,
        fps=fps,
        batch_accuracies=batch_accuracies,
        cumulative_accuracies=cumulative_accuracies,
        cumulative_times=cumulative_times,
        batch_sizes=batch_sizes,
    )


# ---------------------------------------------------------------------------
# dtype 推断
# ---------------------------------------------------------------------------


def infer_input_dtype(model: nn.Module, default: torch.dtype) -> torch.dtype:
    """根据模型参数推断推理输入 dtype。"""

    for param in model.parameters():
        return param.dtype
    return default


# ---------------------------------------------------------------------------
# Matplotlib 配置
# ---------------------------------------------------------------------------


_FONT_CONFIGURED = False


def configure_matplotlib_for_chinese() -> None:
    """确保 Matplotlib 使用支持中文的字体，避免缺字警告。"""

    global _FONT_CONFIGURED  # pylint: disable=global-statement
    if _FONT_CONFIGURED or plt is None:
        return

    plt.rcParams["axes.unicode_minus"] = False
    chosen_font: Optional[str] = None

    if font_manager is not None:
        font_candidates = [
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "Source Han Sans SC",
            "WenQuanYi Micro Hei",
        ]
        available_fonts = {f.name for f in font_manager.fontManager.ttflist}
        for font_name in font_candidates:
            if font_name in available_fonts:
                chosen_font = font_name
                break

        if chosen_font is None:
            fallback_paths = [
                Path(r"C:\Windows\Fonts\msyh.ttc"),
                Path(r"C:\Windows\Fonts\msyhbd.ttc"),
                Path(r"C:\Windows\Fonts\simhei.ttf"),
            ]
            for path in fallback_paths:
                if path.exists():
                    try:
                        font_manager.fontManager.addfont(str(path))
                        chosen_font = font_manager.FontProperties(fname=str(path)).get_name()
                        break
                    except Exception:  # pragma: no cover - 字体注册失败则忽略
                        continue

    if chosen_font:
        plt.rcParams["font.sans-serif"] = [chosen_font]
    else:
        print("提示：未找到可用的中文字体，图表可能存在缺字。")

    _FONT_CONFIGURED = True


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------


def plot_results(
    results: Dict[str, EvalResult], output_path: Path, title: Optional[str] = None
) -> None:
    """绘制不同量化方式的时间-精度曲线图。"""

    if plt is None:
        print("未检测到 matplotlib，跳过绘图。可通过 `pip install matplotlib` 安装。")
        return

    configure_matplotlib_for_chinese()
    try:
        from matplotlib import ticker
    except Exception:  # pragma: no cover - ticker 导入失败时使用默认格式
        ticker = None

    # 曲线使用“累计时间”作为横轴，可以直观看出不同量化方式在相同时间段的精度表现。
    valid_results = {
        name: res
        for name, res in results.items()
        if res.cumulative_times and res.cumulative_accuracies
    }
    if not valid_results:
        print("没有可绘制的数据，跳过图像生成。")
        return

    plt.style.use("seaborn-v0_8-colorblind")
    fig, ax_time = plt.subplots(figsize=(9, 5))
    max_elapsed = 0.0
    all_acc_values: List[float] = []
    endpoints: List[Tuple[float, float, str]] = []

    for name, res in valid_results.items():
        if not res.cumulative_times:
            continue

        elapsed = res.cumulative_times[-1]
        max_elapsed = max(max_elapsed, elapsed)

    if max_elapsed <= 0:
        print("累计时间信息不足，跳过绘图。")
        return

    time_grid = np.linspace(0.0, max_elapsed, 400)

    for name, res in valid_results.items():
        times = np.asarray(res.cumulative_times, dtype=np.float64)
        accs = np.asarray(res.cumulative_accuracies, dtype=np.float64) * 100.0
        if (
            times.ndim != 1
            or accs.ndim != 1
            or len(times) != len(accs)
            or len(times) < 2
        ):
            continue

        # 保证时间递增，必要时进行稳定处理
        times, unique_indices = np.unique(times, return_index=True)
        accs = accs[unique_indices]

        interpolated_accs = np.interp(
            time_grid, times, accs, left=accs[0], right=accs[-1]
        )
        all_acc_values.extend(interpolated_accs.tolist())

        total_time = times[-1]
        display_label = f"{name}（{total_time:.2f}s / {accs[-1]:.2f}%）"
        (line,) = ax_time.plot(
            time_grid, interpolated_accs, label=display_label, linewidth=2
        )
        endpoints.append((total_time, accs[-1], line.get_color()))

    ax_time.set_xlabel("累计推理时间（秒）")
    ax_time.set_ylabel("累计像素准确率（%）")
    ax_time.set_title("不同量化方式的累计时间-精度曲线")
    ax_time.grid(True, linestyle="--", alpha=0.5)
    ax_time.legend(title="方法（时长 / 精度）", loc="upper left")

    if all_acc_values:
        max_acc = max(all_acc_values)
        if max_acc > 0.6:
            print(
                f"提示：累计准确率最高达到 {max_acc:.2f}%，已截断至 0.6%。"
            )
    ax_time.set_ylim(0.0, 0.6)

    ax_time.set_xlim(0, max_elapsed)

    for total_time, accuracy_percent, color in endpoints:
        ax_time.scatter(
            [total_time],
            [accuracy_percent],
            color=color,
            s=35,
            zorder=5,
        )
    if ticker is not None:
        ax_time.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
        ax_time.yaxis.set_minor_locator(ticker.AutoMinorLocator())
        ax_time.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda y, _: f"{y:.2f}%")
        )
        ax_time.xaxis.set_major_locator(ticker.MaxNLocator(6))
        ax_time.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    else:
        from matplotlib.ticker import AutoMinorLocator, FuncFormatter, MultipleLocator  # type: ignore

        ax_time.yaxis.set_major_locator(MultipleLocator(1))
        ax_time.yaxis.set_minor_locator(AutoMinorLocator())
        ax_time.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.2f}%"))

    if title:
        fig.suptitle(title, fontsize=14)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"图像已保存到：{output_path}")


# ---------------------------------------------------------------------------
# 设备管理与评估
# ---------------------------------------------------------------------------


def get_device_label(device: torch.device) -> str:
    """返回简洁的设备标签，例如 CPU、GPU:0。"""

    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        return f"GPU:{index}"
    if device.type == "mps":
        return "MPS"
    return device.type.upper()


def describe_device(device: torch.device) -> str:
    """返回更详细的设备描述，用于打印提示。"""

    label = get_device_label(device)
    if device.type == "cuda" and torch.cuda.is_available():
        index = device.index if device.index is not None else 0
        try:
            name = torch.cuda.get_device_name(index)
            return f"{label}（{name}）"
        except Exception:  # pragma: no cover - 获取名称失败则返回基础标签
            return label
    return label


def parse_devices_arg(devices_arg: str) -> List[torch.device]:
    """解析命令行中的设备列表参数。"""

    normalized = [
        item.strip()
        for item in devices_arg.split(",")
        if item.strip()
    ]
    is_auto = not normalized or devices_arg.strip().lower() == "auto"

    devices: List[torch.device] = []
    seen: set[str] = set()

    def add_device(device: torch.device) -> None:
        key = f"{device.type}:{device.index if device.index is not None else -1}"
        if key in seen:
            return
        seen.add(key)
        devices.append(device)

    if is_auto:
        add_device(torch.device("cpu"))
        if torch.cuda.is_available():
            add_device(torch.device("cuda"))
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():  # type: ignore[attr-defined]
            add_device(torch.device("mps"))
        return devices

    for item in normalized:
        try:
            device = torch.device(item)
        except Exception:
            print(f"警告：无法解析设备 '{item}'，已忽略。")
            continue
        if device.type == "cuda" and not torch.cuda.is_available():
            print(f"警告：请求的设备 '{item}' 不可用（未检测到 CUDA），已忽略。")
            continue
        add_device(device)

    if not devices:
        print("警告：未解析到有效设备，默认使用 CPU。")
        add_device(torch.device("cpu"))

    return devices


def evaluate_on_device(
    base_model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, EvalResult]:
    """在指定设备上评估各类量化方式，返回结果字典。"""

    device_label = get_device_label(device)
    device_desc = describe_device(device)
    print(f"\n=== 设备：{device_desc} ===")

    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        try:
            torch.cuda.set_device(index)
        except Exception as exc:  # pragma: no cover - 设置失败时给出提示
            print(f"警告：无法将当前 CUDA 设备切换到 {index}：{exc}")

    results: Dict[str, EvalResult] = {}

    def run_variant(
        display_name: str,
        short_name: str,
        build_fn: Callable[[], nn.Module],
        eval_device: torch.device,
    ) -> None:
        label = f"{short_name}（{device_label}）"
        try:
            reset_device_state(eval_device)
            model = build_fn()
        except Exception as exc:  # pylint: disable=broad-except
            print(f"{display_name}（{device_label}）失败：{exc}")
            return

        result = evaluate_model(model, dataloader, eval_device, label)
        print(
            f"{display_name}（{device_label}）："
            f"像素精度：{result.pixel_accuracy:.4f}，"
            f"平均延迟：{result.avg_latency:.3f}s，"
            f"FPS：{result.fps:.2f}"
        )
        results[label] = result
        del model
        reset_device_state(eval_device)

    run_variant(
        "FP32 基线",
        "FP32",
        lambda: load_fp32_model(base_model, device),
        device,
    )

    run_variant(
        "INT4 权重量化",
        "INT4",
        lambda: load_int4_weight_only_model(
            base_model, device, use_compile=args.int4_use_compile
        ),
        device,
    )

    if device.type == "cpu":
        run_variant(
            "INT8 静态量化",
            "INT8-Static",
            lambda: load_int8_quantized_model(
                base_model,
                dataloader,
                num_calibration_batches=args.int8_calib_batches,
            ),
            torch.device("cpu"),
        )
    elif device.type == "cuda":
        run_variant(
            "INT8 权重量化",
            "INT8-WeightOnly",
            lambda: load_int8_weight_only_gpu_model(
                base_model, device, use_compile=args.int8_use_compile
            ),
            device,
        )

    run_variant(
        "bf16",
        "bf16",
        lambda: load_bf16_model(base_model, device),
        device,
    )

    return results


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Human Parsing 量化示例")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(r"D:\test_gpu\humanparsing"),
        help="Human Parsing 数据集根目录",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="SimpleUNet 本地权重（.pth/.pt），未提供则使用随机初始化",
    )
    parser.add_argument(
        "--num-classes", type=int, default=20, help="语义分割类别数（含背景）"
    )
    parser.add_argument(
        "--in-channels", type=int, default=3, help="输入图像通道数（默认 RGB）"
    )
    parser.add_argument(
        "--base-channels", type=int, default=32, help="SimpleUNet 基础通道数"
    )
    parser.add_argument(
        "--batch-size", type=int, default=2, help="验证批大小，值越大速度越快但显存占用也更高"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=128,
        help="用于验证的样本数，值越大精度越高；设为 -1 评估全量数据",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=512,
        help="将图片与标签缩放到的分辨率",
    )
    parser.add_argument(
        "--mean",
        type=float,
        nargs=3,
        default=None,
        metavar=("M1", "M2", "M3"),
        help="图像归一化均值（默认使用 ImageNet 均值）",
    )
    parser.add_argument(
        "--std",
        type=float,
        nargs=3,
        default=None,
        metavar=("S1", "S2", "S3"),
        help="图像归一化标准差（默认使用 ImageNet 方差）",
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("./quantization_metrics.png"),
        help="保存精度随时间变化图的路径",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default="auto",
        help="逗号分隔的设备列表，例如 'cpu,cuda'；默认为 auto（根据硬件自动选择可用设备）",
    )
    parser.add_argument(
        "--int8-calib-batches",
        type=int,
        default=64,
        help="INT8 静态量化时用于校准的批次数，越大越精确但耗时增加",
    )
    parser.add_argument(
        "--int4-use-compile",
        action="store_true",
        help="在 INT4 权重量化中启用 torch.compile 加速（需要可用的编译器环境）",
    )
    parser.add_argument(
        "--int8-use-compile",
        action="store_true",
        help="在 INT8 权重量化（GPU）中启用 torch.compile 加速（需要可用的 Triton/编译器环境）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2024,
        help="统一随机种子，保证数据加载与初始化一致",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=None,
        help="PyTorch 使用的 CPU 线程数，未指定则保持默认",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader 的 worker 数，默认根据 CPU 自动设置；在 Windows 上若遇到多进程问题可设为 0",
    )
    parser.add_argument(
        "--allow-tf32",
        action="store_true",
        help="允许在支持的 GPU 上使用 TF32 矩阵计算以换取速度",
    )
    parser.add_argument(
        "--cudnn-benchmark",
        action="store_true",
        help="启用 cuDNN benchmark，可能提升速度但损失可复现性",
    )
    parser.add_argument(
        "--no-deterministic-algorithms",
        action="store_true",
        help="关闭 PyTorch 确定性算法（默认开启以保证复现）",
    )
    args = parser.parse_args()

    env_config = EnvironmentConfig(
        seed=args.seed,
        torch_threads=args.torch_threads,
        cudnn_benchmark=args.cudnn_benchmark,
        cudnn_deterministic=not args.no_deterministic_algorithms,
        allow_tf32=args.allow_tf32,
    )
    env_config.apply()
    print(
        "统一测试环境："
        f"seed={env_config.seed}，"
        f"threads={env_config.torch_threads or '默认'}，"
        f"cuDNN benchmark={'开启' if env_config.cudnn_benchmark else '关闭'}，"
        f"确定性算法={'开启' if env_config.cudnn_deterministic else '关闭'}，"
        f"TF32={'允许' if env_config.allow_tf32 else '禁用'}"
    )

    devices = parse_devices_arg(args.devices)
    device_summary = "、".join(describe_device(dev) for dev in devices)
    print(f"计划对比的设备：{device_summary}")

    dataset = HumanParsingDataset(
        root=args.root,
        image_size=args.image_size,
        max_samples=args.max_samples if args.max_samples > 0 else None,
        mean=list(args.mean) if args.mean is not None else None,
        std=list(args.std) if args.std is not None else None,
        seed=args.seed,
    )
    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else min(4, os.cpu_count() or 1)
    )
    if num_workers < 0:
        num_workers = 0

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        worker_init_fn=make_worker_init_fn(args.seed) if num_workers > 0 else None,
        generator=create_data_loader_generator(args.seed),
    )
    print(f"验证样本数：{len(dataset)}，batch size：{args.batch_size}")
    print(f"DataLoader workers：{num_workers}")

    base_model = build_base_model(
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        base_channels=args.base_channels,
        checkpoint=args.checkpoint,
    )

    results: Dict[str, EvalResult] = {}

    for eval_device in devices:
        device_results = evaluate_on_device(base_model, dataloader, eval_device, args)
        results.update(device_results)

    plot_results(
        results,
        output_path=Path(args.plot_path),
        title="Human Parsing 量化方式对比",
    )


if __name__ == "__main__":
    main()


