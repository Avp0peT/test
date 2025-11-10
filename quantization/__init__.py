"""量化方法模块集合。"""

from .bf16 import load_bf16_model
from .fp32 import load_fp32_model
from .int4_weight_only import load_int4_weight_only_model
from .int8_static import load_int8_quantized_model
from .int8_weight_only_gpu import load_int8_weight_only_gpu_model

__all__ = [
    "load_fp32_model",
    "load_bf16_model",
    "load_int4_weight_only_model",
    "load_int8_quantized_model",
    "load_int8_weight_only_gpu_model",
]

