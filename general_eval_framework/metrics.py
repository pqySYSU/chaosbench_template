"""
通用指标计算引擎。

核心抽象：MetricsEngine 接收 pred/target 以及一组 VariableConfig，
自动为每个变量计算全套指标，并支持按任意 mask 切片计算（用于分组分析）。

扩展性：通过注册机制可添加领域特定指标（如 CSI, ETS, Brier Score, RMSE of gradients）。
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Callable, Optional
from config import VariableConfig


@dataclass
class MetricsResult:
    """
    单变量、单分组的指标结果容器。

    保留原始台风框架中的四项核心指标，同时预留 ext 字段存放扩展指标。
    """
    variable: str                       # 变量名
    mae: float = 0.0
    rmse: float = 0.0
    bias: float = 0.0
    corr: float = 0.0
    n_samples: int = 0
    ext: Dict[str, float] = field(default_factory=dict)  # 扩展指标

    def to_dict(self) -> Dict:
        d = {
            'variable': self.variable,
            'mae': self.mae,
            'rmse': self.rmse,
            'bias': self.bias,
            'corr': self.corr,
            'n_samples': self.n_samples,
        }
        d.update(self.ext)
        return d


# ---------------------------------------------------------------------------
# 指标函子注册表：用户可以注册新的指标计算函数
# ---------------------------------------------------------------------------
MetricFn = Callable[[np.ndarray, np.ndarray], float]

_METRIC_REGISTRY: Dict[str, MetricFn] = {}


def register_metric(name: str):
    """装饰器：注册新的指标计算函数。"""
    def decorator(fn: MetricFn):
        _METRIC_REGISTRY[name] = fn
        return fn
    return decorator


# ---- 核心指标实现 ----------------------------------------------------------

@register_metric("mae")
def _mae(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - target)))


@register_metric("rmse")
def _rmse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - target) ** 2)))


@register_metric("bias")
def _bias(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(pred - target))


@register_metric("corr")
def _corr(pred: np.ndarray, target: np.ndarray) -> float:
    if len(pred) < 2:
        return 0.0
    return float(np.corrcoef(pred, target)[0, 1])


# ---- 可扩展的海洋/大气领域指标（示例）----------------------------------------

@register_metric("mae_grad")
def _mae_gradient(pred: np.ndarray, target: np.ndarray) -> float:
    """
    梯度 MAE：对空间场数据，计算空间梯度误差的平均绝对误差。
    适用场景：对空间结构敏感的任务（如锋面位置、涡旋位置）。
    注意：输入需为 2D 空间场，此处为简化示例，实际实现需处理边界。
    """
    # 伪代码：实际实现需根据 pred 的 shape 判断是否为空间场
    # grad_pred = np.gradient(pred)
    # grad_target = np.gradient(target)
    # return float(np.mean(np.abs(grad_pred - grad_target)))
    return 0.0  # placeholder


# ---------------------------------------------------------------------------
# MetricsEngine
# ---------------------------------------------------------------------------

class MetricsEngine:
    """
    指标计算引擎。

    初始化时接收 VariableConfig 列表，后续所有计算都按这些变量自动切片。
    """

    def __init__(self, variables: List[VariableConfig], extra_metrics: Optional[List[str]] = None):
        self.variables = variables
        self.extra_metrics = extra_metrics or []

    def compute(self, pred: np.ndarray, target: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, MetricsResult]:
        """
        计算所有变量的全套指标。

        Args:
            pred:   [N, V] 或 [N, ...] 预测数组，第 index 列对应 variables[index]
            target: [N, V] 或 [N, ...] 真值数组
            mask:   [N] bool 数组，True 表示参与计算的样本。用于分组分析。

        Returns:
            Dict[variable_name, MetricsResult]
        """
        if mask is not None:
            pred = pred[mask]
            target = target[mask]

        results = {}
        for var in self.variables:
            # 从多维数组中提取目标变量的切片
            # 假设 pred/target 的最后一个维度或特定维度存放各变量
            # 实际中需根据数据格式调整索引方式
            p = self._extract_variable(pred, var.index)
            t = self._extract_variable(target, var.index)

            result = MetricsResult(variable=var.name, n_samples=len(p))
            result.mae = _METRIC_REGISTRY["mae"](p, t)
            result.rmse = _METRIC_REGISTRY["rmse"](p, t)
            result.bias = _METRIC_REGISTRY["bias"](p, t)
            result.corr = _METRIC_REGISTRY["corr"](p, t)

            # 扩展指标
            for em in self.extra_metrics:
                if em in _METRIC_REGISTRY:
                    result.ext[em] = _METRIC_REGISTRY[em](p, t)

            results[var.name] = result

        return results

    def compute_delta(self, pred: np.ndarray, baseline: np.ndarray, target: np.ndarray,
                      mask: Optional[np.ndarray] = None) -> Dict[str, Dict[str, float]]:
        """
        计算订正改进量：baseline -> pred 相对 target 的提升。

        Returns:
            Dict[variable_name, {"mae_delta": ..., "rmse_delta": ..., ...}]
        """
        if mask is not None:
            pred = pred[mask]
            baseline = baseline[mask]
            target = target[mask]

        improvements = {}
        for var in self.variables:
            p = self._extract_variable(pred, var.index)
            b = self._extract_variable(baseline, var.index)
            t = self._extract_variable(target, var.index)

            mae_base = _METRIC_REGISTRY["mae"](b, t)
            mae_pred = _METRIC_REGISTRY["mae"](p, t)
            rmse_base = _METRIC_REGISTRY["rmse"](b, t)
            rmse_pred = _METRIC_REGISTRY["rmse"](p, t)

            improvements[var.name] = {
                "mae_baseline": mae_base,
                "mae_corrected": mae_pred,
                "mae_delta": mae_base - mae_pred,
                "rmse_baseline": rmse_base,
                "rmse_corrected": rmse_pred,
                "rmse_delta": rmse_base - rmse_pred,
            }
        return improvements

    @staticmethod
    def _extract_variable(arr: np.ndarray, index: int) -> np.ndarray:
        """
        从数组中提取第 index 个变量。

        适配策略：
          - 若 arr 形状为 [N, V]，则直接取 arr[:, index]
          - 若 arr 形状为 [N, H, W, V]（空间场），则取 arr[..., index]
          - 用户可 override 此方法以适配特殊数据布局
        """
        if arr.ndim == 2 and arr.shape[1] > index:
            return arr[:, index]
        elif arr.ndim >= 3:
            # 假设最后一维是变量通道
            return arr[..., index]
        else:
            raise ValueError(f"Cannot extract variable at index {index} from array with shape {arr.shape}")
