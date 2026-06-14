"""
通用可视化模块。

核心抽象：PlotRegistry 注册表 + 各图表类型的独立实现。
用户可以通过注册新类来扩展图表类型，无需修改框架核心代码。

设计要点：
  - 每个 Plotter 接收通用的 pred/target/meta 数据，以及 VariableConfig 列表
  - 图表标题、轴标签自动从 VariableConfig 的 name/unit 生成
  - 支持基线叠加（可选）
  - 输出格式统一为 PNG（可扩展为 PDF/HTML/交互式）
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from pathlib import Path
from typing import List, Dict, Optional, Any
from abc import ABC, abstractmethod
from config import VariableConfig

# 中文字体设置
rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False


# ===========================================================================
# PlotRegistry
# ===========================================================================

class PlotRegistry:
    """
    图表注册表。

    通过字符串名称映射到具体的 Plotter 类，实现配置驱动的图表生成。
    """
    _registry: Dict[str, type] = {}

    @classmethod
    def register(cls, name: str):
        def decorator(plotter_cls: type):
            cls._registry[name] = plotter_cls
            return plotter_cls
        return decorator

    @classmethod
    def get(cls, name: str) -> type:
        if name not in cls._registry:
            raise ValueError(f"Unknown plot type: {name}. Available: {list(cls._registry.keys())}")
        return cls._registry[name]

    @classmethod
    def list(cls) -> List[str]:
        return list(cls._registry.keys())


# ===========================================================================
# 抽象基类
# ===========================================================================

class BasePlotter(ABC):
    """所有图表实现类的抽象基类。"""

    def __init__(self, output_dir: Path, dpi: int = 150):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi

    @abstractmethod
    def plot(self, pred: np.ndarray, target: np.ndarray, meta: List[Dict],
             variables: List[VariableConfig], **kwargs) -> None:
        """
        绘制图表。

        Args:
            pred:      预测数组
            target:    真值数组
            meta:      元数据列表
            variables: 变量配置列表
            **kwargs:  额外参数（如 baseline, group_data 等）
        """
        pass


# ===========================================================================
# 内置图表实现
# ===========================================================================

@PlotRegistry.register("scatter")
class ScatterPlotter(BasePlotter):
    """
    预测 vs 观测散点图。

    所有回归/订正任务的通用图表。
    每个变量一个子图，叠加完美预测参考线 y=x。
    """

    def plot(self, pred, target, meta, variables, **kwargs):
        n_vars = len(variables)
        fig, axes = plt.subplots(1, n_vars, figsize=(7 * n_vars, 6))
        if n_vars == 1:
            axes = [axes]

        for ax, var in zip(axes, variables):
            p = pred[..., var.index] if pred.ndim >= 3 else pred[:, var.index]
            t = target[..., var.index] if target.ndim >= 3 else target[:, var.index]

            ax.scatter(t, p, alpha=0.4, s=15, edgecolors='none', c='tab:blue')
            vmin, vmax = t.min(), t.max()
            ax.plot([vmin, vmax], [vmin, vmax], 'k--', linewidth=2, label='Perfect')
            ax.set_xlabel(f"Observed {var.name} ({var.unit})", fontsize=11)
            ax.set_ylabel(f"Predicted {var.name} ({var.unit})", fontsize=11)
            ax.set_title(f"{var.name}: Predicted vs Observed", fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / "scatter.png", dpi=self.dpi, bbox_inches='tight')
        plt.close()


@PlotRegistry.register("error_distribution")
class ErrorDistributionPlotter(BasePlotter):
    """
    误差分布图：直方图 + 绝对误差 CDF。

    每个变量两个子图（误差直方图、绝对误差累积分布），
    帮助判断误差是否服从正态分布、是否存在长尾问题。
    """

    def plot(self, pred, target, meta, variables, **kwargs):
        n_vars = len(variables)
        fig, axes = plt.subplots(n_vars, 2, figsize=(14, 5 * n_vars))
        if n_vars == 1:
            axes = axes.reshape(1, -1)

        for i, var in enumerate(variables):
            p = pred[..., var.index] if pred.ndim >= 3 else pred[:, var.index]
            t = target[..., var.index] if target.ndim >= 3 else target[:, var.index]
            error = p - t
            abs_err = np.abs(error)

            # 直方图
            axes[i, 0].hist(error, bins=50, color=f'C{i}', alpha=0.7, edgecolor='black')
            axes[i, 0].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
            axes[i, 0].axvline(x=error.mean(), color='green', linestyle='--', linewidth=2,
                               label=f'Mean: {error.mean():.3f}')
            axes[i, 0].set_xlabel(f"Error ({var.unit})", fontsize=11)
            axes[i, 0].set_ylabel("Frequency", fontsize=11)
            axes[i, 0].set_title(f"{var.name} Error Distribution", fontsize=12, fontweight='bold')
            axes[i, 0].legend()
            axes[i, 0].grid(True, alpha=0.3)

            # CDF
            sorted_err = np.sort(abs_err)
            cdf = np.arange(1, len(sorted_err) + 1) / len(sorted_err)
            axes[i, 1].plot(sorted_err, cdf, linewidth=2, color=f'C{i}')
            mae = np.mean(abs_err)
            axes[i, 1].axvline(x=mae, color='red', linestyle='--', label=f'MAE: {mae:.3f}')
            axes[i, 1].set_xlabel(f"Absolute Error ({var.unit})", fontsize=11)
            axes[i, 1].set_ylabel("Cumulative Probability", fontsize=11)
            axes[i, 1].set_title(f"{var.name} Absolute Error CDF", fontsize=12, fontweight='bold')
            axes[i, 1].legend()
            axes[i, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / "error_distribution.png", dpi=self.dpi, bbox_inches='tight')
        plt.close()


@PlotRegistry.register("grouped_error_curve")
class GroupedErrorCurvePlotter(BasePlotter):
    """
    分组误差曲线。

    接收 GroupedAnalyzer 生成的 DataFrame，绘制各组 MAE/RMSE 变化曲线。
    适用场景：
      - 按预报时效的误差增长曲线
      - 按深度的误差分布
      - 按季节的误差对比
    """

    def plot(self, pred, target, meta, variables, **kwargs):
        group_data: pd.DataFrame = kwargs.get("group_data")
        if group_data is None:
            print("Warning: group_data not provided for grouped_error_curve")
            return

        group_dim = group_data["group_dim"].iloc[0]
        n_vars = len(variables)

        fig, axes = plt.subplots(2, n_vars, figsize=(7 * n_vars, 10))
        if n_vars == 1:
            axes = axes.reshape(-1, 1)

        for j, var in enumerate(variables):
            df_var = group_data[group_data["variable"] == var.name]

            # MAE 曲线
            axes[0, j].plot(df_var["group_label"], df_var["mae"], 'o-',
                            color='tab:blue', linewidth=2, markersize=6)
            axes[0, j].set_xlabel(group_dim, fontsize=11)
            axes[0, j].set_ylabel(f"MAE ({var.unit})", fontsize=11)
            axes[0, j].set_title(f"{var.name} MAE by {group_dim}", fontsize=12, fontweight='bold')
            axes[0, j].grid(True, alpha=0.3)
            axes[0, j].tick_params(axis='x', rotation=45)

            # Bias 曲线
            axes[1, j].plot(df_var["group_label"], df_var["bias"], 'o-',
                            color='tab:red', linewidth=2, markersize=6)
            axes[1, j].axhline(y=0, color='black', linestyle='--', alpha=0.5)
            axes[1, j].fill_between(range(len(df_var)), df_var["bias"], 0, alpha=0.3, color='tab:red')
            axes[1, j].set_xlabel(group_dim, fontsize=11)
            axes[1, j].set_ylabel(f"Bias ({var.unit})", fontsize=11)
            axes[1, j].set_title(f"{var.name} Bias by {group_dim}", fontsize=12, fontweight='bold')
            axes[1, j].grid(True, alpha=0.3)
            axes[1, j].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        safe_name = group_dim.replace(" ", "_")
        plt.savefig(self.output_dir / f"error_curve_by_{safe_name}.png",
                    dpi=self.dpi, bbox_inches='tight')
        plt.close()


@PlotRegistry.register("timeseries")
class TimeseriesPlotter(BasePlotter):
    """
    单样本时间序列图。

    对应原框架的 storm_timeseries，泛化为任意 sample_id。
    展示 Observed / Predicted / Baseline（如有）三条曲线。
    """

    def plot(self, pred, target, meta, variables, **kwargs):
        sample_id = kwargs.get("sample_id")
        baseline = kwargs.get("baseline")
        timestamps = kwargs.get("timestamps")

        if sample_id is None or timestamps is None:
            return

        has_baseline = baseline is not None
        n_vars = len(variables)

        fig, axes = plt.subplots(2, n_vars, figsize=(8 * n_vars, 10))
        if n_vars == 1:
            axes = axes.reshape(-1, 1)

        for j, var in enumerate(variables):
            p = pred[..., var.index] if pred.ndim >= 3 else pred[:, var.index]
            t = target[..., var.index] if target.ndim >= 3 else target[:, var.index]
            err = p - t

            # 时间序列
            axes[0, j].plot(timestamps, t, 'o-', label='Observed', color='black', linewidth=2)
            axes[0, j].plot(timestamps, p, 's--', label='Predicted', color='tab:blue', linewidth=2)
            if has_baseline:
                b = baseline[..., var.index] if baseline.ndim >= 3 else baseline[:, var.index]
                axes[0, j].plot(timestamps, b, '^:', label='Baseline', color='tab:green', linewidth=2)
            axes[0, j].set_xlabel("Time", fontsize=11)
            axes[0, j].set_ylabel(f"{var.name} ({var.unit})", fontsize=11)
            axes[0, j].set_title(f"{var.name} Time Series", fontsize=12, fontweight='bold')
            axes[0, j].legend()
            axes[0, j].grid(True, alpha=0.3)
            axes[0, j].tick_params(axis='x', rotation=45)

            # 误差序列
            axes[1, j].plot(timestamps, err, 's--', color='tab:blue', linewidth=2)
            axes[1, j].axhline(y=0, color='black', linestyle='--', alpha=0.5)
            axes[1, j].fill_between(timestamps, err, 0, alpha=0.3, color='tab:blue')
            axes[1, j].set_xlabel("Time", fontsize=11)
            axes[1, j].set_ylabel(f"Error ({var.unit})", fontsize=11)
            axes[1, j].set_title(f"{var.name} Error", fontsize=12, fontweight='bold')
            axes[1, j].grid(True, alpha=0.3)
            axes[1, j].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig(self.output_dir / f"sample_{sample_id}_timeseries.png",
                    dpi=self.dpi, bbox_inches='tight')
        plt.close()


@PlotRegistry.register("spatial_error_map")
class SpatialErrorMapPlotter(BasePlotter):
    """
    空间误差分布图。

    适用场景：具有空间网格结构的任务（如全球气候模式、区域海洋模式）。
    需额外接收 lat/lon 网格信息，绘制 MAE/RMSE 的空间分布。

    实现说明：
      - 要求 meta 中每个样本包含 lat/lon（或网格索引 ix, iy）
      - 若数据是规则的 lat/lon 网格，可直接用 pcolormesh/imshow
      - 若数据是不规则采样点（如浮标、飞机观测），需先插值到规则网格
      - 需安装 cartopy 或 basemap 库（此处为架构示意）
    """

    def plot(self, pred, target, meta, variables, **kwargs):
        # 从 meta 中提取 lat/lon
        lats = np.array([m.get("lat", np.nan) for m in meta])
        lons = np.array([m.get("lon", np.nan) for m in meta])

        if np.isnan(lats).all() or np.isnan(lons).all():
            print("Warning: lat/lon not available in meta, skipping spatial_error_map")
            return

        n_vars = len(variables)
        fig, axes = plt.subplots(1, n_vars, figsize=(7 * n_vars, 6))
        if n_vars == 1:
            axes = [axes]

        # 注意：实际使用需 import cartopy.crs as ccrs
        # 此处用散点图作为通用 fallback，规则网格场景下应替换为 pcolormesh
        for ax, var in zip(axes, variables):
            p = pred[..., var.index] if pred.ndim >= 3 else pred[:, var.index]
            t = target[..., var.index] if target.ndim >= 3 else target[:, var.index]
            err = np.abs(p - t)

            sc = ax.scatter(lons, lats, c=err, cmap='Reds', s=10, alpha=0.6)
            ax.set_xlabel("Longitude", fontsize=11)
            ax.set_ylabel("Latitude", fontsize=11)
            ax.set_title(f"{var.name} Spatial MAE ({var.unit})", fontsize=12, fontweight='bold')
            plt.colorbar(sc, ax=ax, label=f"MAE ({var.unit})")

        plt.tight_layout()
        plt.savefig(self.output_dir / "spatial_error_map.png", dpi=self.dpi, bbox_inches='tight')
        plt.close()
