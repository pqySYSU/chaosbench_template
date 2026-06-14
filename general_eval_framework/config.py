"""
配置系统：通过 dataclass 定义评估方案的全部参数，支持从 YAML/JSON 加载。

核心思想：将评估的“变量定义、分组维度、图表类型、基线对比”全部外化为配置，
使得同一套代码无需修改即可评估不同任务（海表温度订正、台风路径预报、海浪高度预测等）。
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
import yaml


@dataclass
class VariableConfig:
    """
    目标变量配置。

    在 AI4Atmosphere/Ocean 任务中，模型可能同时预测多个物理量。
    例如：
      - 台风任务: wind (index=0), pressure (index=1)
      - 海洋任务: SST (index=0), SSH (index=1), SSS (index=2)
      - 大气任务: T2M (index=0), U10 (index=1), V10 (index=2), Q2M (index=3)
    """
    name: str           # 变量名称，如 "sst", "u10", "ssh"
    unit: str           # 物理单位，如 "K", "m/s", "m"
    index: int          # 在预测张量中的列索引
    description: str = ""  # 可选描述


@dataclass
class GrouperConfig:
    """
    分组分析维度配置。

    分组是评估中最关键的分析手段。不同任务关心的分组维度完全不同：
      - 台风/热带气旋: 按预报时效(forecast_hour)、按台风ID(storm_id)
      - 海洋环流: 按深度层(depth_level)、按海盆(basin_id)
      - 中尺度对流: 按季节(season)、按地理区域(region_mask)
      - 全球气候: 按纬度带(lat_band)、按月份(month)

    type 字段决定使用哪个 Grouper 实现类：
      - "temporal"    -> TemporalGrouper: 时间连续维度的等宽或自定义分箱
      - "spatial"     -> SpatialGrouper: 空间网格或预定义区域掩码
      - "categorical" -> CategoricalGrouper: 离散类别（ID、标签、枚举）
      - "custom"      -> 用户通过配置指定自定义 Grouper 类路径
    """
    type: str           # grouper 类型标识
    key: str            # 元数据中的分组键名，如 "forecast_hour", "depth", "region"
    name: str           # 显示名称，用于图表标题和 CSV 列名
    params: Dict[str, Any] = field(default_factory=dict)
    # params 可包含分箱参数，如 bins, bin_edges, mask_file 等，
    # 具体含义由对应 Grouper 实现解释


@dataclass
class BaselineConfig:
    """
    基线/对照实验配置（可选）。

    在订正任务中，通常需要与原始数值预报（如 ECMWF/AIFS/ERA5）对比，
    计算 "Correction Improvement"。在纯预报任务中，可与 persistence 或 climatology 对比。
    """
    enabled: bool = False
    field_name: str = ""      # 基线字段在 batch/data 中的名称
    label: str = "Baseline"   # 图表中显示的基线标签


@dataclass
class PlotConfig:
    """
    图表配置。

    name: 图表类型标识，对应 PlotRegistry 中注册的 plotter。
    常见通用图表：
      - "scatter":          预测 vs 观测散点图（所有任务通用）
      - "error_distribution": 误差直方图 + CDF（所有任务通用）
      - "grouped_error_curve": 按分组维度的误差曲线（如按预报时效的 MAE 曲线）
      - "timeseries":       单样本时间序列（如单个台风、单个浮标、单个网格点）
      - "spatial_error_map": 空间误差分布图（需 lat/lon 网格信息，适用有空间结构的任务）
      - "spectral_error":   谱误差分析（适用具有波动特征的任务，如海浪、重力波）
    """
    name: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalConfig:
    """
    评估方案顶层配置。

    一个完整的评估方案 = 定义变量 + 定义分组维度 + 定义基线 + 定义图表。
    """
    # 数据集与模型
    dataset: Dict[str, Any] = field(default_factory=dict)
    model: Dict[str, Any] = field(default_factory=dict)

    # 评估内容
    variables: List[VariableConfig] = field(default_factory=list)
    groups: List[GrouperConfig] = field(default_factory=list)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    plots: List[PlotConfig] = field(default_factory=list)

    # 输出
    output_dir: str = "./results/evaluation"
    dpi: int = 150
    save_predictions: bool = True
    prediction_filename: str = "all_predictions.csv"

    @classmethod
    def from_yaml(cls, path: str) -> "EvalConfig":
        """从 YAML 加载配置，支持嵌套 dataclass 反序列化。"""
        with open(path, 'r', encoding='utf-8') as f:
            raw = yaml.safe_load(f)

        # 手动转换嵌套结构（实际可用 dacite 等库简化）
        variables = [VariableConfig(**v) for v in raw.pop('variables', [])]
        groups = [GrouperConfig(**g) for g in raw.pop('groups', [])]
        baseline = BaselineConfig(**raw.pop('baseline', {}))
        plots = [PlotConfig(**p) for p in raw.pop('plots', [])]

        return cls(
            variables=variables,
            groups=groups,
            baseline=baseline,
            plots=plots,
            **raw
        )
