"""
General Evaluation Framework for AI4Atmosphere & AI4Ocean

模块化评估框架，核心组件：
- config:     配置系统（EvalConfig, VariableConfig, GrouperConfig, ...）
- metrics:    指标引擎（MetricsEngine, 可扩展指标注册表）
- analyzer:   分组分析器（Grouper插件体系, Overall/Grouped/Sample分析）
- plotter:    可视化注册表（PlotRegistry, 可扩展图表类型）
- model_loader: 模型加载抽象接口（AbstractModelLoader, 支持多框架）
- evaluator:  通用评估流程控制器（GeneralEvaluator）
- evaluate:   CLI入口

扩展方式：
  1. 新指标:   @register_metric("my_metric") def my_metric(pred, target): ...
  2. 新Grouper: 继承 Grouper 基类，在 build_grouper 工厂中注册
  3. 新图表:   @PlotRegistry.register("my_plot") class MyPlotter(BasePlotter): ...
  4. 新加载器: 继承 AbstractModelLoader，在 build_model_loader 工厂中注册
"""

from .config import EvalConfig, VariableConfig, GrouperConfig, BaselineConfig, PlotConfig
from .metrics import MetricsEngine, MetricsResult, register_metric
from .analyzer import (
    Grouper, TemporalGrouper, CategoricalGrouper, SpatialGrouper,
    OverallAnalyzer, GroupedAnalyzer, SampleAnalyzer, find_top_samples, build_grouper
)
from .plotter import PlotRegistry, BasePlotter
from .model_loader import AbstractModelLoader, TorchModelLoader, build_model_loader
from .evaluator import GeneralEvaluator

__all__ = [
    # Config
    "EvalConfig", "VariableConfig", "GrouperConfig", "BaselineConfig", "PlotConfig",
    # Metrics
    "MetricsEngine", "MetricsResult", "register_metric",
    # Analyzer
    "Grouper", "TemporalGrouper", "CategoricalGrouper", "SpatialGrouper",
    "OverallAnalyzer", "GroupedAnalyzer", "SampleAnalyzer",
    "find_top_samples", "build_grouper",
    # Plotter
    "PlotRegistry", "BasePlotter",
    # Model Loader
    "AbstractModelLoader", "TorchModelLoader", "build_model_loader",
    # Evaluator
    "GeneralEvaluator",
]
