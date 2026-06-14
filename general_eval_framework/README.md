# General Evaluation Framework for AI4Atmosphere & AI4Ocean

## Design Philosophy

本框架从台风强度订正评估体系中抽象而来，核心设计目标是：**配置驱动、维度无关、指标通用、可视化可扩展**。

## Key Abstractions

### 1. VariableConfig（变量配置）
不再硬编码 "wind" / "pressure"，而是通过配置声明任意数量的目标变量：
- 变量名称（如 SST, SSH, T2M, U10）
- 物理单位
- 在预测张量中的索引位置

### 2. Grouper（分组分析抽象）
不再硬编码 "按台风SID" 或 "按预报时效"，而是通过 `Grouper` 插件按任意维度切片：
- `TemporalGrouper`: 按时间维度（forecast_hour, lead_time, month, season）
- `SpatialGrouper`: 按空间维度（lat/lon bin, region_mask, depth_level）
- `CategoricalGrouper`: 按类别维度（storm_id, ensemble_member, scenario_id）

### 3. MetricsEngine（指标引擎）
自动为每个配置的变量计算全套指标：MAE, RMSE, Bias, Correlation。支持扩展到自定义指标（如 CSI, POD, Brier Score）。

### 4. PlotRegistry（可视化注册表）
图表类型通过注册表机制扩展，核心内置：散点图、误差分布、时间序列、分组误差曲线、空间误差分布图。

## Architecture

```
general_eval_framework/
├── evaluate.py          # CLI entrypoint, reads YAML config
├── config.py            # Config dataclasses (EvalConfig, VariableConfig, GrouperConfig)
├── evaluator.py         # GeneralEvaluator: orchestrates inference -> metrics -> analysis -> plots
├── metrics.py           # MetricsEngine: computes metrics per variable, per group
├── analyzer.py          # GroupAnalyzer: slices data by arbitrary Grouper plugins
├── plotter.py           # PlotRegistry: dispatches to registered plotters
├── model_loader.py      # AbstractModelLoader interface + torch-specific impl
└── README.md
```

## Usage Pattern

```yaml
# eval_config.yaml
dataset:
  data_path: "./data/test.nc"
  split: "test"
  batch_size: 32

model:
  checkpoint: "./checkpoints/model.ckpt"
  loader_module: "my_project.model_loader"   # 用户实现的加载器

variables:
  - name: "sst"
    unit: "K"
    index: 0
  - name: "ssh"
    unit: "m"
    index: 1

groups:                    # 分组分析维度，可配置多个
  - type: "temporal"
    key: "lead_time"
    name: "Lead Time (h)"
  - type: "categorical"
    key: "basin_id"
    name: "Ocean Basin"

baseline:
  enabled: true
  field_name: "raw_forecast"   # 原始预报字段名，用于对比改进量

plots:
  - "scatter"
  - "error_distribution"
  - "grouped_error_curve"
  - "timeseries"              # 对特定样本ID绘制时间序列

output_dir: "./results/eval_001"
```

```bash
python general_eval_framework/evaluate.py --config eval_config.yaml
```
