"""
通用评估流程控制器 (GeneralEvaluator)。

核心职责：
  1. 接收配置化的模型、数据、评估方案（EvalConfig）
  2. 执行推理 → 存储 pred/target/meta
  3. 按 EvalConfig 中声明的分析维度，调用对应 Analyzer
  4. 按 EvalConfig 中声明的图表类型，调用对应 Plotter
  5. 保存原始预测结果 CSV

与原台风框架 Evaluator 的区别：
  - 不再硬编码 "wind/pres"、"forecast_hour"、"storm_sid"
  - 所有变量、分组维度、图表类型均来自 EvalConfig
  - 支持用户自定义 Analyzer 和 Plotter 的扩展
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any

from config import EvalConfig, VariableConfig, GrouperConfig, BaselineConfig
from metrics import MetricsEngine, MetricsResult
from analyzer import (
    OverallAnalyzer,
    GroupedAnalyzer,
    SampleAnalyzer,
    find_top_samples,
)
from plotter import PlotRegistry, BasePlotter


class GeneralEvaluator:
    """
    通用评估器。

    用法：
        config = EvalConfig.from_yaml("eval_config.yaml")
        evaluator = GeneralEvaluator(model, dataloader, dataset, device, config)
        evaluator.run()
    """

    def __init__(
        self,
        model: Any,                    # 模型对象（torch.nn.Module 或用户自定义类型）
        dataloader: Any,               # 数据加载器
        dataset: Any,                  # 数据集（需支持反标准化/后处理）
        device: Any,                   # 计算设备
        config: EvalConfig,
    ):
        self.model = model
        self.dataloader = dataloader
        self.dataset = dataset
        self.device = device
        self.config = config

        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 初始化指标引擎
        self.metrics_engine = MetricsEngine(
            variables=config.variables,
            extra_metrics=[]  # 可通过配置扩展
        )

        # 初始化分析器
        self.overall_analyzer = OverallAnalyzer(self.output_dir, self.metrics_engine)
        self.grouped_analyzer = GroupedAnalyzer(self.output_dir, self.metrics_engine)
        self.sample_analyzer = SampleAnalyzer(
            self.output_dir, self.metrics_engine,
            id_key=config.dataset.get("sample_id_key", "sample_id"),
            time_key=config.dataset.get("time_key", "timestamp")
        )

        # 存储推理结果
        self.pred: Optional[np.ndarray] = None
        self.target: Optional[np.ndarray] = None
        self.baseline: Optional[np.ndarray] = None
        self.meta: Optional[List[Dict]] = None

    # -----------------------------------------------------------------------
    # 推理
    # -----------------------------------------------------------------------

    def run_inference(self) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """
        执行模型推理并收集结果。

        设计说明：
          - 推理循环需适配具体模型的输入签名，此处提供通用模板。
          - 对于复杂输入（如历史时间步、辅助特征），用户可在子类中 override。
          - baseline 字段可选，仅在配置中启用时收集。
        """
        all_pred = []
        all_target = []
        all_baseline = []
        all_meta = []

        # 判断模型是否为 PyTorch 模块
        is_torch = hasattr(self.model, 'eval') and hasattr(self.model, 'to')

        if is_torch:
            self.model.eval()
            import torch as _torch
            context = _torch.no_grad
        else:
            context = lambda: __import__('contextlib').nullcontext()

        with context():
            for batch in self.dataloader:
                # ---- 提取输入（需根据具体任务调整）----
                # 通用约定：batch 为 dict，包含模型所需的全部输入和标签
                # 必填字段："input" 或各具体字段名，"target" 为真值
                # 可选字段："baseline"（原始预报），"meta"（元信息）

                if isinstance(batch, dict):
                    # 从 batch 中构建模型输入
                    # 策略1：若 batch 包含 "input" 键，直接传入
                    # 策略2：否则将 batch 中除 target/meta/baseline 外的全部传入模型
                    if "input" in batch:
                        model_input = batch["input"]
                        if is_torch:
                            model_input = model_input.to(self.device)
                    else:
                        # 过滤掉非输入字段
                        skip_keys = {"target", "baseline", "meta"}
                        model_input = {k: (v.to(self.device) if is_torch and hasattr(v, 'to') else v)
                                       for k, v in batch.items() if k not in skip_keys}

                    target = batch["target"]
                    if is_torch and hasattr(target, 'to'):
                        target = target.to(self.device)

                    # 基线
                    baseline = batch.get("baseline", None)
                    if baseline is not None and is_torch and hasattr(baseline, 'to'):
                        baseline = baseline.to(self.device)

                    # 元信息
                    meta = batch.get("meta", [])
                else:
                    # 若 batch 为元组 (input, target, ...) 格式
                    model_input = batch[0]
                    target = batch[1]
                    baseline = batch[2] if len(batch) > 2 else None
                    meta = batch[3] if len(batch) > 3 else []

                # ---- 推理 ----
                if is_torch:
                    pred = self.model(model_input)
                    if hasattr(pred, 'detach'):
                        pred = pred.detach()
                else:
                    pred = self.model(model_input)

                # ---- 后处理：反标准化 ----
                # dataset 需暴露 inverse_transform / denormalize 方法
                if hasattr(self.dataset, 'inverse_transform'):
                    pred = self.dataset.inverse_transform(pred)
                    target = self.dataset.inverse_transform(target)
                    if baseline is not None:
                        baseline = self.dataset.inverse_transform(baseline)
                elif hasattr(self.dataset, 'denormalize_target'):
                    pred = self.dataset.denormalize_target(pred)
                    target = self.dataset.denormalize_target(target)
                    if baseline is not None:
                        baseline = self.dataset.denormalize_target(baseline)

                # ---- 转为 numpy ----
                if is_torch and hasattr(pred, 'cpu'):
                    pred = pred.cpu().numpy()
                    target = target.cpu().numpy()
                    if baseline is not None:
                        baseline = baseline.cpu().numpy()
                elif hasattr(pred, 'numpy'):
                    pred = pred.numpy()
                    target = target.numpy()
                    if baseline is not None:
                        baseline = baseline.numpy()

                all_pred.append(pred)
                all_target.append(target)
                if baseline is not None:
                    all_baseline.append(baseline)

                # 处理元信息：若 meta 是批量结构（如 list of dict），直接扩展
                # 若 meta 未提供，则从 batch 的其他字段自动构造最小元信息
                if meta:
                    if isinstance(meta, list):
                        all_meta.extend(meta)
                    else:
                        # 假设 meta 是单个字典，复制 batch_size 次（简化处理）
                        bs = len(pred)
                        all_meta.extend([meta] * bs)
                else:
                    # 尝试从 batch 的其他字段构造元信息
                    bs = len(pred)
                    for i in range(bs):
                        m = {}
                        for k in ["sample_id", "timestamp", "lat", "lon", "forecast_hour", "depth"]:
                            if k in batch:
                                v = batch[k]
                                if isinstance(v, list):
                                    m[k] = v[i] if i < len(v) else None
                                elif hasattr(v, '__getitem__'):
                                    try:
                                        m[k] = v[i].item() if hasattr(v[i], 'item') else v[i]
                                    except (IndexError, TypeError):
                                        m[k] = None
                                else:
                                    m[k] = v
                        all_meta.append(m)

        self.pred = np.concatenate(all_pred, axis=0)
        self.target = np.concatenate(all_target, axis=0)
        if all_baseline:
            self.baseline = np.concatenate(all_baseline, axis=0)
        self.meta = all_meta

        print(f"Inference complete: {len(self.pred)} samples")
        return self.pred, self.target, self.meta

    # -----------------------------------------------------------------------
    # 评估流程
    # -----------------------------------------------------------------------

    def run(self):
        """
        执行完整的评估流程。

        步骤：
          1. 推理
          2. 保存预测结果 CSV
          3. 总体指标
          4. 按各分组维度分析
          5. 单样本分析（自动选择样本最多的 N 个，或配置指定）
          6. 生成配置中声明的全部图表
        """
        # 1. 推理
        print("\nRunning inference...")
        self.run_inference()

        # 2. 保存原始预测
        if self.config.save_predictions:
            self._save_predictions()

        # 3. 总体分析
        print("\n" + "=" * 50)
        self.overall_analyzer.analyze(self.pred, self.target, baseline=self.baseline)

        # 4. 分组分析
        for gconfig in self.config.groups:
            print(f"\nAnalyzing by group: {gconfig.name}...")
            df = self.grouped_analyzer.analyze(
                self.pred, self.target, self.meta, gconfig, baseline=self.baseline
            )
            # 分组误差曲线图
            if "grouped_error_curve" in [p.name for p in self.config.plots]:
                plotter_cls = PlotRegistry.get("grouped_error_curve")
                plotter = plotter_cls(self.output_dir, self.config.dpi)
                plotter.plot(self.pred, self.target, self.meta, self.config.variables,
                             group_data=df)

        # 5. 单样本分析
        auto_n = self.config.dataset.get("auto_analyze_n", 3)
        if auto_n > 0:
            id_key = self.config.dataset.get("sample_id_key", "sample_id")
            top_samples = find_top_samples(self.meta, id_key, n=auto_n)
            print(f"\nAuto-analyzing top {auto_n} samples:")
            for sid, count in top_samples:
                print(f"  {sid}: {count} samples")
                self._analyze_sample(sid)

        # 6. 通用图表（不依赖分组结果的）
        for pconfig in self.config.plots:
            if pconfig.name == "grouped_error_curve":
                continue  # 已在分组分析中处理
            if pconfig.name not in PlotRegistry.list():
                print(f"Warning: unknown plot type '{pconfig.name}', skipping")
                continue

            print(f"\nGenerating plot: {pconfig.name}...")
            plotter_cls = PlotRegistry.get(pconfig.name)
            plotter = plotter_cls(self.output_dir, self.config.dpi)
            plotter.plot(self.pred, self.target, self.meta, self.config.variables, **pconfig.params)

        print(f"\n{'='*50}")
        print(f"Evaluation complete! Results saved to {self.output_dir}")
        print(f"{'='*50}")

    def _analyze_sample(self, sample_id: str):
        """分析单个样本，并生成时间序列图。"""
        df = self.sample_analyzer.analyze(
            self.pred, self.target, self.meta, sample_id, baseline=self.baseline
        )
        if df is not None and "timeseries" in [p.name for p in self.config.plots]:
            # 从 meta 中提取时间戳
            time_key = self.config.dataset.get("time_key", "timestamp")
            mask = np.array([str(m.get(self.config.dataset.get("sample_id_key", "sample_id"), ""))
                             == sample_id for m in self.meta])
            timestamps = [pd.to_datetime(m.get(time_key, "1970-01-01")) for m in np.array(self.meta)[mask]]
            sort_idx = np.argsort(timestamps)
            timestamps = [timestamps[i] for i in sort_idx]

            sub_pred = self.pred[mask][sort_idx]
            sub_target = self.target[mask][sort_idx]
            sub_baseline = self.baseline[mask][sort_idx] if self.baseline is not None else None

            plotter_cls = PlotRegistry.get("timeseries")
            plotter = plotter_cls(self.output_dir, self.config.dpi)
            plotter.plot(sub_pred, sub_target, self.meta, self.config.variables,
                         sample_id=sample_id, timestamps=timestamps, baseline=sub_baseline)

    def _save_predictions(self):
        """保存所有预测结果为 CSV。"""
        records = []
        for i, m in enumerate(self.meta):
            rec = dict(m)  # 复制元信息
            for var in self.config.variables:
                p = self.metrics_engine._extract_variable(self.pred, var.index)
                t = self.metrics_engine._extract_variable(self.target, var.index)
                rec[f"pred_{var.name}"] = p[i]
                rec[f"target_{var.name}"] = t[i]
                if self.baseline is not None:
                    b = self.metrics_engine._extract_variable(self.baseline, var.index)
                    rec[f"baseline_{var.name}"] = b[i]
            records.append(rec)

        df = pd.DataFrame(records)
        df.to_csv(self.output_dir / self.config.prediction_filename, index=False)
        print(f"Predictions saved to {self.output_dir / self.config.prediction_filename}")
