"""
通用分析器模块。

核心抽象：将原台风框架中硬编码的 "按预报时效分析" 和 "按台风分析"
抽象为基于 Grouper 插件的分组分析系统。

不同 AI4Atmosphere/Ocean 任务的分组维度差异巨大，
因此 Analyzer 不再关心具体分组逻辑，而是委托给 Grouper 实现。
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from config import VariableConfig, GrouperConfig
from metrics import MetricsEngine, MetricsResult


# ===========================================================================
# Grouper 抽象体系
# ===========================================================================

class Grouper(ABC):
    """
    分组器抽象基类。

    职责：给定元数据列表 meta（每个元素是 dict），返回每个样本所属的分组标签。
    分组标签可以是：数值（时次、深度）、字符串（类别ID）、或区间标签（纬度带）。
    """

    def __init__(self, config: GrouperConfig):
        self.config = config

    @abstractmethod
    def get_labels(self, meta: List[Dict[str, Any]]) -> np.ndarray:
        """
        为每个样本生成分组标签。

        Args:
            meta: 长度 N 的列表，每个元素是包含样本元信息的字典。
                  字典中必须包含 self.config.key 对应的值。

        Returns:
            labels: [N] 数组，元素类型不限（str/int/float）。
                    相同值的样本被分到同一组。
        """
        pass

    @abstractmethod
    def get_group_name(self, label) -> str:
        """将分组标签转换为可读的显示名称。"""
        pass


class TemporalGrouper(Grouper):
    """
    时间维度分组器。

    适用场景：
      - 台风：按 forecast_hour（0, 6, 12, ..., 240）
      - 海浪：按 lead_time（0-72h, 72-144h, ...）
      - 气候：按 month（1-12）、season（DJF, MAM, JJA, SON）

    支持两种模式：
      - 精确值分组（bins 为 None）：每个唯一值自成一组
      - 自定义分箱（bins 为列表）：如 [0, 24, 48, 72, 120] 表示 0-24, 24-48 等区间
    """

    def get_labels(self, meta: List[Dict[str, Any]]) -> np.ndarray:
        key = self.config.key
        values = np.array([m.get(key, np.nan) for m in meta])

        bins = self.config.params.get("bins")
        if bins is not None:
            # 使用 np.digitize 进行分箱，标签为区间索引
            labels = np.digitize(values, bins=bins)
            return labels
        return values

    def get_group_name(self, label) -> str:
        bins = self.config.params.get("bins")
        if bins is not None and isinstance(label, (int, np.integer)):
            if 1 <= label < len(bins):
                return f"{bins[label-1]}-{bins[label]}"
            return f">={bins[-1]}"
        return str(label)


class CategoricalGrouper(Grouper):
    """
    离散类别分组器。

    适用场景：
      - 台风：按 storm_id（WP012024, WP022024）
      - 海洋：按 basin_id（NorthAtlantic, WesternPacific）
      - 集合预报：按 ensemble_member（0-50）
    """

    def get_labels(self, meta: List[Dict[str, Any]]) -> np.ndarray:
        key = self.config.key
        return np.array([str(m.get(key, "unknown")) for m in meta])

    def get_group_name(self, label) -> str:
        return str(label)


class SpatialGrouper(Grouper):
    """
    空间维度分组器。

    适用场景：
      - 全球模式：按纬度带（tropical, mid-latitude, polar）
      - 区域模式：按预定义区域掩码（region_mask 文件）
      - 海洋：按深度层（surface, thermocline, deep）

    实现说明：
      - 若配置中包含 region_mask_file，则读取 NetCDF/GeoJSON 掩码文件，
        根据每个样本的 lat/lon 查询所属区域编号。
      - 若配置中包含 lat_bins，则按纬度分箱。
    """

    def get_labels(self, meta: List[Dict[str, Any]]) -> np.ndarray:
        lat_bins = self.config.params.get("lat_bins")
        if lat_bins is not None:
            lats = np.array([m.get("lat", np.nan) for m in meta])
            return np.digitize(lats, lat_bins)

        # TODO: 支持 region_mask_file 的空间查询
        # mask = load_region_mask(self.config.params["region_mask_file"])
        # 对每个样本的 (lat, lon) 查询 mask 值
        return np.array(["global"] * len(meta))

    def get_group_name(self, label) -> str:
        lat_bins = self.config.params.get("lat_bins")
        if lat_bins is not None and isinstance(label, (int, np.integer)):
            if 1 <= label < len(lat_bins):
                return f"{lat_bins[label-1]}°-{lat_bins[label]}°"
            return f">={lat_bins[-1]}°"
        return str(label)


# Grouper 工厂
def build_grouper(config: GrouperConfig) -> Grouper:
    mapping = {
        "temporal": TemporalGrouper,
        "categorical": CategoricalGrouper,
        "spatial": SpatialGrouper,
    }
    cls = mapping.get(config.type)
    if cls is None:
        raise ValueError(f"Unknown grouper type: {config.type}")
    return cls(config)


# ===========================================================================
# 分析器实现
# ===========================================================================

class GroupedAnalyzer:
    """
    分组分析器。

    对每一个配置的分组维度，计算各组内的指标，并输出 DataFrame。
    """

    def __init__(self, output_dir: Path, engine: MetricsEngine):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.engine = engine

    def analyze(self, pred: np.ndarray, target: np.ndarray,
                meta: List[Dict], grouper_config: GrouperConfig,
                baseline: Optional[np.ndarray] = None) -> pd.DataFrame:
        """
        对单个分组维度执行全部分析。

        流程：
          1. 用 Grouper 生成分组标签
          2. 对每组调用 MetricsEngine.compute()
          3. 若启用基线，同时计算改进量
          4. 汇总为 DataFrame 并保存 CSV
        """
        grouper = build_grouper(grouper_config)
        labels = grouper.get_labels(meta)
        unique_labels = sorted(np.unique(labels), key=lambda x: (isinstance(x, str), x))

        records = []
        for label in unique_labels:
            mask = labels == label
            if mask.sum() == 0:
                continue

            group_name = grouper.get_group_name(label)
            metrics = self.engine.compute(pred, target, mask=mask)

            for var_name, m in metrics.items():
                record = {
                    "group_dim": grouper_config.name,
                    "group_label": group_name,
                    "variable": var_name,
                    "n_samples": m.n_samples,
                    "mae": m.mae,
                    "rmse": m.rmse,
                    "bias": m.bias,
                    "corr": m.corr,
                }

                # 基线改进量
                if baseline is not None:
                    delta = self.engine.compute_delta(pred, baseline, target, mask=mask)
                    if var_name in delta:
                        record.update({
                            "mae_baseline": delta[var_name]["mae_baseline"],
                            "mae_delta": delta[var_name]["mae_delta"],
                            "rmse_baseline": delta[var_name]["rmse_baseline"],
                            "rmse_delta": delta[var_name]["rmse_delta"],
                        })

                records.append(record)

        df = pd.DataFrame(records)
        safe_name = grouper_config.name.replace(" ", "_").replace("(", "").replace(")", "")
        df.to_csv(self.output_dir / f"metrics_by_{safe_name}.csv", index=False)
        return df


class OverallAnalyzer:
    """总体分析器：计算全局指标。"""

    def __init__(self, output_dir: Path, engine: MetricsEngine):
        self.output_dir = Path(output_dir)
        self.engine = engine

    def analyze(self, pred: np.ndarray, target: np.ndarray,
                baseline: Optional[np.ndarray] = None) -> Dict[str, MetricsResult]:
        metrics = self.engine.compute(pred, target)

        # 打印
        print("\n" + "=" * 50)
        print("Overall Metrics")
        print("=" * 50)
        for var_name, m in metrics.items():
            print(f"\n  {var_name}:")
            print(f"    MAE:  {m.mae:.4f}")
            print(f"    RMSE: {m.rmse:.4f}")
            print(f"    Bias: {m.bias:.4f}")
            print(f"    Corr: {m.corr:.4f}")
            print(f"    N:    {m.n_samples}")

        # 保存 JSON
        import json
        out = {k: v.to_dict() for k, v in metrics.items()}
        with open(self.output_dir / "overall_metrics.json", "w") as f:
            json.dump(out, f, indent=2)

        # 基线对比
        if baseline is not None:
            delta = self.engine.compute_delta(pred, baseline, target)
            print("\n  Correction Improvement (baseline → corrected):")
            for var_name, d in delta.items():
                print(f"    {var_name}: MAE {d['mae_baseline']:.4f} → {d['mae_corrected']:.4f} "
                      f"(Δ {d['mae_delta']:.4f})")

        return metrics


class SampleAnalyzer:
    """
    单样本/单事件细致分析器。

    对应原框架的 StormAnalyzer，但泛化为任意 "sample_id"。
    适用场景：
      - 单个台风（sample_id = storm SID）
      - 单个浮标时间序列（sample_id = buoy_id）
      - 单个极端天气事件（sample_id = event_id）
      - 单个网格点长期序列（sample_id = grid_point_hash）
    """

    def __init__(self, output_dir: Path, engine: MetricsEngine,
                 id_key: str = "sample_id", time_key: str = "timestamp"):
        self.output_dir = Path(output_dir)
        self.engine = engine
        self.id_key = id_key      # 样本标识字段名，如 "sid", "buoy_id", "event_id"
        self.time_key = time_key  # 时间字段名，用于排序

    def analyze(self, pred: np.ndarray, target: np.ndarray,
                meta: List[Dict], sample_id: str,
                baseline: Optional[np.ndarray] = None) -> Optional[pd.DataFrame]:
        """分析单个样本/事件。"""
        mask = np.array([str(m.get(self.id_key, "")) == sample_id for m in meta])
        if mask.sum() == 0:
            print(f"Warning: sample_id '{sample_id}' not found")
            return None

        sub_pred = pred[mask]
        sub_target = target[mask]
        sub_meta = [meta[i] for i in np.where(mask)[0]]

        # 按时间排序
        timestamps = [pd.to_datetime(m.get(self.time_key, "1970-01-01")) for m in sub_meta]
        sort_idx = np.argsort(timestamps)
        sub_pred = sub_pred[sort_idx]
        sub_target = sub_target[sort_idx]
        sub_meta = [sub_meta[i] for i in sort_idx]
        timestamps = [timestamps[i] for i in sort_idx]

        # 计算该样本的指标
        metrics = self.engine.compute(sub_pred, sub_target)

        # 构建时间序列 DataFrame
        records = []
        for i, ts in enumerate(timestamps):
            rec = {"timestamp": ts}
            for var in self.engine.variables:
                p = self.engine._extract_variable(sub_pred, var.index)
                t = self.engine._extract_variable(sub_target, var.index)
                rec[f"pred_{var.name}"] = p[i]
                rec[f"target_{var.name}"] = t[i]
                rec[f"error_{var.name}"] = p[i] - t[i]
                rec[f"abs_error_{var.name}"] = abs(p[i] - t[i])

                if baseline is not None:
                    sub_baseline = baseline[mask][sort_idx]
                    b = self.engine._extract_variable(sub_baseline, var.index)
                    rec[f"baseline_{var.name}"] = b[i]
                    rec[f"baseline_error_{var.name}"] = b[i] - t[i]

            records.append(rec)

        df = pd.DataFrame(records)
        df.to_csv(self.output_dir / f"sample_{sample_id}_timeseries.csv", index=False)

        # 打印摘要
        print(f"\n{'='*50}")
        print(f"Sample {sample_id} Analysis")
        print(f"{'='*50}")
        print(f"  Samples: {len(sub_pred)}")
        for var_name, m in metrics.items():
            print(f"  {var_name}: MAE={m.mae:.4f}, RMSE={m.rmse:.4f}, Bias={m.bias:.4f}")

        if baseline is not None:
            delta = self.engine.compute_delta(sub_pred, baseline[mask][sort_idx], sub_target)
            for var_name, d in delta.items():
                print(f"  {var_name} improvement: MAE {d['mae_baseline']:.4f} → {d['mae_corrected']:.4f}")

        return df


def find_top_samples(meta: List[Dict], id_key: str, n: int = 5) -> List[Tuple[str, int]]:
    """找出样本数量最多的 N 个样本ID。"""
    counts = {}
    for m in meta:
        sid = str(m.get(id_key, "unknown"))
        counts[sid] = counts.get(sid, 0) + 1
    return sorted(counts.items(), key=lambda x: x[1], reverse=True)[:n]
