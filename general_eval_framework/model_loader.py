"""
通用模型/数据加载接口。

核心抽象：AbstractModelLoader 定义了框架需要的加载契约，
具体任务的模型加载逻辑由用户实现子类完成。

这样框架本身不耦合任何特定模型架构（如 TyphoonIntensityCorrectionModelHistory），
也不耦合特定数据格式（如 NetCDF、Zarr、TFRecord）。
"""

import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any
from pathlib import Path


class AbstractModelLoader(ABC):
    """
    模型加载器抽象基类。

    用户必须实现两个方法：
      1. load_model:  从 checkpoint/config 恢复模型并置于 eval 模式
      2. load_dataset: 构建 Dataset 和 DataLoader

    对于非 PyTorch 框架（如 JAX、TensorFlow），用户同样实现此接口，
    只需在返回类型上保持一致（模型对象可为用户自定义类型）。
    """

    @abstractmethod
    def load_model(self, config: Dict[str, Any], device: Any) -> Any:
        """
        加载模型。

        Args:
            config: 模型相关配置，通常包含 checkpoint_path, model_args 等
            device: 计算设备（PyTorch 中为 torch.device，其他框架可为字符串如 "gpu:0"）

        Returns:
            model: 已加载权重的模型对象，需支持 __call__ / forward 进行推理
        """
        pass

    @abstractmethod
    def load_dataset(self, config: Dict[str, Any]) -> Tuple[Dataset, DataLoader]:
        """
        加载数据集。

        Args:
            config: 数据相关配置，通常包含 data_path, split, batch_size 等

        Returns:
            (dataset, dataloader): dataset 需支持反标准化/后处理（如有），
                                   dataloader 用于批量推理
        """
        pass


# ===========================================================================
# PyTorch 参考实现（与现有台风框架对应）
# ===========================================================================

class TorchModelLoader(AbstractModelLoader):
    """
    PyTorch 模型加载器的参考实现。

    设计要点：
      - 通过 config["model_class"] 动态定位模型类，避免硬编码 import
      - 通过 config["dataset_class"] 动态定位数据集类
      - 支持自动处理 state_dict 的 key 前缀（如 Lightning 的 "model." 前缀）
      - dataset 需暴露 denormalize_target 方法（如有标准化）
    """

    def load_model(self, config: Dict[str, Any], device: torch.device) -> torch.nn.Module:
        checkpoint_path = config["checkpoint"]
        model_args = config.get("model_args", {})
        data_args = config.get("data_args", {})

        # 动态导入模型类
        # 例如: config["model_module"] = "my_project.models"
        #       config["model_class"] = "MyCorrectionModel"
        module_path = config.get("model_module", "")
        class_name = config["model_class"]

        if module_path:
            import importlib
            mod = importlib.import_module(module_path)
            ModelClass = getattr(mod, class_name)
        else:
            # 若在同一包内，可直接引用
            ModelClass = globals()[class_name]

        model = ModelClass(model_args=model_args, data_args=data_args)

        # 加载权重
        checkpoint = torch.load(checkpoint_path, map_location=device)
        state_dict = checkpoint.get("state_dict", checkpoint)

        # 处理 Lightning 等框架的 key 前缀（如 "model.encoder.weight" -> "encoder.weight"）
        if config.get("strip_prefix"):
            prefix = config["strip_prefix"]
            state_dict = {k.replace(prefix, ""): v for k, v in state_dict.items()}

        model.load_state_dict(state_dict, strict=config.get("strict_load", False))
        model = model.to(device)
        model.eval()
        return model

    def load_dataset(self, config: Dict[str, Any]) -> Tuple[Dataset, DataLoader]:
        data_path = config["data_path"]
        split = config.get("split", "test")
        batch_size = config.get("batch_size", 32)
        num_workers = config.get("num_workers", 4)

        # 动态导入数据集类
        module_path = config.get("dataset_module", "")
        class_name = config["dataset_class"]

        if module_path:
            import importlib
            mod = importlib.import_module(module_path)
            DatasetClass = getattr(mod, class_name)
        else:
            DatasetClass = globals()[class_name]

        dataset = DatasetClass(data_path=data_path, split=split)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        return dataset, dataloader


# ===========================================================================
# 模型加载器工厂
# ===========================================================================

def build_model_loader(config: Dict[str, Any]) -> AbstractModelLoader:
    """
    根据配置构建对应的模型加载器。

    扩展方式：在 _LOADER_REGISTRY 中注册新的加载器类型（如 "tensorflow", "jax"）。
    """
    _LOADER_REGISTRY = {
        "torch": TorchModelLoader,
        # "tensorflow": TensorFlowModelLoader,
        # "jax": JAXModelLoader,
    }

    framework = config.get("framework", "torch")
    loader_cls = _LOADER_REGISTRY.get(framework)
    if loader_cls is None:
        raise ValueError(f"Unsupported framework: {framework}")
    return loader_cls()
