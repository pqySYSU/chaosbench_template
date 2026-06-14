"""
通用评估框架主入口。

用法：
    python general_eval_framework/evaluate.py --config eval_config.yaml

本脚本负责：
  1. 解析命令行参数
  2. 加载 YAML 配置为 EvalConfig
  3. 通过 AbstractModelLoader 加载模型和数据
  4. 创建 GeneralEvaluator 并执行完整评估流程
"""

import argparse
import sys
from pathlib import Path

# 将父目录加入路径，以便 import 框架模块
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import EvalConfig
from evaluator import GeneralEvaluator
from model_loader import build_model_loader


def main():
    parser = argparse.ArgumentParser(
        description="General Evaluation Framework for AI4Atmosphere & AI4Ocean"
    )
    parser.add_argument("--config", type=str, required=True,
                        help="Path to evaluation config YAML file")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Override output directory from config")
    args = parser.parse_args()

    # 1. 加载配置
    config = EvalConfig.from_yaml(args.config)
    if args.output_dir:
        config.output_dir = args.output_dir

    # 2. 构建模型加载器
    loader = build_model_loader(config.model)

    # 3. 加载数据
    print("Loading dataset...")
    dataset, dataloader = loader.load_dataset(config.dataset)

    # 4. 加载模型
    print("Loading model...")
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = loader.load_model(config.model, device)

    # 5. 创建评估器并运行
    evaluator = GeneralEvaluator(
        model=model,
        dataloader=dataloader,
        dataset=dataset,
        device=device,
        config=config,
    )
    evaluator.run()


if __name__ == "__main__":
    main()
