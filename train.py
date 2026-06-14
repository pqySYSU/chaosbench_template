import os
import argparse
from pathlib import Path
import yaml
import torch
import lightning.pytorch as pl
from lightning.pytorch import loggers as pl_loggers
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint, StochasticWeightAveraging, Callback
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.strategies.ddp import DDPStrategy

# 确保 torch.compile 可用，需要 PyTorch 2.0 及以上版本
if not hasattr(torch, 'compile'):
    print("Warning: torch.compile is not available. Please upgrade PyTorch to version 2.0 or higher for acceleration.")

pl.seed_everything(42)

from chaosbench.models import model

# 优化加速
torch.set_float32_matmul_precision('high')


def main(args):
    """
    Training script given .yaml config
    Example usage:
    1) python train.py --config_filepath H:/chaosbench/ChaosBench_air_quality/chaosbench/configs/convir.yaml
    """
    # Retrieve hyperparameters
    # with open(args.config_filepath, 'r') as config_filepath:
    #     hyperparams = yaml.load(config_filepath, Loader=yaml.FullLoader)

    with open(args.config_filepath, 'r', encoding='utf-8') as f:
        hyperparams = yaml.load(f, Loader=yaml.FullLoader)

    model_args = hyperparams['model_args']
    data_args = hyperparams['data_args']

    # Initialize model
    if any(x in model_args['model_name'] for x in [
        'convir',
    ]):
        mymodel = model.AirQualityModel(model_args=model_args, data_args=data_args)


    if args.compile_model and hasattr(torch, 'compile'):
        print("Compiling model with torch.compile...")
        # 默认模式是 'default'，通常是一个很好的起点。
        # 你也可以尝试 'reduce-overhead' 或 'max-autotune' 以获得更多性能，但可能需要更长的编译时间。
        mymodel = torch.compile(mymodel, mode="default")
        print("Model compilation complete.")

    # mymodel.setup()

    log_dir = Path('logs') / model_args['model_name']
    os.makedirs(log_dir, exist_ok=True)

    wandb_id = None
    resume_from_checkpoint = None

    if args.wandb_id:
        wandb_id = args.wandb_id
        print(f"将继续使用wandb run ID: {wandb_id}")

    if args.resume_from_checkpoint:
        resume_from_checkpoint = args.resume_from_checkpoint
        print(f"将从检查点 {resume_from_checkpoint} 恢复训练")


    wandb_logger = WandbLogger(
        project="PROJECT_NAME",
        name = model_args['model_name'],
        save_dir=log_dir,
        offline=True,
        id=wandb_id,
        resume="allow" if wandb_id else None,
        tags = ["TAG1", "TAG2"]
        )

    wandb_logger.experiment.config.update({
        'model_args': model_args,
        'data_args': data_args,
        'git_commit': os.popen('git rev-parse --short HEAD').read().strip(),
    })

    # 一般来说monitor_metric使用的是val_loss
    monitor_metric = "val_loss"

    checkpoint_callback = ModelCheckpoint(
        monitor=monitor_metric,
        mode='min',
        save_top_k=3,
        filename='{epoch:03d}-{' + monitor_metric + ':.4f}'
    )

    early_stopping = EarlyStopping(monitor = monitor_metric,
                patience=32,
                mode = 'min',
                strict=True)

    lr_monitor = LearningRateMonitor(logging_interval='step')

    callbacks = [checkpoint_callback, early_stopping, lr_monitor]

    trainer = pl.Trainer(
        devices=-1,
        accelerator='gpu',
        # strategy="auto",
        strategy=DDPStrategy(find_unused_parameters=True),
        precision="bf16-mixed",
        # precision="32",
        max_epochs=model_args['epochs'],
        logger=wandb_logger,
        check_val_every_n_epoch=1,
        sync_batchnorm= True,
        callbacks=callbacks,
        gradient_clip_val = 1.0,
        gradient_clip_algorithm="value",
        detect_anomaly = False,

        # limit_test_batches=data_args["limit_test_batches"],

    )

    if args.resume_from_checkpoint:
        # 使用 Lightning 原生方式恢复训练，自动加载模型权重、优化器状态、
        # 学习率调度器状态和训练进度（epoch / global_step）
        print(f"Resuming training from checkpoint: {args.resume_from_checkpoint}")
        trainer.fit(mymodel, ckpt_path=args.resume_from_checkpoint)
    else:
        trainer.fit(mymodel)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_filepath', help='Provide the filepath string to the model config...')
    parser.add_argument('--resume_from_checkpoint', default=None, help='Path to checkpoint for resuming training')
    parser.add_argument('--wandb_id', default=None, help='Wandb run ID to continue logging to the same run')
    parser.add_argument('--compile_model', action='store_true',
                        help='Use torch.compile to accelerate model training (requires PyTorch 2.0+).')

    args = parser.parse_args()
    main(args)



