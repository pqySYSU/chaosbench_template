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
        name = model_args['model_name'],
        save_dir=log_dir,
        offline=True,
        id=wandb_id,
        resume="allow" if wandb_id else None
        )

    checkpoint_callback = ModelCheckpoint(monitor='val_loss', mode='min', save_top_k=3)

    early_stopping = EarlyStopping(monitor = 'val_loss',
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

    keys_to_exclude = []
    if args.resume_from_checkpoint:
        checkpoint = torch.load(args.resume_from_checkpoint)
        state_dict = checkpoint['state_dict']

        # 过滤 state_dict，排除指定的键
        filtered_state_dict = {}
        for k, v in state_dict.items():
            if k not in keys_to_exclude:
                filtered_state_dict[k] = v

        if args.compile_model and hasattr(mymodel, '_orig_mod'):
            # 如果是编译过的模型，将state_dict加载到其内部的原始模块上
            target_model = mymodel._orig_mod
            print("Loading checkpoint into mymodel._orig_mod (due to torch.compile).")
        else:
            # 否则，直接加载到模型本身
            target_model = mymodel
            print("Loading checkpoint into mymodel.")

        missing_keys, unexpected_keys = target_model.load_state_dict(filtered_state_dict, strict=False)
        print("###############################################################")
        if missing_keys:
            print(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            print(f"Unexpected keys: {unexpected_keys}")
        print("###############################################################")
        trainer.fit(mymodel)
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



