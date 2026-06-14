import os
import torch
torch.autograd.set_detect_anomaly(True)
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts
import lightning.pytorch as pl
import yaml
import torch.nn.functional as F

from chaosbench import dataset, config, criterion

class Model(pl.LightningModule):

    def __init__(
        self,
        model_args,
        data_args,
    ):

        super(Model, self).__init__()
        self.save_hyperparameters()

        self.model_args = model_args
        self.data_args = data_args

        if any(x in self.model_args['model_name'] for x in [
            'convir',
        ]):
            self.model = None

        self.loss = self.init_loss_fn()

    def init_loss_fn(self):
        # loss = criterion.MSE()
        loss = criterion.MAE(lat_adjusted=False)
        return loss
    
    def check_and_clean_tensor(self, tensor, fill_value=0.0):
        return torch.nan_to_num(tensor, nan=fill_value, posinf=1e6, neginf=-1e6)

    def forward(self, x):
        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss(y_hat, y)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss(y_hat, y)
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def configure_optimizers(self):

        params = [
            {'params': self.model.parameters()},
        ]

        optimizer = torch.optim.AdamW(
            params = params,
            lr=self.model_args['learning_rate'],
            betas=(0.9, 0.999),
            eps = 1e-5,
            weight_decay=0.01
            )
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=self.model_args.get('t_0', 1000),
            T_mult=self.model_args.get('t_mult', 2),
            eta_min=self.model_args['learning_rate'] / 10
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',
            }
        }

    def setup(self, stage=None):
        """
        设置数据集，根据stage参数决定加载哪些数据集
        Args:
            stage: 'fit', 'validate', 'test', 'predict' 或 None
        """
        if stage in (None, 'fit'):
            self.train_dataset = dataset.TyphoonDataset(self.data_args, split='train')
            self.val_dataset = dataset.TyphoonDataset(self.data_args, split='val')
        if stage in (None, 'test'):
            self.test_dataset = dataset.TyphoonDataset(self.data_args, split='test')

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.data_args['batch_size'],
            shuffle=True,
            num_workers=self.data_args.get('num_workers', 4),
            persistent_workers=self.data_args.get('persistent_workers', False),
            pin_memory=self.data_args.get('pin_memory', True),
            prefetch_factor = self.data_args.get('prefetch_factor', 2),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.data_args['batch_size'],
            shuffle=False,
            num_workers=self.data_args.get('num_workers', 4),
            persistent_workers=self.data_args.get('persistent_workers', False),
            pin_memory=self.data_args.get('pin_memory', True),
            prefetch_factor = self.data_args.get('prefetch_factor', 2),
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.data_args['batch_size'],
            shuffle=False,
            num_workers=self.data_args.get('num_workers', 4),
            persistent_workers=self.data_args.get('persistent_workers', False),
            pin_memory=self.data_args.get('pin_memory', True),
            prefetch_factor = self.data_args.get('prefetch_factor', 2),
        )