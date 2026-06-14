import os
import numpy as np
import pandas as pd
import xarray as xr
import torch
from torch.utils.data import Dataset


class TyphoonDataset(Dataset):
    def __init__(
        self,
        data_dir
    ):
        self.data_dir = data_dir

    def load_data(self):
        # Load the data from the directory
        # This is a placeholder implementation, you should replace it with actual data loading logic
        self.data = None

    def __len__(self):
        return None
    
    def __getitem__(self, idx):
        return None