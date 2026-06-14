import torch
import torch.nn as nn
import torch.special as special
import xarray as xr
from pathlib import Path
import numpy as np

from chaosbench import config


def get_adjusting_weights():
    latitudes = torch.arange(90, -91.5, -1.5)
    latitudes_rad = torch.deg2rad(latitudes)
    weights = torch.cos(latitudes_rad)

    return weights[None, :, None].to(config.device)

class RMSE(nn.Module):
    """
    Compute root mean squared error (RMSE)
    """

    def __init__(self,
                 lat_adjusted=True):

        super(RMSE, self).__init__()

        self.lat_adjusted = lat_adjusted
        self.weights = get_adjusting_weights() if lat_adjusted else None

    def forward(self, predictions, targets):

        # Calculate the squared differences between predictions and targets
        squared_diff = (predictions - targets) ** 2

        # Adjust by latitude
        if self.lat_adjusted:
            squared_diff = self.weights.size(1) * (self.weights / torch.sum(self.weights)) * squared_diff

        # Calculate the mean squared error
        mean_squared_error = torch.nanmean(squared_diff)

        # Take the square root to get the RMSE
        rmse = torch.sqrt(mean_squared_error)

        return rmse


class MSE(nn.Module):
    """
    Compute mean squared error (MSE)
    """

    def __init__(self):

        super(MSE, self).__init__()

    def forward(self, predictions, targets):

        # Calculate the squared differences between predictions and targets
        squared_diff = (predictions - targets) ** 2

        # Calculate the mean squared error
        mean_squared_error = torch.nanmean(squared_diff)

        return mean_squared_error


class MAE(nn.Module):
    """Compute mean absolute error
    """

    def __init__(self,
                 lat_adjusted=False):

        super(MAE, self).__init__()

        self.lat_adjusted = lat_adjusted
        self.weights = get_adjusting_weights() if lat_adjusted else None

    def forward(self, predictions, targets):


        nan_mask = ~torch.isnan(targets)
        if not nan_mask.any():
            # 没有有效值时返回NaN或0
            return torch.tensor(float('nan'), device=predictions.device, requires_grad=True)

        valid_predictions = predictions[nan_mask]
        valid_targets = targets[nan_mask]

        absolute_diff = torch.abs(valid_predictions - valid_targets)

        if self.lat_adjusted and self.weights is not None:
            valid_weights = self.weights[nan_mask]
            weighted_diff = absolute_diff * valid_weights
            mean_absolute_error = torch.sum(weighted_diff) / torch.sum(valid_weights)
        else:
            mean_absolute_error = torch.mean(absolute_diff)

        return mean_absolute_error

