from pathlib import Path
import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ABS_PATH = Path(__file__).resolve().parent.parent