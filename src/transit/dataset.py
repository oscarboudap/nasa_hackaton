from torch.utils.data import Dataset
import torch, pandas as pd, numpy as np
from src.common.features import detrend
from src.common.bls import bls_search

class TransitDataset(Dataset):
    def __init__(self, csv_path): self.df = pd.read_csv(csv_path)
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        t = np.fromstring(r.t, sep=' '); y = np.fromstring(r.y, sep=' ')
        ydt,_ = detrend(t,y)
        bls = bls_search(t, ydt)
        feats = [bls["period"], bls["depth"], bls["sde"]]
        x = torch.tensor(ydt, dtype=torch.float32).view(-1,1)
        f = torch.tensor(feats, dtype=torch.float32)
        ylab = torch.tensor(r.label, dtype=torch.float32).view(1)
        return x, f, ylab
