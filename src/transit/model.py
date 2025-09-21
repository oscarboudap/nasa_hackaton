import torch
import torch.nn as nn

# ====== MVP (para cargar transit_mvp.pt) ======
class TimeSeriesTransformer(nn.Module):
    """
    Arquitectura del MVP original usada para exportar transit_mvp.pt
    """
    def __init__(self, d_in=1, d_model=128, nhead=4, nlayers=4, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(d_in, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4*d_model,
            dropout=dropout, batch_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.head_cls = nn.Sequential(nn.Linear(d_model, 128), nn.ReLU(), nn.Linear(128, 1))
        self.head_reg = nn.Sequential(nn.Linear(d_model, 256), nn.ReLU(), nn.Linear(256, 6))

    def forward(self, x, mask=None):
        z = self.enc(self.embed(x), src_key_padding_mask=mask)
        z = z.mean(1)
        p = torch.sigmoid(self.head_cls(z))
        theta = self.head_reg(z)  # [Rp/R*, P, t0, e, omega, a/R*] (placeholders)
        return p, theta

# ====== PRO (BLS + Transformer fusion) ======
class HybridBLSXfmr(nn.Module):
    """
    Modelo PRO que fusiona secuencia (Transformer) + features BLS [period, depth, sde]
    """
    def __init__(self, d_model=128, nhead=4, nlayers=4, d_ff=512, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(1, d_model)
        enc = nn.TransformerEncoderLayer(d_model, nhead, d_ff, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, nlayers)
        self.fuse = nn.Linear(d_model + 3, d_model)
        self.cls = nn.Sequential(nn.Linear(d_model, 128), nn.ReLU(), nn.Linear(128, 1))
        self.reg = nn.Sequential(nn.Linear(d_model, 256), nn.ReLU(), nn.Linear(256, 4))  # rp/rs, a/rs, b, t0_off

    def forward(self, seq, bls_feats):
        z = self.enc(self.embed(seq)).mean(1)
        z = torch.relu(self.fuse(torch.cat([z, bls_feats], dim=1)))
        p = torch.sigmoid(self.cls(z))
        theta = self.reg(z)
        return p, theta
