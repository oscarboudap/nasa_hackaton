import argparse, yaml, torch, numpy as np, os
from torch.utils.data import DataLoader
from .model import HybridBLSXfmr
from .dataset import TransitDataset
from src.common.metrics import compute_metrics, best_threshold_f1, save_curves, dump_json

def train(cfg_path, train_csv, val_csv):
    cfg = yaml.safe_load(open(cfg_path)) or {}
    mcfg = cfg.get("model", {"d_model":128,"nhead":4,"nlayers":4,"d_ff":512,"dropout":0.1})
    tcfg = cfg.get("train", {"batch_size":64,"lr":3e-4,"max_epochs":20,"seed":42})
    torch.manual_seed(tcfg["seed"]); np.random.seed(tcfg["seed"])

    model = HybridBLSXfmr(**mcfg)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"])
    dl_tr = DataLoader(TransitDataset(train_csv), batch_size=tcfg["batch_size"], shuffle=True)
    dl_va = DataLoader(TransitDataset(val_csv), batch_size=tcfg["batch_size"])

    best=-1.0
    for ep in range(tcfg["max_epochs"]):
        model.train()
        for seq, feats, y in dl_tr:
            p,_ = model(seq,feats)
            loss = torch.nn.functional.binary_cross_entropy(p.view(-1), y.view(-1))
            opt.zero_grad(); loss.backward(); opt.step()

        model.eval(); yt, ys = [], []
        with torch.no_grad():
            for seq,feats,y in dl_va:
                p,_ = model(seq,feats)
                yt += y.view(-1).tolist()
                ys += p.view(-1).tolist()
        mets = compute_metrics(yt, ys, 0.5)
        print(f"epoch {ep} | acc={mets['acc']:.3f} auc={mets['auc']:.3f} prAUC={mets['pr_auc']:.3f} f1={mets['f1']:.3f}")
        if mets["auc"] > best:
            best = mets["auc"]
            torch.save({"state_dict":model.state_dict(),"cfg":mcfg}, "transit_pro.pt")
            # Artefactos
            outdir = "data/processed/metrics"
            save_curves(yt, ys, outdir)
            thr, f1b = best_threshold_f1(yt, ys)
            dump_json({"val_metrics":mets,"best_thr_f1":thr,"best_f1":f1b}, os.path.join(outdir,"report.json"))
            # Graba thresholds.yaml
            yaml.safe_dump({"thresholds":{"p_planet": float(thr)}}, open("configs/thresholds.yaml","w"))

if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/model_transit.yaml")
    ap.add_argument("--train_csv", default="data/processed/transit_train.csv")
    ap.add_argument("--val_csv", default="data/processed/transit_val.csv")
    a = ap.parse_args(); train(a.cfg, a.train_csv, a.val_csv)
