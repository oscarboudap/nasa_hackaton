from __future__ import annotations
import json, os
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_recall_curve, auc,
    roc_curve, confusion_matrix
)
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

def compute_metrics(y_true, y_score, thr=0.5):
    y_true = np.asarray(y_true); y_score = np.asarray(y_score)
    y_pred = (y_score >= thr).astype(int)
    acc = (y_pred == y_true).mean()
    auc_roc = roc_auc_score(y_true, y_score)
    p, r, _ = precision_recall_curve(y_true, y_score)
    pr_auc = auc(r, p)
    f1 = f1_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"acc":acc,"auc":auc_roc,"pr_auc":pr_auc,"f1":f1,"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}

def best_threshold_f1(y_true, y_score):
    p, r, thr = precision_recall_curve(y_true, y_score)
    thr = np.append(thr, 1.0)
    f1 = 2*(p*r)/(p+r+1e-12)
    i = np.nanargmax(f1)
    return float(thr[i]), float(f1[i])

def save_curves(y_true, y_score, outdir: str):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure(); plt.plot(fpr,tpr); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC")
    plt.grid(True); plt.savefig(os.path.join(outdir,"roc.png"), dpi=160); plt.close()
    # PR
    p, r, _ = precision_recall_curve(y_true, y_score)
    plt.figure(); plt.plot(r,p); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR")
    plt.grid(True); plt.savefig(os.path.join(outdir,"pr.png"), dpi=160); plt.close()
    # Calibración
    prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=10, strategy="quantile")
    plt.figure(); plt.plot(prob_pred, prob_true, marker="o"); plt.plot([0,1],[0,1],"--")
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Calibration")
    plt.grid(True); plt.savefig(os.path.join(outdir,"calibration.png"), dpi=160); plt.close()

def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path,"w") as f: json.dump(obj, f, indent=2)
