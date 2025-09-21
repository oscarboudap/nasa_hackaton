import os, yaml
import numpy as np
import torch
from .model import HybridBLSXfmr, TimeSeriesTransformer

_model = None
_cfg = {}
_thr = 0.5
_mode = None  # "pro" (HybridBLSXfmr) o "mvp" (TimeSeriesTransformer)

def _load_threshold():
    global _thr
    p = "configs/thresholds.yaml"
    if os.path.exists(p):
        y = yaml.safe_load(open(p)) or {}
        _thr = float(y.get("thresholds", {}).get("p_planet", 0.5))

def _load_model():
    """Carga el modelo PRO si existe transit_pro.pt; si no, usa el MVP transit_mvp.pt."""
    global _model, _cfg, _mode
    if _model is not None:
        return _model, _cfg, _thr, _mode
    _load_threshold()
    # Preferimos PRO
    if os.path.exists("transit_pro.pt"):
        ckpt = torch.load("transit_pro.pt", map_location="cpu")
        try:
            m = HybridBLSXfmr(**ckpt.get("cfg", {}))
            m.load_state_dict(ckpt["state_dict"]); m.eval()
            _model, _cfg, _mode = m, ckpt.get("cfg", {}), "pro"
            return _model, _cfg, _thr, _mode
        except Exception:
            pass
    # Fallback MVP
    if os.path.exists("transit_mvp.pt"):
        m = TimeSeriesTransformer()
        m.load_state_dict(torch.load("transit_mvp.pt", map_location="cpu"))
        m.eval()
        _model, _cfg, _mode = m, {}, "mvp"
        return _model, _cfg, _thr, _mode
    raise RuntimeError("No model weights found (transit_pro.pt or transit_mvp.pt)")

def predict_one(ydt, bls):
    """
    ydt: lista/array (curva detrendida)
    bls: dict con keys ["period","depth","sde"] (necesario en modo PRO)
    """
    m, _, _, mode = _load_model()
    x = torch.tensor(np.asarray(ydt), dtype=torch.float32).view(1, -1, 1)
    if mode == "pro":
        feats = torch.tensor([bls["period"], bls["depth"], bls["sde"]], dtype=torch.float32).view(1, -1)
        with torch.no_grad():
            p, th = m(x, feats)
        return float(p.item()), [float(v) for v in th.view(-1)]
    else:
        with torch.no_grad():
            p, th = m(x)
        return float(p.item()), [float(v) for v in th.view(-1)]

def predict_batch(items):
    """
    items: lista de dicts: {"ydt":[...], "bls":{"period":..,"depth":..,"sde":..}, "id": "..."}
    Devuelve (ps, thetas) donde ps es lista de probabilidades y thetas lista de vectores.
    """
    m, _, _, mode = _load_model()
    xs = []
    feats = []
    for it in items:
        ydt = np.asarray(it["ydt"], dtype=np.float32).reshape(-1, 1)
        xs.append(ydt)
        if mode == "pro":
            feats.append([it["bls"]["period"], it["bls"]["depth"], it["bls"]["sde"]])

    # Padding a la misma longitud
    maxL = max(x.shape[0] for x in xs)
    X = np.zeros((len(xs), maxL, 1), dtype=np.float32)
    for i, x in enumerate(xs):
        X[i, : x.shape[0], :] = x
    X = torch.tensor(X)

    if mode == "pro":
        F = torch.tensor(np.asarray(feats, dtype=np.float32))
        with torch.no_grad():
            P, T = m(X, F)
        return [float(v) for v in P.view(-1)], T.numpy().tolist()
    else:
        with torch.no_grad():
            P, T = m(X)
        return [float(v) for v in P.view(-1)], T.numpy().tolist()

def export_onnx(path="transit_pro.onnx"):
    """Exporta SOLO si está cargado el modelo PRO."""
    m, _, _, mode = _load_model()
    if mode != "pro":
        raise RuntimeError("ONNX export only available for PRO model.")
    dummy_seq = torch.randn(1, 512, 1)
    dummy_feats = torch.randn(1, 3)
    torch.onnx.export(
        m, (dummy_seq, dummy_feats), path,
        input_names=["seq", "bls_feats"],
        output_names=["p", "theta"],
        opset_version=17,
        dynamic_axes={"seq": {1: "T"}, "p": {0: "N"}, "theta": {0: "N"}}
    )
    return path
