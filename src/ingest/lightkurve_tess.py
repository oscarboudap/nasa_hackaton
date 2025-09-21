import lightkurve as lk, numpy as np, pandas as pd
from pathlib import Path
def download_tess_csv(tic_id: str, out_csv: str):
    sr = lk.search_lightcurve(tic_id, mission="TESS").download_all()
    if sr is None or len(sr)==0: raise RuntimeError("No TESS data")
    lc = sr.stitch().remove_nans().flatten(window_length=401)
    t = lc.time.value; y = lc.flux.value
    yerr = lc.flux_err.value if lc.flux_err is not None else np.full_like(y, y.std()/20)
    df = pd.DataFrame({"t":[ " ".join(f"{v:.6f}" for v in t) ],
                       "y":[ " ".join(f"{v:.6f}" for v in y) ],
                       "yerr":[ " ".join(f"{v:.6f}" for v in yerr) ],
                       "id":[ tic_id ], "label":[ 0 ]})
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return out_csv
