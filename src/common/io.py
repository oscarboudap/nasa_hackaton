import pandas as pd
from pathlib import Path


# Minimal: expect pre-downloaded CSV with columns [id, t, y, yerr, label]
# Ingest helpers can be extended to query NASA Archive programmatically.


def split_and_save(df: pd.DataFrame, out_dir: str, val_frac: float = 0.2, seed: int = 42):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    g = df.sample(frac=1.0, random_state=seed)
    n_val = int(len(g) * val_frac)
    g.iloc[:-n_val].to_csv(out / "transit_train.csv", index=False)
    g.iloc[-n_val:].to_csv(out / "transit_val.csv", index=False)