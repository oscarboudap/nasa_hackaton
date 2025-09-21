import numpy as np, pandas as pd
from pathlib import Path
rng = np.random.default_rng(42)
N, T, p_pos = 1200, 512, 0.5

def gen_curve(has_transit: bool):
    t = np.linspace(0, 27, T)
    y = 1.0 + rng.normal(0, 0.0015, T)
    yerr = np.full(T, 0.0015)
    if has_transit:
        depth = rng.uniform(0.003, 0.02)
        period = rng.uniform(1.5, 10.0)
        t0 = rng.uniform(0, period)
        in_tr = np.abs(((t - t0 + period/2) % period) - period/2) < 0.15
        y[in_tr] -= depth
        label = 1
    else:
        label = 0
    return t, y, yerr, label

rows=[]
for i in range(N):
    has = rng.random() < p_pos
    t,y,ye,lab = gen_curve(has)
    rows.append({
        "id": f"SYN-{i:05d}",
        "t": " ".join(f"{v:.6f}" for v in t),
        "y": " ".join(f"{v:.6f}" for v in y),
        "yerr": " ".join(f"{v:.6f}" for v in ye),
        "label": lab
    })

df = pd.DataFrame(rows)
Path("data/processed").mkdir(parents=True, exist_ok=True)
df = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
n_val = int(len(df)*0.2)
df.iloc[:-n_val].to_csv("data/processed/transit_train.csv", index=False)
df.iloc[-n_val:].to_csv("data/processed/transit_val.csv", index=False)
print("OK → data/processed/transit_train.csv & transit_val.csv")
