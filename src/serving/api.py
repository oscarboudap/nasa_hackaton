from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Form
from src.serving.schemas import TransitReq
from src.common.features import detrend, fold_phase
from src.common.bls import bls_search
from src.common.fit_transit import fit_batman
from src.transit.infer import predict_one, predict_batch, export_onnx, _load_model
import numpy as np, json, os
import pandas as pd, io, numpy as np, requests
from fastapi.middleware.cors import CORSMiddleware
from fastapi import UploadFile, File, Form
import pandas as pd, io, json, numpy as np, math, os, yaml
from src.common.features import detrend, fold_phase
from src.common.bls import bls_search
from src.common.fit_transit import fit_batman
from src.transit.infer import predict_one

app = FastAPI(title="Exoplanet AI — Pro API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "*"  # si prefieres abrirlo del todo durante el hackathon
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/") 
def root(): return {"ok": True, "use": ["GET /info","GET /ingest/tess?tic=ID","POST /infer/transit"]}

@app.get("/info")
def info():
    _, cfg, thr = _load_model()
    return {"model":"HybridBLSXfmr","cfg":cfg,"threshold":thr, "onnx_exists": os.path.exists("transit_pro.onnx")}

@app.get("/ingest/tess")
def ingest_tess(tic: str = Query(..., description="e.g., TIC 307210830")):
    # descarga rápida y devuelve series; no guarda a disco
    import lightkurve as lk, numpy as np
    sr = lk.search_lightcurve(tic, mission="TESS").download_all()
    if sr is None or len(sr)==0: raise HTTPException(404,"No TESS data for that TIC")
    lc = sr.stitch().remove_nans().flatten(window_length=401)
    t = lc.time.value; y = lc.flux.value
    return {"id": tic, "t": t.tolist(), "y": y.tolist()}

@app.post("/infer/transit")
def infer_transit(req: TransitReq):
    t = np.asarray(req.t, float); y = np.asarray(req.y, float)
    if t.size != y.size: raise HTTPException(400, "t and y length mismatch")
    ydt,_ = detrend(t, y)
    bls = bls_search(t, ydt)
    p_planet, theta = predict_one(ydt, bls)
    init = {"P": bls["period"], "t0": bls["t0"], "rp_rs": 0.05, "a_rs": 15.0, "inc_deg": 89.0}
    params, model = fit_batman(t, ydt, init)
    phase, order = fold_phase(t, bls["period"], bls["t0"])
    return {
        "candidate_id": (req.meta or {}).get("id","demo"),
        "p_planet": p_planet,
        "bls": bls,
        "fit": {"rp_rs": float(params.rp), "a_rs": float(params.a), "inc_deg": float(params.inc)},
        "plot": {"phase": phase.tolist(), "folded": ydt[order].tolist(), "model_folded": model[order].tolist()},
        "provenance": {"model":"HybridBLSXfmr-v1","methods":["BLS","Transformer","BATMAN"]}
    }

@app.post("/infer/transit/batch")
def infer_batch(payload: dict):
    # payload: { items: [ {t:[], y:[], id:"..."}, ... ] }
    items = payload.get("items", [])
    if not items: raise HTTPException(400, "items empty")
    batch=[]
    for it in items:
        t = np.asarray(it["t"], float); y = np.asarray(it["y"], float)
        ydt,_ = detrend(t, y); bls = bls_search(t, ydt)
        batch.append({"ydt": ydt.tolist(), "bls": bls, "id": it.get("id","")})
    ps, thetas = predict_batch(batch)
    out=[]
    for i,(p,th) in enumerate(zip(ps, thetas)):
        out.append({"id": batch[i]["id"], "p_planet": p, "bls": batch[i]["bls"], "theta": th})
    return {"results": out}

@app.get("/metrics/report")
def metrics_report():
    path = "data/processed/metrics/report.json"
    if not os.path.exists(path): raise HTTPException(404, "No report.json yet")
    return json.load(open(path))

@app.post("/export/onnx")
def do_export_onnx():
    path = export_onnx()
    return {"onnx": path}

@app.get("/system/by-name")
def system_by_name(name: str = Query(..., description="e.g., Kepler-10")):
    """
    Enriquecemos desde NASA Exoplanet Archive si conocemos el sistema.
    """
    star, planets = fetch_and_assemble_from_archive(name)  # <- implementa abajo
    return build_scene_from_params({"star":star, "planets":planets})


# ---------- helpers físicos mínimos ----------
R_SUN = 6.957e8
R_EARTH = 6.371e6
AU = 1.495978707e11
SIGMA = 5.670374419e-8

def star_color_from_teff(teff):
    # Blackbody -> aproximación rápida a RGB [0..1]
    # (lookup simplificado: rojo~3000K, blanco-amarillo~5800K, azul~10000K)
    t = max(3000.0, min(10000.0, float(teff)))
    x = (t-3000.0)/(10000.0-3000.0)
    # mezcla heurística
    r = 1.0*(1-x) + 0.8*x
    g = 0.6*(1-x) + 0.9*x
    b = 0.2*(1-x) + 1.0*x
    return [float(r), float(g), float(b)]

def hz_from_lum(lum_sun):
    # Kopparapu-quick: inner~0.95*sqrt(L), outer~1.67*sqrt(L)
    s = math.sqrt(max(1e-6, lum_sun))
    return {"inner_au": 0.95*s, "outer_au": 1.67*s}

def eq_temp(Tstar, Rstar_m, a_m, albedo=0.3):
    # T_eq ≈ T* * sqrt(R*/(2a)) * (1 - A)^(1/4)
    return float(Tstar * math.sqrt(Rstar_m/(2*a_m)) * (1.0 - albedo) ** 0.25)

def category_from_radius_Re(R):
    if R < 1.6: return "rocky"
    if R < 3.5: return "sub-Neptune"
    if R < 8.0: return "Neptune-like"
    return "gas-giant"

def parse_series(col):
    # convierte "1 2 3 ..." -> np.array
    if isinstance(col, str):
        return np.fromstring(col, sep=' ')
    if hasattr(col, "__iter__"):
        # si ya viene lista
        return np.array(list(col), dtype=float)
    raise ValueError("Serie no reconocida")

def load_threshold():
    thr = 0.5
    p = "configs/thresholds.yaml"
    if os.path.exists(p):
        y = yaml.safe_load(open(p)) or {}
        thr = float(y.get("thresholds", {}).get("p_planet", 0.5))
    return thr

def build_scene_from_params(js):
    star = js["star"]
    planets = js.get("planets", [])
    # color estrella + HZ si hay luminosidad
    color = star_color_from_teff(star.get("teff_K", 5772))
    hz = None
    if "lum_sun" in star:
        hz = hz_from_lum(star["lum_sun"])
    star_out = {
        "name": star.get("name","Star"),
        "radius_sun": star.get("radius_sun", 1.0),
        "mass_sun": star.get("mass_sun", 1.0),
        "teff_K": star.get("teff_K", 5772),
        "lum_sun": star.get("lum_sun", 1.0),
        "ra_deg": star.get("ra_deg"),
        "dec_deg": star.get("dec_deg"),
        "color_rgb": color,
        "hz": hz
    }
    planets_out = []
    for p in planets:
        a = p.get("a_au")
        e = p.get("e", 0.0)
        peri = a*(1-e) if a is not None else None
        aphe = a*(1+e) if a is not None else None
        planets_out.append({
            "name": p.get("name","planet"),
            "category": p.get("category", category_from_radius_Re(p.get("radius_re", 1.0))),
            "radius_re": p.get("radius_re", 1.0),
            "mass_me": p.get("mass_me"),
            "a_au": a,
            "e": e,
            "i_deg": p.get("i_deg", 0.0),
            "Omega_deg": p.get("Omega_deg", 0.0),
            "omega_deg": p.get("omega_deg", 0.0),
            "M0_deg": p.get("M0_deg", 0.0),
            "peri_au": peri,
            "aphe_au": aphe,
            "albedo": p.get("albedo", 0.3),
            "axial_tilt_deg": p.get("axial_tilt_deg", 0.0),
            "eq_temp_K": p.get("eq_temp_K"),
            "color_rgb": p.get("color_rgb", [0.7,0.7,0.7]),
            "period_days": p.get("period_days")
        })
    return {
        "star": star_out,
        "planets": planets_out,
        "provenance": js.get("provenance", {"detector":"BLS+Transformer+BATMAN"})
    }

def analyze_curves_and_build_scene(df: pd.DataFrame):
    # Espera columnas mínimas: id, t, y, (opcional yerr), y star_* opcionales
    if not {"t","y"}.issubset(set(map(str.lower, df.columns))):
        # normaliza nombres simples
        cols = {c.lower(): c for c in df.columns}
    else:
        cols = {c: c for c in df.columns}
    def col(name): 
        # devuelve la columna real por nombre lógico (case-insensitive)
        for k,v in cols.items():
            if k.lower()==name: return v
        raise KeyError(name)

    # Star defaults (si no vienen en CSV)
    star_teff = float(df.get(col("star_teff"), pd.Series([5772])).iloc[0]) if "star_teff" in cols else 5772.0
    star_mass = float(df.get(col("star_mass"), pd.Series([1.0])).iloc[0]) if "star_mass" in cols else 1.0
    star_radius = float(df.get(col("star_radius"), pd.Series([1.0])).iloc[0]) if "star_radius" in cols else 1.0
    star_lum = float(df.get(col("star_lum"), pd.Series([1.0])).iloc[0]) if "star_lum" in cols else 1.0

    thr = load_threshold()
    planets_out = []
    for i, row in df.iterrows():
        t = parse_series(row[col("t")]); y = parse_series(row[col("y")])
        if len(t) != len(y): 
            continue
        ydt,_ = detrend(t,y)
        bls = bls_search(t, ydt)
        p_planet, theta = predict_one(ydt, bls)  # usa tu modelo
        if p_planet < thr:
            continue  # descarta no-planeta

        # Parametría física: Rp/R* ~ sqrt(depth); a via 3ª Kepler; T_eq
        rp_rs = math.sqrt(max(1e-8, bls["depth"]))
        Rstar_m = star_radius * R_SUN
        Rp_m = rp_rs * Rstar_m
        radius_re = Rp_m / R_EARTH

        # a (m) por Kepler: a^3 = G(M*+Mp) (P/2π)^2
        G = 6.67430e-11
        Mstar_kg = star_mass * 1.98847e30
        P = bls["period"] * 86400.0
        a_m = (G*Mstar_kg*(P**2)/(4*math.pi**2))**(1/3)
        a_au = a_m / AU
        eqK = eq_temp(star_teff, Rstar_m, a_m, albedo=0.3)

        planets_out.append({
            "name": str(row.get(cols.get("id","id"), f"cand-{i}")),
            "category": category_from_radius_Re(radius_re),
            "radius_re": radius_re,
            "mass_me": None,
            "a_au": a_au,
            "e": 0.0,  # si no hay info
            "i_deg": 0.0,
            "Omega_deg": 0.0,
            "omega_deg": 0.0,
            "M0_deg": 0.0,
            "peri_au": a_au*(1-0.0),
            "aphe_au": a_au*(1+0.0),
            "albedo": 0.3,
            "axial_tilt_deg": 0.0,
            "eq_temp_K": eqK,
            "color_rgb": [0.6,0.6,0.6],
            "period_days": bls["period"]
        })

    scene = {
        "star": {
            "name": str(df.get(cols.get("star_name","star_name"), pd.Series(["Star"])).iloc[0]) if "star_name" in cols else "Star",
            "radius_sun": star_radius,
            "mass_sun": star_mass,
            "teff_K": star_teff,
            "lum_sun": star_lum,
            "color_rgb": star_color_from_teff(star_teff),
            "hz": hz_from_lum(star_lum)
        },
        "planets": planets_out,
        "provenance": {"detector":"BLS+Transformer+BATMAN", "threshold": thr}
    }
    return scene

@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...), mode: str = Form("auto")):
    raw = await file.read()
    try:
        if file.filename.lower().endswith(".json"):
            js = json.loads(raw.decode("utf-8"))
            return build_scene_from_params(js)
        # CSV
        df = pd.read_csv(io.BytesIO(raw), encoding="utf-8")
        return analyze_curves_and_build_scene(df)
    except Exception as e:
        raise HTTPException(400, f"Upload parsing error: {e}")
