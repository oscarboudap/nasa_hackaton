import batman, numpy as np
def fit_batman(t, y_dt, init):
    p = batman.TransitParams()
    p.t0 = init["t0"]; p.per = init["P"]
    p.rp = init.get("rp_rs", 0.05); p.a = init.get("a_rs", 15.0)
    p.inc = init.get("inc_deg", 89.0); p.ecc = init.get("ecc", 0.0); p.w = 90.0
    p.limb_dark = "quad"; p.u = [0.1, 0.3]
    m = batman.TransitModel(p, t)
    model = m.light_curve(p)
    # ajuste mínimo por profundidad
    rp = np.clip(p.rp - (y_dt - model).min(), 0.005, 0.2)
    p.rp = rp
    model = batman.TransitModel(p, t).light_curve(p)
    return p, model
