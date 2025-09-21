import numpy as np
from astropy.timeseries import BoxLeastSquares
def bls_search(t, y, yerr=None, pmin=0.5, pmax=30.0, n=5000):
    model = BoxLeastSquares(t, y, dy=yerr)
    res = model.autopower(0.1)  # dur ~10% del periodo
    i = np.argmax(res.power)
    return dict(period=float(res.period[i]), t0=float(res.transit_time[i]),
                depth=float(res.depth[i]), sde=float(res.power[i]))
