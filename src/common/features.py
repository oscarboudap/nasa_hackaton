import numpy as np
from scipy.signal import savgol_filter
EPS = 1e-9
def detrend(t, y, window=101, poly=3):
    if window % 2 == 0: window += 1
    trend = savgol_filter(y, window, poly)
    return y/(trend+EPS), trend
def fold_phase(t, period, t0):
    phase = ((t - t0 + period/2) % period)/period - 0.5
    idx = np.argsort(phase)
    return phase[idx], idx
