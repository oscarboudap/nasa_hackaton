from dataclasses import dataclass
from typing import Dict
import numpy as np


@dataclass
class TimeSeries:
    t: np.ndarray # tiempo
    y: np.ndarray # flujo
    yerr: np.ndarray
    meta: Dict