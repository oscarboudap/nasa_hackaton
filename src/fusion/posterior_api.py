import numpy as np
from scipy import constants as c


def bulk_props(Mp_kg, Rp_m):
    V = 4/3*np.pi*Rp_m**3
    rho = Mp_kg / V
    g = c.G * Mp_kg / (Rp_m**2)
    return V, rho, g


def semi_major_axis_days(P_days, M_star_Msun, M_p_Mjup=0.0):
    M = (M_star_Msun*1.9885e30) + (M_p_Mjup*1.898e27)
    P = P_days * 86400
    a_m = (c.G*M*(P**2)/(4*np.pi**2))**(1/3)
    return a_m/1.495978707e11