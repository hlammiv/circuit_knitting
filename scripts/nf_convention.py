"""Sign convention for the plotted mean fermion number (paper card PV-14, 2026-12-15).

The paper defines N_f = psi^dagger psi = (1 + Z)/2 on the central (odd) matter site m+1 = N_s/2, which matches
the staggered occupation nu_n = [1 - (-1)^n <Z_n>]/2 used in Sec. III.  The simulation data files store the
probability that the central qubit reads 1, i.e. (1 - Z)/2 = 1 - N_f.  Every plotting and table script maps
stored values to the paper's N_f with to_paper(); uncertainties are unchanged.
"""
import numpy as np


def to_paper(p):
    """Stored P(qubit = 1) -> paper N_f = 1 - P(qubit = 1)."""
    return 1.0 - np.asarray(p, dtype=float)
