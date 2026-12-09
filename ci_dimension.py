"""
Dimension of the full-CI (shell-model) basis for nuclei, valence space only.

D = C(Omega_p, z) * C(Omega_n, n)   (all Slater determinants, any M)
D_M = number of those determinants with total M = 0 (even A) or 1/2 (odd A)

Valence space convention: the single-particle levels between two consecutive
spin-orbit magic numbers 2, 8, 20, 28, 50, 82, 126, 184 (inert core below).
"""
from math import comb, log10, pi
from functools import lru_cache
import numpy as np

MAGIC = [0, 2, 8, 20, 28, 50, 82, 126, 184]
# orbits (2j) in each shell between consecutive magic numbers
SHELLS = [
    [1],                       # 0s1/2                 0-2
    [3, 1],                    # 0p3/2 0p1/2           2-8
    [5, 1, 3],                 # 0d5/2 1s1/2 0d3/2     8-20
    [7],                       # 0f7/2                 20-28
    [3, 5, 1, 9],              # 1p3/2 0f5/2 1p1/2 0g9/2          28-50
    [7, 5, 3, 1, 11],          # 0g7/2 1d5/2 1d3/2 2s1/2 0h11/2   50-82
    [9, 7, 5, 3, 1, 13],       # 0h9/2 1f7/2 1f5/2 2p3/2 2p1/2 0i13/2   82-126
    [11, 9, 7, 5, 3, 1, 15],   # 0i11/2 1g9/2 1g7/2 2d5/2 2d3/2 3s1/2 0j15/2 126-184
]
for k, sh in enumerate(SHELLS):
    assert sum(j2 + 1 for j2 in sh) == MAGIC[k + 1] - MAGIC[k]


def shell_of(n):
    """Index k of valence shell and number of valence particles for n nucleons."""
    for k in range(len(SHELLS)):
        if MAGIC[k] <= n < MAGIC[k + 1]:
            return k, n - MAGIC[k]
    if n == MAGIC[-1]:
        return len(SHELLS) - 1, MAGIC[-1] - MAGIC[-2]
    raise ValueError(f"{n} nucleons outside tabulated shells")


def m_distribution(orbits_2j):
    """dist[n] = dict {2M: number of n-particle determinants with that 2M}.
    Generating function: prod_m (1 + x t^{2m}) over all m-substates."""
    ms = [m2 for j2 in orbits_2j for m2 in range(-j2, j2 + 1, 2)]
    dist = [dict() for _ in range(len(ms) + 1)]
    dist[0][0] = 1
    for m2 in ms:
        for n in range(len(ms) - 1, -1, -1):      # add one particle in state m
            for M2, c in dist[n].items():
                dist[n + 1][M2 + m2] = dist[n + 1].get(M2 + m2, 0) + c
    return dist


@lru_cache(None)
def shell_dist(k):
    return m_distribution(SHELLS[k])


def dims(Z, N, orbits=None):
    """Return (D_all_M, D_Mmin) for valence space; orbits=(p_orbits,n_orbits,zv,nv) overrides."""
    if orbits is None:
        kp, zv = shell_of(Z)
        kn, nv = shell_of(N)
        dp, dn = shell_dist(kp)[zv], shell_dist(kn)[nv]
        Op, On = MAGIC[kp + 1] - MAGIC[kp], MAGIC[kn + 1] - MAGIC[kn]
    else:
        po, no, zv, nv = orbits
        dp, dn = m_distribution(po)[zv], m_distribution(no)[nv]
        Op, On = sum(j + 1 for j in po), sum(j + 1 for j in no)
    target = (Z + N) % 2              # 2M = 0 (even A) or 1 (odd A)
    DM = sum(c * dn.get(target - M2, 0) for M2, c in dp.items())
    return comb(Op, zv) * comb(On, nv), DM


def D_unfrozen(Z, N, extra_shells=0):
    """No inert core: all levels from 0s1/2 up to the top of the valence shell
    (+ extra_shells further shells), all Z, N particles active. Any M."""
    kp, _ = shell_of(Z); kn, _ = shell_of(N)
    Op = MAGIC[min(kp + 1 + extra_shells, len(MAGIC) - 1)]
    On = MAGIC[min(kn + 1 + extra_shells, len(MAGIC) - 1)]
    return comb(Op, Z) * comb(On, N)


# ------------------------------------------------------------------ nuclei
def semf_B(Z, N):
    """Liquid-drop binding energy (MeV), Weizsaecker formula (Krane coefficients)."""
    A = Z + N
    if A <= 0 or Z < 0 or N < 0:
        return -np.inf
    aV, aS, aC, aA, aP = 15.5, 16.8, 0.72, 23.0, 34.0
    d = 0.0
    if Z % 2 == 0 and N % 2 == 0: d = aP * A ** -0.75
    if Z % 2 == 1 and N % 2 == 1: d = -aP * A ** -0.75
    return aV * A - aS * A ** (2 / 3) - aC * Z * (Z - 1) / A ** (1 / 3) - aA * (N - Z) ** 2 / A + d


def bound_nuclei(Zmax=126, Nmax=184):
    """Nuclei with positive two-neutron and two-proton separation energies in the SEMF."""
    out = []
    for Z in range(2, Zmax + 1):
        for N in range(2, Nmax + 1):
            B = semf_B(Z, N)
            if B - semf_B(Z, N - 2) > 0 and B - semf_B(Z - 2, N) > 0 and B > 0:
                out.append((Z, N))
    return out


def Z_stability(A):
    """Valley of beta stability, Z = A / (1.98 + 0.0155 A^(2/3))."""
    return A / (1.98 + 0.0155 * A ** (2 / 3))


def log10_envelope(A):
    """Stirling estimate of the mid-shell maximum, harmonic-oscillator shells,
    Omega ~ (3A/2)^(2/3) per species: log10 D ~ 2 Omega log10 2 - log10(pi Omega / 2)."""
    Om = (1.5 * A) ** (2 / 3)
    return 2 * Om * log10(2) - log10(pi * Om / 2)


if __name__ == "__main__":
    # --- validation against published M-scheme dimensions (pf shell 20-40, sd shell 8-20)
    pf = [7, 3, 5, 1]
    sd = [5, 1, 3]
    for name, Z, N, orb in [("27Al sd", 13, 14, (sd, sd, 5, 6)),
                            ("56Fe pf", 26, 30, (pf, pf, 6, 10)),
                            ("56Ni pf", 28, 28, (pf, pf, 8, 8)),
                            ("60Zn pf", 30, 30, (pf, pf, 10, 10))]:
        D, DM = dims(Z, N, orb)
        print(f"{name:8s}  D(all M) = {D:.4e}   D(M=0 or 1/2) = {DM:,}")
