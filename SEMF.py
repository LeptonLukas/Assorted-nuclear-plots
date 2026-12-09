"""Semi-empirical mass formula (SEMF) across the chart of nuclides.
 
Reproduces Fig. 2 of A. Idini, "Compendium for Advanced Nuclear Physics" (Lund, 2026):
  left : BE/A from the SEMF for all SEMF-bound nuclei (S_n > 0 and S_p > 0),
         with the smooth drip lines dBE/dN|_Z = 0 and dBE/dZ|_N = 0;
  right: |BE_SEMF - BE_exp| for all nuclei with a measured mass, magic numbers dotted.
A third figure shows the signed difference BE_exp - BE_SEMF.
 
SEMF (compendium eq. 2), A = N + Z:
  BE = a_v A - a_s A^(2/3) - a_C Z(Z-1)/A^(1/3) - a_a (A-2Z)^2/A + a_p delta/sqrt(A)
  delta = +1 even-even, -1 odd-odd, 0 odd-A.
Coefficients: compendium Table 1 (fit to AME2012, Benzaki et al.).
 
Experimental masses: NUBASE2020 / AME2020 ground states (Kondev et al., Chin. Phys. C 45, 030001
(2021)); file nubase_4.mas20.txt next to this script. Values marked '#' (extrapolated from
systematics) are dropped, so only measured masses are compared.
 
Usage: python semf_chart.py [output_dir] [--refit]
  --refit : least-squares refit of the five coefficients to the measured AME2020 masses with
            A >= 16 (same functional form) and use those instead; output files get suffix _refit.
"""
import os
import sys
 
import numpy as np
import matplotlib
 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from pathlib import Path
 
HERE = os.path.dirname(os.path.abspath(__file__))
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
REFIT = "--refit" in sys.argv
SUF = "_refit" if REFIT else ""

colourmap = "magma"

results_dir = Path(__file__).resolve().parent / "Results"
results_dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- SEMF
A_V, A_S, A_C, A_A, A_P = 15.40, 16.71, 0.701, 22.56, 11.88  # MeV, compendium Table 1
MAGIC = [2, 8, 20, 28, 50, 82, 126, 184]
 
 
def semf(Z, N, pairing=True):
    """Binding energy in MeV (positive = bound). Works on scalars or arrays."""
    Z = np.asarray(Z, float)
    N = np.asarray(N, float)
    A = Z + N
    with np.errstate(divide="ignore", invalid="ignore"):
        be = (A_V * A - A_S * A ** (2 / 3) - A_C * Z * (Z - 1) / A ** (1 / 3)
              - A_A * (N - Z) ** 2 / A)
        if pairing:
            delta = np.where((Z % 2 == 0) & (N % 2 == 0), 1.0,
                             np.where((Z % 2 == 1) & (N % 2 == 1), -1.0, 0.0))
            be = be + A_P * delta / np.sqrt(A)
    return np.where(A > 0, be, 0.0)
 
 
def dBE_dN(Z, N):
    """Analytic dBE/dN at fixed Z, smooth part (no pairing)."""
    A = Z + N
    return (A_V - 2 / 3 * A_S * A ** (-1 / 3) + A_C * Z * (Z - 1) / 3 * A ** (-4 / 3)
            - A_A * (2 * (N - Z) / A - (N - Z) ** 2 / A ** 2))
 
 
def dBE_dZ(Z, N):
    """Analytic dBE/dZ at fixed N, smooth part (no pairing)."""
    A = Z + N
    return (A_V - 2 / 3 * A_S * A ** (-1 / 3) - A_C * (2 * Z - 1) * A ** (-1 / 3)
            + A_C * Z * (Z - 1) / 3 * A ** (-4 / 3)
            - A_A * (-2 * (N - Z) / A - (N - Z) ** 2 / A ** 2))
 
 
# ---------------------------------------------------------------- experiment
def load_nubase(path):
    """Return dict (Z, N) -> BE_exp in MeV for measured ground-state masses."""
    D_H, D_N = 7288.971064, 8071.3181  # keV, mass excess of 1H atom and neutron (NUBASE2020)
    out = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or len(line) < 31:
                continue
            if line[7] != "0":  # ground states only
                continue
            mass = line[18:31]
            if "#" in mass or not mass.strip():
                continue
            A = int(line[0:3])
            Z = int(line[4:7])
            N = A - Z
            if A < 2:
                continue
            delta = float(mass)  # keV
            out[(Z, N)] = (Z * D_H + N * D_N - delta) / 1000.0  # atomic BE, MeV
    return out
 
 
# ---------------------------------------------------------------- grids
NMAX, ZMAX = 300, 150
Ns = np.arange(NMAX + 1)
Zs = np.arange(ZMAX + 1)
NN, ZZ = np.meshgrid(Ns, Zs)  # [Z, N]
BE = semf(ZZ, NN)
 
# discrete separation energies S_n(Z,N) = BE(Z,N)-BE(Z,N-1), S_p(Z,N) = BE(Z,N)-BE(Z-1,N)
Sn = np.full(BE.shape, np.nan)
Sp = np.full(BE.shape, np.nan)
Sn[:, 1:] = BE[:, 1:] - BE[:, :-1]
Sp[1:, :] = BE[1:, :] - BE[:-1, :]
bound = (Sn > 0) & (Sp > 0) & (ZZ >= 1) & (NN >= 1) & (BE > 0)
BEA = np.where(bound, BE / np.maximum(NN + ZZ, 1), np.nan)
 
# smooth drip lines on a fine continuous grid
nf = np.linspace(0.5, NMAX, 1200)
zf = np.linspace(0.5, ZMAX, 600)
NF, ZF = np.meshgrid(nf, zf)
dN = dBE_dN(ZF, NF)
dZ = dBE_dZ(ZF, NF)
 
exp = load_nubase(os.path.join(HERE, "nubase_4.mas20.txt"))
 
if REFIT:  # linear least squares in (a_v, a_s, a_C, a_a, a_p)
    keys = [k for k in exp if sum(k) >= 16]
    z = np.array([k[0] for k in keys], float)
    n = np.array([k[1] for k in keys], float)
    a = z + n
    dl = np.where((z % 2 == 0) & (n % 2 == 0), 1.0, np.where((z % 2 == 1) & (n % 2 == 1), -1.0, 0.0))
    M = np.c_[a, -a ** (2 / 3), -z * (z - 1) / a ** (1 / 3), -(n - z) ** 2 / a, dl / np.sqrt(a)]
    A_V, A_S, A_C, A_A, A_P = np.linalg.lstsq(M, np.array([exp[k] for k in keys]), rcond=None)[0]
    BE = semf(ZZ, NN)  # recompute everything that depends on the coefficients
    Sn[:, 1:] = BE[:, 1:] - BE[:, :-1]
    Sp[1:, :] = BE[1:, :] - BE[:-1, :]
    bound = (Sn > 0) & (Sp > 0) & (ZZ >= 1) & (NN >= 1) & (BE > 0)
    BEA = np.where(bound, BE / np.maximum(NN + ZZ, 1), np.nan)
    dN = dBE_dN(ZF, NF)
    dZ = dBE_dZ(ZF, NF)
print("coefficients (MeV): a_v=%.3f a_s=%.3f a_C=%.4f a_a=%.3f a_p=%.3f" % (A_V, A_S, A_C, A_A, A_P))
DIFF = np.full(BE.shape, np.nan)  # BE_exp - BE_SEMF
for (Z, N), be in exp.items():
    if Z <= ZMAX and N <= NMAX:
        DIFF[Z, N] = be - semf(Z, N)
 
res = np.array([be - semf(Z, N) for (Z, N), be in exp.items() if Z + N >= 16])
print(f"measured ground-state masses used: {len(exp)}")
print(f"bound SEMF nuclei (S_n>0, S_p>0): {int(bound.sum())}")
print(f"A>=16: n={res.size}, rms(BE_exp-BE_SEMF)={np.sqrt(np.mean(res**2)):.2f} MeV, "
      f"mean={res.mean():.2f} MeV, max|.|={np.abs(res).max():.1f} MeV")
 
# ---------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 10,
})
GRAY = "0.35"
 
 
def drip_lines(ax):
    ax.contour(NF, ZF, dN, levels=[0], colors=GRAY, linewidths=1.1)
    ax.contour(NF, ZF, dZ, levels=[0], colors=GRAY, linewidths=1.1)
 
 
def magic_lines(ax, color="#3b5bdb"):
    for m in MAGIC:
        ax.axvline(m, color=color, lw=0.6, ls=":", zorder=3)
        if m <= ZMAX:
            ax.axhline(m, color=color, lw=0.6, ls=":", zorder=3)
 
 
def frame(ax, title):
    ax.set_xlim(0, NMAX)
    ax.set_ylim(0, ZMAX)
    ax.set_xlabel("$N$")
    ax.set_ylabel("$Z$")
    ax.set_title(title)
    ax.set_aspect("equal")
 
 
def panel_bea(ax, fig):
    cmap = plt.get_cmap(colourmap).copy()
    cmap.set_bad("none")
    im = ax.pcolormesh(Ns - .5, Zs - .5, np.ma.masked_invalid(BEA), cmap=cmap,
                       vmin=1, vmax=8.8, rasterized=True)
    drip_lines(ax)
    frame(ax, "Semi-empirical mass formula nuclide chart")
    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.035)
    cb.set_label(r"$BE/A$ (MeV)")
    return im
 
 
def panel_absdiff(ax, fig):
    cmap = plt.get_cmap(colourmap).copy()
    cmap.set_bad("none")
    im = ax.pcolormesh(Ns - .5, Zs - .5, np.ma.masked_invalid(np.abs(DIFF)), cmap=cmap,
                       vmin=0, vmax=20, rasterized=True)
    magic_lines(ax)
    drip_lines(ax)
    frame(ax, "Difference semi-empirical formula & experiment")
    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.035, extend="max")
    cb.set_label(r"$|BE_\mathrm{SEMF}-BE_\mathrm{exp}|$ (MeV)")
    return im
 
 
# ---------------------------------------------------------------- Fig 1: two panels
fig, axs = plt.subplots(1, 2, figsize=(12.5, 3.6), dpi=300)
panel_bea(axs[0], fig)
panel_absdiff(axs[1], fig)
fig.tight_layout()
fig.savefig(os.path.join(results_dir, "semf_nuclide_chart" + SUF + ".png"))
fig.savefig(os.path.join(results_dir, "semf_nuclide_chart" + SUF + ".pdf"))
plt.close(fig)
 
# ---------------------------------------------------------------- Fig 2: signed difference, zoomed
fig, ax = plt.subplots(figsize=(8, 5.4), dpi=300)
im = ax.pcolormesh(Ns - .5, Zs - .5, np.ma.masked_invalid(DIFF), cmap="RdBu_r",
                   norm=TwoSlopeNorm(vcenter=0, vmin=-15, vmax=15), rasterized=True)
magic_lines(ax, color="0.45")
drip_lines(ax)
ax.set_xlim(0, 190)
ax.set_ylim(0, 125)
ax.set_aspect("equal")
ax.set_xlabel("$N$")
ax.set_ylabel("$Z$")
ax.set_title("Experiment minus SEMF (red: nucleus more bound than the liquid drop)")
cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.035, extend="both")
cb.set_label(r"$BE_\mathrm{exp}-BE_\mathrm{SEMF}$ (MeV)")
fig.tight_layout()
fig.savefig(os.path.join(results_dir, "semf_signed_difference" + SUF + ".png"))
fig.savefig(os.path.join(results_dir, "semf_signed_difference" + SUF + ".pdf"))
plt.close(fig)
 
# ---------------------------------------------------------------- table
with open(os.path.join(results_dir, "semf_vs_ame2020" + SUF + ".csv"), "w") as f:
    f.write("Z,N,A,BE_SEMF_MeV,BE_exp_MeV,BE_exp_minus_SEMF_MeV\n")
    for (Z, N), be in sorted(exp.items()):
        s = float(semf(Z, N))
        f.write(f"{Z},{N},{Z+N},{s:.4f},{be:.4f},{be - s:.4f}\n")
 