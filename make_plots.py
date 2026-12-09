import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ci_dimension import *
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from pathlib import Path

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "text.color": TXT})

results_dir = Path(__file__).resolve().parent / "Results"
results_dir.mkdir(parents=True, exist_ok=True)

nuc = bound_nuclei()
print("bound nuclei:", len(nuc))
logD, logDM = {}, {}
for Z, N in nuc:
    D, DM = dims(Z, N)
    logD[(Z, N)] = log10(D); logDM[(Z, N)] = log10(DM)

# ---------------- Fig 1: chart of nuclides
Zs = np.arange(0, 127); Ns = np.arange(0, 185)
G = np.full((len(Zs), len(Ns)), np.nan); GM = G.copy()
for (Z, N), v in logD.items(): G[Z, N] = v; GM[Z, N] = logDM[(Z, N)]
fig, ax = plt.subplots(figsize=(10, 6.6), dpi=200)
cmap = plt.get_cmap("magma").copy(); cmap.set_bad("white")
im = ax.pcolormesh(Ns - .5, Zs - .5, np.ma.masked_invalid(G), cmap=cmap, vmin=0, vmax=30, rasterized=True)
cs = ax.contour(Ns, Zs, np.nan_to_num(GM, nan=0), levels=[10], colors=[S2], linewidths=1.6)
for m in MAGIC[1:]:
    if m <= 184: ax.axvline(m, color=TXT2, lw=.6, ls=":")
    if m <= 126: ax.axhline(m, color=TXT2, lw=.6, ls=":")
cb = fig.colorbar(im, ax=ax, pad=.01); cb.set_label(r"$\log_{10} D$  (valence space, all $M$)")
for (Z, N, lab) in [(28, 28, "$^{56}$Ni"), (50, 82, "$^{132}$Sn"), (82, 126, "$^{208}$Pb"),
                    (94, 146, "$^{240}$Pu"), (66, 98, "$^{164}$Dy"), (90, 138, "$^{228}$Th")]:
    ax.plot(N, Z, "o", ms=4, mfc="none", mec=TXT, mew=.9)
    ax.annotate(lab, (N, Z), xytext=(4, -10), textcoords="offset points", fontsize=8, color=TXT)
ax.plot([], [], color=S2, lw=1.6, label=r"$D_{M}=10^{10}$ (M-scheme limit of present-day CI codes)")
ax.legend(loc="upper left", frameon=False, fontsize=8.5)
ax.set_xlabel("Neutron number $N$"); ax.set_ylabel("Proton number $Z$")
ax.set_title("Full-CI basis dimension in the valence shell between magic numbers", loc="left", fontsize=11)
ax.set_xlim(0, 184); ax.set_ylim(0, 126); ax.set_aspect("equal")
fig.tight_layout(); fig.savefig(f"{results_dir}/ci_dimension_chart.png"); plt.close(fig)

# ---------------- Fig 2: along stability line
A = np.arange(4, 301)
rows = []
for a in A:
    Z = int(round(Z_stability(a))); N = a - Z
    if Z > 126 or N > 184: continue
    D, DM = dims(Z, N)
    rows.append((a, log10(D), log10(DM), log10(D_unfrozen(Z, N)), log10(D_unfrozen(Z, N, 1)) if N < 126 and Z < 82 else np.nan))
R = np.array(rows)
maxA = {}
for (Z, N), v in logD.items(): maxA[Z + N] = max(maxA.get(Z + N, 0), v)
Am = np.array(sorted(maxA)); Mx = np.array([maxA[a] for a in Am])

fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
ax.plot(Am, Mx, color="#b9b9b9", lw=1, label="largest valence $D$ among bound isobars")
ax.plot(R[:, 0], R[:, 4], color=S4, lw=2, label="no inert core: all $Z$, $N$ active in every level up to one shell above the valence shell (tabulated to $N<126$)")
ax.plot(R[:, 0], R[:, 1], color=S1, lw=2, label=r"valence space, all $M$: $D=\binom{\Omega_p}{z}\binom{\Omega_n}{n}$")
ax.plot(R[:, 0], R[:, 2], color=S2, lw=2, label=r"valence space, $M=0$ (or $1/2$) only")
Af = np.linspace(4, 300, 400)
def log10_env2(a):
    out = 0.0
    for n in (Z_stability(a), a - Z_stability(a)):
        Om = (3 * n) ** (2 / 3); out += Om * log10(2) - 0.5 * log10(pi * Om / 2)
    return out
ax.plot(Af, [log10_env2(a) for a in Af], color=TXT, lw=1.2, ls="--", label=r"Stirling mid-shell estimate, $\log_{10}D\approx(\Omega_p+\Omega_n)\log_{10}2$, $\Omega\approx(3n)^{2/3}$")
ax.axhline(10, color=TXT2, lw=1, ls=(0, (1, 2)), label="$10^{10}$: practical limit of BIGSTICK on supercomputers")
ax.axhline(11, color=TXT2, lw=1, ls=(0, (5, 3)), label="$\\sim10^{11}$: largest M-scheme runs to date (KSHELL)")
ax.set_xlim(0, 300); ax.set_ylim(0, 100)
ax.set_xlabel("Mass number $A$  (nuclei on the valley of stability)")
ax.set_ylabel(r"$\log_{10}$ (number of Slater determinants)")
ax.set_title("How fast the full-CI dimension grows with A", loc="left", fontsize=11)
ax.legend(loc="upper left", frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(f"{results_dir}/ci_dimension_vs_A.png"); plt.close(fig)

# ---------------- table
print(f"{'nucleus':>8} {'Z':>3} {'N':>3} {'z':>3}/{'Op':<3} {'n':>3}/{'On':<3} {'D(all M)':>11} {'D(M min)':>11} {'D unfrozen':>11} {'8*D_M bytes':>12}")
for sym, Z, N in [("He",2,2),("C",6,6),("O",8,8),("Ne",10,10),("Si",14,14),("Ca",20,20),("Ca",20,28),("Fe",26,30),
                  ("Ni",28,28),("Zn",30,30),("Zr",40,50),("Sn",50,50),("Sn",50,70),("Sn",50,82),("Nd",60,90),("Dy",66,98),
                  ("Pb",82,126),("Th",90,138),("U",92,144),("Pu",94,146),("Cf",98,154)]:
    kp, z = shell_of(Z); kn, n = shell_of(N)
    D, DM = dims(Z, N)
    print(f"{str(Z+N)+sym:>8} {Z:>3} {N:>3} {z:>3}/{MAGIC[kp+1]-MAGIC[kp]:<3} {n:>3}/{MAGIC[kn+1]-MAGIC[kn]:<3} {D:>11.3e} {DM:>11.3e} {D_unfrozen(Z,N):>11.3e} {8*DM:>12.2e}")
print("max valence log10 D over chart:", max(logD.values()), max(logD, key=logD.get))
