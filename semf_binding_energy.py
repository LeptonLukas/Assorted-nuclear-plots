"""
Binding energy per nucleon: AME2020 measurements vs. a fitted semi-empirical mass formula (SEMF).

Usage
-----
    python semf_binding_energy.py                   # downloads AME2020 from IAEA AMDC
    python semf_binding_energy.py mass_1.mas20.txt  # or use a local copy of the file

Output: binding_energy_semf.pdf (vector, for the Beamer slide) and printed fit coefficients.

Data: M. Wang, W.J. Huang, F.G. Kondev, G. Audi, S. Naimi,
      "The AME 2020 atomic mass evaluation (II)", Chinese Phys. C 45, 030003 (2021).
      File: https://www-nds.iaea.org/amdc/ame2020/mass_1.mas20.txt
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

URL = "https://www-nds.iaea.org/amdc/ame2020/mass_1.mas20.txt"
A_MIN_FIT = 16          # light nuclei are poorly described by a liquid drop; fit A >= 16
results_dir = Path(__file__).resolve().parent / "Results"
results_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- read AME2020
def load_ame(path=None):
    """Return arrays Z, N, A, BE/A [MeV] for experimentally measured nuclides.

    Fixed-width format from the file header:
    a1,i3,i5,i5,i5,1x,a3,a4,1x,f14.6,f12.6,f13.5,1x,f10.5,...
    Values containing '#' are AME estimates (not measured) and are skipped.
    """
    if path is None:
        text = urllib.request.urlopen(URL).read().decode("latin-1")
    else:
        text = Path(path).read_text(encoding="latin-1")

    Z, N, A, bea = [], [], [], []
    for line in text.splitlines():
        if len(line) < 78:
            continue
        try:
            n = int(line[4:9]); z = int(line[9:14]); a = int(line[14:19])
        except ValueError:
            continue                        # header / comment lines
        field = line[54:67]                 # binding energy per nucleon, keV
        if "#" in field or not field.strip() or a < 2:
            continue                        # estimated value, or free nucleon
        Z.append(z); N.append(n); A.append(a); bea.append(float(field) / 1000.0)
    return (np.array(Z), np.array(N), np.array(A), np.array(bea))


# ---------------------------------------------------------------- SEMF
def semf_terms(A, Z):
    """Design matrix: columns multiply a_vol, a_surf, a_coul, a_sym, a_pair."""
    A = A.astype(float); Z = Z.astype(float); N = A - Z
    delta = np.where(A % 2 == 1, 0.0,
             np.where(Z % 2 == 0, 1.0, -1.0))   # +1 even-even, -1 odd-odd, 0 odd A
    return np.column_stack([
        A,
        -A ** (2 / 3),
        -Z * (Z - 1) / A ** (1 / 3),
        -(N - Z) ** 2 / A,
        delta / np.sqrt(A),
    ])


def main():
    local = Path(__file__).resolve().parent / "mass_1.mas20.txt"
    src = sys.argv[1] if len(sys.argv) > 1 else (local if local.exists() else None)
    Z, N, A, bea = load_ame(src)
    BE = bea * A

    fit = A >= A_MIN_FIT
    coef, *_ = np.linalg.lstsq(semf_terms(A[fit], Z[fit]), BE[fit], rcond=None)
    names = ["a_vol", "a_surf", "a_coul", "a_sym", "a_pair"]
    BE_semf = semf_terms(A, Z) @ coef
    rms = np.sqrt(np.mean((BE_semf[fit] - BE[fit]) ** 2))
    print(f"{fit.sum()} measured nuclides with A >= {A_MIN_FIT} used in fit "
          f"({len(A)} measured in total)")
    for n_, c in zip(names, coef):
        print(f"  {n_:7s} = {c:7.3f} MeV")
    print(f"  rms deviation in total BE = {rms:.2f} MeV")

    # most bound isobar for each A (the valley of stability)
    best = {}
    for i, a in enumerate(A):
        if a not in best or bea[i] > bea[best[a]]:
            best[a] = i
    idx = np.array([best[a] for a in sorted(best)])

    # ------------------------------------------------------------ figure
    # sized for the white area of a 10 in x 5.625 in Beamer slide
    plt.rcParams.update({
        "font.size": 15, "axes.labelsize": 15, "legend.fontsize": 14,
        "xtick.labelsize": 13, "ytick.labelsize": 13,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(8.5, 3.2))

    # Methods:
    # 1. Measured binding energies per nucleon from AME2020 (estimated '#' values excluded).
    # 2. Five-term SEMF fitted by linear least squares to total BE of nuclides with A >= 16.
    # 3. Grey: every measured nuclide; black: most bound isobar at each A.
    # 4. Line: fitted SEMF evaluated at those most bound isobars, drawn for A >= 16 only.
    ax.scatter(A, bea, s=4, color="0.80", lw=0, label="All measured nuclides", zorder=1)
    ax.scatter(A[idx], bea[idx], s=10, color="black", lw=0,
               label="Most bound isobar (AME2020)", zorder=3)
    line = idx[A[idx] >= A_MIN_FIT]                 # draw the fit only where it was fitted
    ax.plot(A[line], BE_semf[line] / A[line],
            color="#0072B2", lw=2.2, label=f"SEMF fit ($A \\geq {A_MIN_FIT}$)", zorder=2)

    ax.set_xlabel("Mass number $A$")
    ax.set_ylabel("$BE/A$ (MeV)")
    ax.set_xlim(0, A.max() + 5)
    ax.set_ylim(0, 9.5)
    ax.legend(loc="lower right", handletextpad=0.3, markerscale=2)
    out = results_dir / "binding_energy_semf.pdf"
    out = results_dir / "binding_energy_semf.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
