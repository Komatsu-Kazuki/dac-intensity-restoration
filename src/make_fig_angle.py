"""Fig. 3: CF success rate and map CC vs half opening angle, all test structures up to 600 A^3.
usage: python make_fig_angle.py [OUT.png]   (reads results/paper/)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from paper_tables import C
V = [('full', 'full data', 'k', 'o', '-'), ('zero', 'no fill', '0.5', 's', '--'), ('mem', 'MEM fill', '#c77a12', '^', ':'), ('sparse', 'sparse fill', '#2f8f52', 'v', '-.'), ('AI', 'network fill', '#2c6fbb', 'D', '-')]
A = [35, 45, 55, 65]; fig, ax = plt.subplots(2, 3, figsize=(11, 6.23), sharex=True)
for c, (s, t) in enumerate((('triclinic', 'triclinic'), ('monoclinic', 'monoclinic'), ('high', 'orthorhombic–cubic'))):
    A = [a for a in (35, 45, 55, 65) if (s, 0, a) in C]; D = [C[s, 0, a] for a in A]
    for v, lab, col, mk, ls in V:
        y = [100 * (d['full'] if v == 'full' else d['ok'][v]) for d in D]; e = [100 * np.sqrt(p / 100 * (1 - p / 100) / d['n']) for p, d in zip(y, D)]
        ax[0, c].errorbar(A, y, yerr=e if v == 'AI' else None, color=col, marker=mk, ls=ls, label=lab, capsize=3, ms=5, lw=1.6)
        if v != 'full': ax[1, c].plot(A, [d['cc'][v] for d in D], color=col, marker=mk, ls=ls, ms=5, lw=1.6)
    ax[0, c].set_title(f'{t}\nmissing: ' + ', '.join(f"{100 * d['miss']:.0f}%" for d in D) + '\n$n$ = ' + ', '.join(str(d['n']) for d in D), fontsize=9.5)
    ax[0, c].set_ylim(0, 100); ax[1, c].set_ylim(.45, 1.01); ax[1, c].set_xlabel('DAC half opening angle $α$ (°)'); ax[1, c].set_xticks((35, 45, 55, 65))
    for r in (0, 1): ax[r, c].grid(alpha=.25); [ax[r, c].spines[k].set_visible(False) for k in ('top', 'right')]
ax[0, 0].set_ylabel('① structures solved by CF (%)'); ax[1, 0].set_ylabel('② map CC with full-data map'); ax[0, 0].legend(fontsize=8.5, loc='lower right', frameon=False)
plt.tight_layout(); plt.savefig(sys.argv[1] if len(sys.argv) > 1 else 'fig3_angle.png', dpi=300)
