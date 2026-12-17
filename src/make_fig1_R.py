"""Fig. 3 of the paper: median R(I) of the missing reflections as the network was improved
(lambda = 0.4959 A, half opening angle 35 deg, 1260 test structures). Values from Table 2 and RESULTS (peak model alone)."""
import os
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.environ.get('FIGDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures'))
cats = ['Triclinic', 'Monoclinic', 'Orthorh.', 'Tetragonal', 'Trigonal', 'Hexagonal', 'Cubic', 'All']
S = [('Patterson positivity', '#bdbdbd', [0.93, 0.82, 0.54, 0.34, 0.45, 0.38, 0.21, 0.58]),
     ('Patterson peak model', '#8c8c8c', [0.86, 0.68, 0.47, 0.31, 0.37, 0.34, 0.29, 0.49]),
     ('Unrolled (CPU, 1.6M)', '#a9cfe8', [0.59, 0.50, 0.37, 0.26, 0.38, 0.45, 0.22, 0.43]),
     ('Unrolled (GPU, 13M)', '#6baed6', [0.583, 0.489, 0.343, 0.255, 0.341, 0.360, 0.242, 0.394]),
     ('+ peak input', '#3182bd', [0.563, 0.428, 0.277, 0.182, 0.278, 0.271, 0.171, 0.317]),
     ('+ dual-domain + Laue', '#08519c', [0.50, 0.36, 0.23, 0.15, 0.22, 0.21, 0.19, 0.27])]
fig, ax = plt.subplots(figsize=(8, 3.77))
x = np.arange(len(cats)); bw = 0.13
for k, (lab, col, v) in enumerate(S):
    ax.bar(x + (k - 2.5) * bw, v, bw, color=col, label=lab)
ax.axhline(0.5, color='#d62728', ls='--', lw=1)
ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_ylim(0, 1.05)
ax.set_ylabel('Median R(I) on missing reflections')
ax.legend(ncol=3, fontsize=8, frameon=False, loc='upper right')
for s in ('top', 'right'): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig1_R_by_system.png'), dpi=300)
