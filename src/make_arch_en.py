"""Figures 1 and 2 of the paper: (C) the conditioned 3D U-Net, (D) the unrolled dual-domain cycles.
Numbers follow train.UNet3D / train_unroll.Unrolled with the GPU settings (width 96, rwidth 32, pwidth 16, K 3, G 32)."""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
plt.rcParams['font.family'] = 'DejaVu Sans'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures') + os.sep


def arr(ax, x0, y0, x1, y1, c='0.25', lw=1.3, ls='-', cs='arc3', hw=1.0):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle=f'-|>,head_width={0.25*hw},head_length={0.5*hw}', color=c, lw=lw, ls=ls,
                                                        connectionstyle=cs, shrinkA=0, shrinkB=0))


def rbox(ax, x, y, w, h, t, fc, fs=8.5, ec='0.35', lw=0.9, bold=False, tc='black'):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.02,rounding_size=0.06', fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(x, y, t, ha='center', va='center', fontsize=fs, linespacing=1.3, fontweight='bold' if bold else 'normal', color=tc, zorder=4)


def tensor(ax, x, yc, ch, S, fc, label_top=None, label_side=None, scale=1.0):
    """feature map drawn as a bar: height ~ spatial size, width ~ channels"""
    h = {17: 2.7, 20: 3.0, 10: 1.5, 5: 0.75}[S] * scale
    w = 0.08 + ch / 330
    ax.add_patch(Rectangle((x - w / 2, yc - h / 2), w, h, fc=fc, ec='0.25', lw=0.8))
    if label_top: ax.text(x, yc + h / 2 + 0.08, label_top, ha='center', va='bottom', fontsize=8)
    if label_side: ax.text(x - w / 2 - 0.06, yc - h / 2 + 0.02, label_side, ha='right', va='bottom', fontsize=7.5, color='0.35', rotation=90)
    return w, h


# =============================== (C) U-Net ===============================
fig, ax = plt.subplots(figsize=(15.8, 7.4)); ax.set_xlim(0, 15.8); ax.set_ylim(0, 7.4); ax.axis('off')
ax.text(0.1, 7.3, '', fontsize=12.5, fontweight='bold', va='top')
y1, y2, y3 = 4.95, 3.0, 1.75
H = {17: 2.7, 20: 3.0, 10: 1.5, 5: 0.75}
cB, cU, cS, cIn = '#9cc3e6', '#f2b8a0', '#ffffff', '#d9d9d9'
def bar(xl, yc, ch, S, fc, top=None, side=None):
    w = 0.1 + ch / 600; h = H[S]
    ax.add_patch(Rectangle((xl, yc - h / 2), w, h, fc=fc, ec='0.25', lw=0.8))
    if top: ax.text(xl + w / 2, yc + h / 2 + 0.07, top, ha='center', va='bottom', fontsize=8.5)
    if side: ax.text(xl - 0.05, yc - h / 2 + 0.02, side, ha='right', va='bottom', fontsize=7.5, color='0.35', rotation=90)
    return xl, xl + w
def lab(x, y, t, c, **k): ax.text(x, y, t, fontsize=7.3, color=c, linespacing=1.2, **k)
RED, GRN, BLU, PUR = '#c0392b', '#27864a', '#2f6db5', '#7a5aa8'
# input
l, r = bar(0.6, y1, 5, 17, cIn, '5', '17³')
ax.text(0.65, y1 - 1.5, 'input', ha='center', va='top', fontsize=8.5)
ax.text(0.65, y1 - 1.78, '1 measured E²\n2 measured mask\n3 valid mask\n4 resolution s\n5 sparse fill', ha='center', va='top', fontsize=7.2, linespacing=1.25)
arr(ax, r, y1, 1.55, y1); lab(1.15, y1 + 0.1, 'zero-pad\n→20³', '0.4', ha='center', va='bottom')
aL, aR = bar(1.55, y1, 96, 20, cB, '96', '20³')
# pool 1
bL, bR = bar(2.75, y2, 192, 10, cB, '192', '10³')
lab(((aL + aR) / 2 + bL) / 2, y2 + 0.07, 'avg\npool\n1/2', RED, ha='center', va='bottom')
ax.annotate('', (bL, y2), ((aL + aR) / 2, y1 - 1.5), arrowprops=dict(arrowstyle='-|>', color=RED, lw=1.3, connectionstyle='angle,angleA=-90,angleB=0', shrinkA=0, shrinkB=0))
cx0 = (bL + bR) / 2
cL, cR = bar(4.2, y3, 384, 5, cB, '384', '5³')
lab((cx0 + cL) / 2, y3 + 0.07, 'avg pool\n1/2', RED, ha='center', va='bottom')
ax.annotate('', (cL, y3), (cx0, y2 - 0.75), arrowprops=dict(arrowstyle='-|>', color=RED, lw=1.3, connectionstyle='angle,angleA=-90,angleB=0', shrinkA=0, shrinkB=0))
# up to level 2
u2L, u2R = bar(6.4, y2, 384, 10, cU); s2L, s2R = bar(u2R, y2, 192, 10, cS)
ax.text((u2L + s2R) / 2, y2 + 0.82, '384+192', ha='center', fontsize=8.5)
ax.annotate('', ((u2L + u2R) / 2, y2 - 0.75), (cR, y3), arrowprops=dict(arrowstyle='-|>', color=GRN, lw=1.3, connectionstyle='angle,angleA=0,angleB=-90', shrinkA=0, shrinkB=0))
lab((u2L + u2R) / 2 + 0.08, y3 + 0.25, 'upsample ×2', GRN, va='center')
arr(ax, bR, y2 + 0.45, (s2L + s2R) / 2, y2 + 0.45, c=BLU, lw=1.1); lab((bR + s2L) / 2, y2 + 0.52, 'copy and concatenate (skip connection)', BLU, ha='center')
d2L, d2R = bar(s2R + 0.6, y2, 192, 10, cB, '192')
arr(ax, s2R, y2, d2L, y2)
# up to level 1
u1L, u1R = bar(d2R + 1.0, y1, 192, 20, cU); s1L, s1R = bar(u1R, y1, 96, 20, cS)
ax.text((u1L + s1R) / 2, y1 + 1.57, '192+96', ha='center', fontsize=8.5)
ax.annotate('', ((u1L + u1R) / 2, y1 - 1.5), (d2R, y2), arrowprops=dict(arrowstyle='-|>', color=GRN, lw=1.3, connectionstyle='angle,angleA=0,angleB=-90', shrinkA=0, shrinkB=0))
lab((u1L + u1R) / 2 + 0.08, y2 + 0.25, 'upsample ×2', GRN, va='center')
arr(ax, aR, y1 + 1.2, (s1L + s1R) / 2, y1 + 1.2, c=BLU, lw=1.1); lab((aR + u1L) / 2, y1 + 1.27, 'copy and concatenate (skip connection)', BLU, ha='center')
d1L, d1R = bar(s1R + 0.6, y1, 96, 20, cB, '96')
arr(ax, s1R, y1, d1L, y1)
# head
oL, oR = bar(d1R + 1.1, y1, 1, 17, '#f6d18b', '1')
arr(ax, d1R, y1, oL, y1, c=PUR); lab((d1R + oL) / 2, y1 + 0.1, '1×1×1\nconv', PUR, ha='center', va='bottom')
ax.text(oR + 0.12, y1 + 0.35, 'output E² (17³)', ha='left', va='center', fontsize=9)
ax.text(oR + 0.12, y1 - 0.0, '• crop 20³ → 17³\n• Friedel symmetrisation\n• softplus: E² > 0', ha='left', va='top', fontsize=7.5, linespacing=1.4)
# conditioning
cy = 0.55
rbox(ax, 2.25, cy, 4.2, 0.62, '7 numbers: a/10, b/10, c/10 (Å), cos α, cos β, cos γ, B/10 (Å²)\n+ learned 32-d embedding of the space-group number', '#efe8f6', fs=7.0)
rbox(ax, 5.1, cy, 1.0, 0.5, '39 → MLP\n→ 64-d c', '#efe8f6', fs=7.5)
arr(ax, 4.35, cy, 4.6, cy, c=PUR)
xe = (d1L + d1R) / 2
ax.plot([5.6, xe], [cy, cy], color=PUR, lw=1.0, ls='--')
for (L, R), yy, S in (((aL, aR), y1, 20), ((bL, bR), y2, 10), ((cL, cR), y3, 5), ((d2L, d2R), y2, 10), ((d1L, d1R), y1, 20)):
    xx = (L + R) / 2; ax.plot([xx, xx], [cy, yy - H[S] / 2], color=PUR, lw=0.8, ls=':')
ax.text(xe + 0.15, cy, 'FiLM: h(1+γ)+β\nfrom cell and space group', fontsize=7.5, color=PUR, va='center')
# legend: block
lx, ly = 13.55, 2.3
ax.add_patch(FancyBboxPatch((lx - 0.1, ly - 1.85), 2.2, 3.7, boxstyle='round,pad=0.02,rounding_size=0.06', fc='#fafafa', ec='0.6', lw=0.8))
ax.text(lx + 1.0, ly + 1.62, 'blue block', ha='center', va='center', fontsize=8.5, fontweight='bold')
for i, t in enumerate(['conv 3×3×3', 'GroupNorm, SiLU', 'FiLM: h(1+γ)+β', 'conv 3×3×3', 'GroupNorm, SiLU']):
    yy = ly + 1.2 - i * 0.55
    rbox(ax, lx + 1.0, yy, 1.8, 0.36, t, '#e3eef9' if i != 2 else '#efe8f6', fs=7.5)
    if i: arr(ax, lx + 1.0, yy + 0.37, lx + 1.0, yy + 0.18, lw=0.9, hw=0.7)
ax.add_patch(Rectangle((lx, ly - 1.6), 0.18, 0.15, fc=cU, ec='0.3', lw=0.6)); ax.text(lx + 0.25, ly - 1.53, 'upsampled', fontsize=7, va='center')
ax.add_patch(Rectangle((lx + 1.1, ly - 1.6), 0.18, 0.15, fc=cS, ec='0.3', lw=0.6)); ax.text(lx + 1.35, ly - 1.53, 'copied', fontsize=7, va='center')
ax.text(15.75, 0.05, 'numbers: channels; bar height: grid size', ha='right', fontsize=7.5, color='0.4')
plt.savefig(OUT + 'arch_C_unet_en.png', dpi=320, bbox_inches='tight'); plt.close()

# =============================== (D) unrolled dual-domain ===============================
fig, ax = plt.subplots(figsize=(13.5, 8.6)); ax.set_xlim(0, 13.5); ax.set_ylim(0, 8.6); ax.axis('off')
ax.text(0.1, 8.5, '', fontsize=12.5, fontweight='bold', va='top')
# --- top strip: unrolling
ty = 7.35
rbox(ax, 0.85, ty, 1.3, 0.6, '3D U-Net\n(Fig. 1)', '#e3eef9', fs=8.5)
xs = [2.15, 5.15, 8.15, 11.15]
for k, x in enumerate(xs):
    ax.add_patch(Circle((x, ty), 0.3, fc='#f6d18b', ec='0.3', lw=0.9)); ax.text(x, ty, f'E$^{{({k})}}$', ha='center', va='center', fontsize=9.5)
    ax.text(x, ty - 0.45, f'loss ×{k + 1}', ha='center', va='top', fontsize=7.5, color='#c0392b')
    if k < 3:
        rbox(ax, x + 1.5, ty, 1.9, 0.6, f'cycle {k + 1}\n(see below)', '#fff3cf', fs=8.2, ec='#c9a030')
        arr(ax, x + 0.3, ty, x + 0.55, ty); arr(ax, x + 2.45, ty, x + 2.7, ty)
arr(ax, 1.5, ty, 1.85, ty)
ax.text(12.25, ty + 0.05, '→ E² of missing\n   reflections (output)', fontsize=8, va='center')
ax.text(6.75, 6.55, ''
        '', ha='center', fontsize=8, color='0.25')
ax.plot([0.2, 13.3], [6.25, 6.25], color='0.75', lw=0.8)
# --- bands
ax.add_patch(Rectangle((0.2, 3.55), 13.1, 2.5, fc='#eef5fc', ec='none'))
ax.add_patch(Rectangle((0.2, 0.75), 13.1, 2.6, fc='#fdf6e3', ec='none'))
ax.text(0.3, 5.95, 'reciprocal space (hkl, 17³ grid): intensities E²', fontsize=9, fontweight='bold', color='#2f5d8a', va='top')
ax.text(13.2, 0.85, 'real space (uvw, 32³ grid, periodic): Patterson map', fontsize=9, fontweight='bold', color='#8a6a10', va='bottom', ha='right')
ax.text(13.2, 5.95, 'inside cycle k', fontsize=9, fontweight='bold', ha='right', va='top', color='0.3')
yr, yp = 4.5, 2.25
G2 = '0.45'
def poly(xs, ys, c=G2):
    ax.plot(xs[:-1], ys[:-1], color=c, lw=0.9, ls='--'); arr(ax, xs[-2], ys[-2], xs[-1], ys[-1], c=c, lw=0.9, ls='--', hw=0.8)
ax.add_patch(Circle((0.85, yr), 0.33, fc='#f6d18b', ec='0.3')); ax.text(0.85, yr, 'E$^{(k)}$', ha='center', va='center', fontsize=10)
arr(ax, 0.85, yr - 0.33, 0.85, yp + 0.38, c='#b07a10'); ax.text(0.95, (yr + yp) / 2 + 0.05, 'place on 32³ grid\nFourier transform', fontsize=7.5, color='#8a6a10', va='center')
rbox(ax, 0.95, yp, 1.3, 0.75, 'Patterson map\nP(uvw)', '#fbe3a0', fs=8.5)
rbox(ax, 2.75, yp, 1.6, 0.75, 'input 2 ch\nP, max(P,0)\n(÷ origin peak)', '#ffffff', fs=7.3)
arr(ax, 1.6, yp, 1.95, yp)
px = 3.95
for i in range(4):
    ax.add_patch(Rectangle((px + i * 0.4, yp - 0.6), 0.27, 1.2, fc='#f2c46a' if i < 3 else '#e8a33a', ec='0.3', lw=0.7))
ax.text(px + 0.73, yp + 0.72, 'Patterson-space CNN', ha='center', fontsize=8.5, fontweight='bold')
ax.text(px + 0.73, yp - 0.68, '4 × conv 3×3×3 (16 ch)\nperiodic padding; 3rd layer dilated', ha='center', va='top', fontsize=7.2, linespacing=1.3)
arr(ax, 3.55, yp, px - 0.02, yp)
xp1 = 5.95
ax.add_patch(Circle((xp1, yp), 0.17, fc='white', ec='0.3')); ax.text(xp1, yp, '+', ha='center', va='center', fontsize=11)
arr(ax, px + 1.47, yp, xp1 - 0.17, yp); ax.text(5.6, yp + 0.08, 'ΔP', fontsize=8, ha='center', va='bottom')
poly([0.95, 0.95, xp1, xp1], [yp - 0.38, yp - 1.25, yp - 1.25, yp - 0.17]); ax.text(2.0, yp - 1.2, 'skip: P added', fontsize=7.2, color=G2, va='bottom')
xpos = 7.05
rbox(ax, xpos, yp, 1.2, 0.65, 'positivity\nmax(·, 0)', '#fbe3a0', fs=8.2)
arr(ax, xp1 + 0.17, yp, xpos - 0.6, yp)
arr(ax, xpos, yp + 0.33, xpos, yr - 0.3, c='#b07a10'); ax.text(xpos + 0.1, (yp + yr) / 2, 'inverse FT\nextract 17³', fontsize=7.5, color='#8a6a10', va='center')
rbox(ax, xpos, yr, 1.2, 0.6, 'projected E$_P$', '#fbe3a0', fs=8.3)
xin = 8.85
rbox(ax, xin, yr, 1.75, 1.05, 'input 5 ch\nE$_P$, E$^{(k)}$,\nmeasured & valid masks,\nresolution s', '#ffffff', fs=7.4)
arr(ax, xpos + 0.6, yr, xin - 0.875, yr)
cx = 10.15
for i in range(3):
    ax.add_patch(Rectangle((cx + i * 0.36, yr - 0.5), 0.25, 1.0, fc='#9cc3e6' if i < 2 else '#6fa3d6', ec='0.3', lw=0.7))
ax.text(cx + 0.48, yr - 0.62, 'correction CNN\n3 × conv 3×3×3 (32 ch)', ha='center', va='top', fontsize=7.2)
arr(ax, xin + 0.875, yr, cx - 0.02, yr)
xp2 = 11.55
ax.add_patch(Circle((xp2, yr), 0.17, fc='white', ec='0.3')); ax.text(xp2, yr, '+', ha='center', va='center', fontsize=11)
arr(ax, cx + 0.97, yr, xp2 - 0.17, yr); ax.text(11.25, yr + 0.08, 'ΔE', fontsize=8, ha='center', va='bottom')
poly([0.85, 0.85, xin, xin], [yr + 0.33, yr + 0.85, yr + 0.85, yr + 0.53]); ax.text(3.0, yr + 0.9, 'skip: E$^{(k)}$ as input', fontsize=7.2, color=G2, va='bottom')
poly([0.65, 0.65, xp2, xp2], [yr + 0.26, yr + 1.12, yr + 1.12, yr + 0.17]); ax.text(5.6, yr + 1.17, 'residual: added to E$^{(k)}$ (ΔE = 0 before training)', fontsize=7.2, color=G2, va='bottom')
rbox(ax, 12.65, yr, 1.15, 0.95, 'max(·,0)\nLaue averaging\nreset measured', '#e3eef9', fs=7.4)
arr(ax, xp2 + 0.17, yr, 12.07, yr)
ax.add_patch(Circle((12.65, yr - 1.15), 0.33, fc='#f6d18b', ec='0.3')); ax.text(12.65, yr - 1.15, 'E$^{(k+1)}$', ha='center', va='center', fontsize=9)
arr(ax, 12.65, yr - 0.48, 12.65, yr - 0.82)
# explanation
ax.text(6.75, 0.42, ''
        '', ha='center', fontsize=8, color='0.25')
ax.text(6.75, 0.12, '',
        ha='center', fontsize=8, color='0.25')
plt.savefig(OUT + 'arch_D_unrolled_en.png', dpi=320, bbox_inches='tight'); plt.close()
print('ok')
