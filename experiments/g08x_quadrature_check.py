"""Synthetic check of the split-half estimate of the signal part of the transport rotation (used in g08).

Two true covariances with a known rotation Q between them; each is measured `reps` times from m Gaussian returns.
Estimates of ||Q - I||_F^2: cross-window halves minus same-window halves; the inner product of the generators from
disjoint halves; and, for contrast, full-window value minus half the same-window value. The largest angle by the
same subtraction of mean squares. Writes results/g_geometry/g08_transport_scale/quadrature_check.txt.

    OMP_NUM_THREADS=1 python -m experiments.g08x_quadrature_check
"""
from experiments.g00_common import OUT
import numpy as np
from spdcov import airm, diagnostics as dg
rng = np.random.default_rng(0)
lines = []
def unit(n, size):
    g = dg.goe(n, size, rng); return g / np.sqrt((g*g).sum((-1,-2)))[:,None,None]
for n, m, reps, step in ((6, 400, 3000, 0.8), (6, 120, 3000, 0.8), (6, 60, 3000, 0.8), (6, 36, 4000, 0.5), (18, 140, 1500, 2.0), (18, 280, 1500, 1.5), (18, 70, 1500, 2.0)):
    a_true = dg.random_spd(n, rng, 1000.0)
    root = airm.sqrtm(a_true)
    b_true = airm.sym(root @ airm.expm(step * unit(n, 1)[0]) @ root)
    qt = dg.transport_rotation(a_true, b_true)
    true = float(((qt - np.eye(n))**2).sum()); tang = dg.rotation_angles(qt)[0]
    ra = dg.synthetic_returns(np.broadcast_to(a_true, (reps, n, n)), m, rng)
    rb = dg.synthetic_returns(np.broadcast_to(b_true, (reps, n, n)), m, rng)
    a1, a2 = dg.split_half(ra); b1, b2 = dg.split_half(rb)
    ok = dg.spd_mask(a1) & dg.spd_mask(a2) & dg.spd_mask(b1) & dg.spd_mask(b2)
    a1, a2, b1, b2 = a1[ok], a2[ok], b1[ok], b2[ok]
    Q = dg.transport_rotation
    size2 = lambda x, y: ((Q(x, y) - np.eye(n))**2).sum((-1,-2))
    ang2 = lambda x, y: dg.rotation_angles(Q(x, y))[:, 0]**2
    cross = np.mean([size2(a1,b2).mean(), size2(a2,b1).mean(), size2(a1,b1).mean(), size2(a2,b2).mean()])
    same = 0.5*(size2(a1,a2).mean()+size2(b1,b2).mean())
    ca = np.mean([ang2(a1,b2).mean(), ang2(a2,b1).mean()]); sa = 0.5*(ang2(a1,a2).mean()+ang2(b1,b2).mean())
    k1, k2 = dg.skew_part(Q(a1,b1)), dg.skew_part(Q(a2,b2))
    pm = (k1*k2).sum((-1,-2)).mean()
    full_a, full_b = 0.5*(a1+a2), 0.5*(b1+b2)
    obs = size2(full_a, full_b).mean()
    lines.append(f"n={n} m={m} step={step}: true size2 {true:.4f} (angle {np.degrees(tang):.1f} deg); same-window noise {same:.4f}; cross-same {cross-same:.4f} (ratio {(cross-same)/true:.3f}); "
          f"product-moment {pm:.4f} (ratio {pm/true:.3f}); full-window observed {obs:.4f}, obs - same/2 = {obs-same/2:.4f} (ratio {(obs-same/2)/true:.3f}); "
          f"angle: quadrature {np.degrees(np.sqrt(max(ca-sa,0))):.1f} deg, noise {np.degrees(np.sqrt(sa)):.1f}, cross {np.degrees(np.sqrt(ca)):.1f}")
(OUT / "g08_transport_scale").mkdir(parents=True, exist_ok=True)
(OUT / "g08_transport_scale" / "quadrature_check.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
