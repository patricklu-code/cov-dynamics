"""Per-fold look at fitted variants: hyperparameters, training and test loss, coefficients (development only)."""
import json, sys, numpy as np
from experiments import r3_stein_common as c
from spdcov import steinfit as sf
cfg = sys.argv[1]; names = sys.argv[2:]
sc = c.score_config(cfg, names + ["ls_k"], n_boot=200)
np.set_printoptions(linewidth=220, precision=3, suppress=True)
for n in names:
    d = json.load(open(c.FDIR / cfg / f"{n}.json"))["per_fold"]
    print("==", cfg, n)
    for i, f in enumerate(d):
        p = sc["fold_pos"][i]
        a = np.array(f["a"]); la = np.array(f["ls_a"])
        w = sf.implied_weights(a); wl = sf.implied_weights(la)
        print(f" fold {i:2d} h {f['h']} it {f.get('n_iter')} train {f['train_loss']:.3f} (ls {f['train_loss_ls']:.3f}) test {sc['per'][n]['qlike'][p].mean():.3f} (ls_k {sc['per']['ls_k']['qlike'][p].mean():.3f}; fin {sc['per']['fin_riem_ar']['qlike'][p].mean():.3f})"
              f" b {np.round(f.get('b', [0]),3)} ls_b {np.round(f.get('ls_b',[0]),3)} a0..3 {a[:4].round(3)} ls {la[:4].round(3)} w0 {w[0]:.3f}/{wl[0]:.3f} sum|a| {np.abs(a).sum():.2f}/{np.abs(la).sum():.2f}")
