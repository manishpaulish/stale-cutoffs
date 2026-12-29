"""Does a "do not answer" cut-off set on one checkpoint stay valid on later ones?

Answer = option with the highest probability; confidence = that probability after normalising over the
four options. (--norm char repeats everything with log-probability per character.)
Cut-off = the most lenient confidence at which a 90% Clopper-Pearson upper bound on the error of the
answered questions is still within the limit, walking from strict to lenient in steps of 10 answers.
Calibration and test questions never overlap, also when the checkpoints differ.
"""
import argparse, glob, json, re
import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score
a = argparse.ArgumentParser(); a.add_argument("data"); a.add_argument("out"); a.add_argument("--norm", default="sum")
a.add_argument("--limits", type=float, nargs="*", default=[.1, .2, .3]); a.add_argument("--splits", type=int, default=500); a = a.parse_args()

def load(f):
    z = np.load(f); lp = z["lp"] / (z["chars"] if a.norm == "char" else 1)
    p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return dict(d=z["data"], ok=lp.argmax(1) == z["gold"], c=p.max(1), pg=p[np.arange(len(p)), z["gold"]])
def key(f): return 9e9 if "main" in f else int(re.search(r"step(\d+)", f)[1])
F = sorted(glob.glob(a.data + "/*.npz"), key=key); C = [load(f) for f in F]
name = ["final" if "main" in f else re.search(r"tokens(\d+)B", f)[1] + "B" for f in F]
D = ["sciq", "arc_easy", "obqa"]; R = dict(name=name, norm=a.norm, plain={}, reuse={}, n={d: int((C[0]["d"] == d).sum()) for d in D})
rng = np.random.default_rng(0)
def ci(fn, n, B=1000):
    v = [fn(rng.integers(0, n, n)) for _ in range(B)]; return [float(np.nanpercentile(v, q)) for q in (2.5, 97.5)]
for d in D:
    P = []
    for m in C:
        s = m["d"] == d; ok, c = m["ok"][s], m["c"][s]; n = len(ok)
        auc = lambda i: roc_auc_score(ok[i], c[i])
        b = np.clip((c * 10).astype(int), 0, 9); ece = sum(abs(ok[b == k].mean() - c[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any())
        P.append(dict(acc=float(ok.mean()), acc_ci=ci(lambda i: ok[i].mean(), n), conf=float(c.mean()), ece=float(ece), auroc=float(auc(np.arange(n))), auroc_ci=ci(auc, n)))
    R["plain"][d] = P
def cut(c, ok, lim):
    o = np.argsort(-c); e = np.cumsum(~ok[o]); best = np.inf
    for k in range(10, len(c) + 1, 10):
        x = e[k - 1]; ub = 1.0 if x == k else beta.ppf(.9, x + 1, k - x)
        if ub <= lim: best = c[o][k - 1]
        elif k >= 60 : break          # small samples cannot certify a tight limit, so the walk starts at 60
    return best
s = np.where(C[0]["d"] == "sciq")[0]
for lim in a.limits:
    E = np.full((len(C), len(C), len(D), a.splits), np.nan); V = np.zeros_like(E)
    for r in range(a.splits):
        p = rng.permutation(s); cal, te = p[:len(p) // 2], p[len(p) // 2:]
        for i, A in enumerate(C):
            t = cut(A["c"][cal], A["ok"][cal], lim)
            for j, B in enumerate(C):
                for k, d in enumerate(D):
                    q = te if d == "sciq" else np.where(B["d"] == d)[0]; m = B["c"][q] >= t; V[i, j, k, r] = m.mean()
                    if m.any(): E[i, j, k, r] = 1 - B["ok"][q][m].mean()
    cert = np.isfinite(E[np.arange(len(C)), np.arange(len(C)), 0]).mean(1)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore")
        R["reuse"][str(lim)] = dict(certified=cert.tolist(), err=np.nanmean(E, 3).tolist(), over=np.where(np.isnan(E).all(3), np.nan, np.nansum(E > lim, 3) / np.maximum(1, np.isfinite(E).sum(3))).tolist(), cover=V.mean(3).tolist(), lo=np.nanpercentile(E, 5, axis=3).tolist(), hi=np.nanpercentile(E, 95, axis=3).tolist())
json.dump(R, open(a.out, "w"))
np.set_printoptions(precision=3, suppress=True, linewidth=170); print("norm", a.norm, name, R["n"])
for d in D: print(d, *(f"\n  {n:>6} acc {p['acc']:.3f} conf {p['conf']:.3f} ece {p['ece']:.3f} auroc {p['auroc']:.3f} [{p['auroc_ci'][0]:.3f},{p['auroc_ci'][1]:.3f}]" for n, p in zip(name, R["plain"][d])))
for lim, x in R["reuse"].items():
    print("limit", lim, "certified in share of splits", np.round(x["certified"], 2))
    for k, d in enumerate(D): print(" error, set on row used on column,", d); print(np.array(x["err"])[:, :, k]); 
    print(" share answered, sciq"); print(np.array(x["cover"])[:, :, 0])
