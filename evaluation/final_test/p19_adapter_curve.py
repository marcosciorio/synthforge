"""
p19_adapter_curve.py — learning curve of the kernel adapter (exploratory): median position of the right audio among
the 575 presets of D_ref, with only part of the training presets in memory. Same 5 folds as p02 (seed 42), tau =
final tau; for fractions < 1, three random draws per fold (seed 0).
Output: results_final/analysis/adapter_curve.md and .json
"""
import json, os
import numpy as np
import config as K
from p06_adapter_selection import dati, kernel_z, misura_z

T, names, preset, P, pos = dati()
tau = float(np.load(os.path.join(K.RISULTATI, "adapter_v2", "kernel_final.npz"))["tau"])
perm = preset.copy(); np.random.default_rng(42).shuffle(perm)
folds = [np.searchsorted(preset, f) for f in np.array_split(perm, K.N_FOLD)]
rng = np.random.default_rng(0); ris = []
for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
    m = []
    for rep in range(3 if frac < 1 else 1):
        for f in folds:
            tr = np.setdiff1d(np.arange(len(preset)), f); tr = rng.choice(tr, int(round(frac * len(tr))), replace=False)
            dentro, fuori = np.isin(pos, tr), np.isin(pos, f)
            m.append(misura_z(kernel_z(T[fuori], T[dentro], P[pos[dentro]], tau), pos[fuori], P))
    ris.append({"frazione": frac, "preset_in_memoria": int(round(frac * 460)), **{c: float(np.mean([x[c] for x in m])) for c in ("cos", "rango", "R@10")}})
out = os.path.join(K.RISULTATI.rstrip("/") + "_final", "analysis")
os.makedirs(out, exist_ok=True)
json.dump({"tau": tau, "curva": ris}, open(os.path.join(out, "adapter_curve.json"), "w"), indent=1)
open(os.path.join(out, "adapter_curve.md"), "w").write("# Learning curve of the kernel adapter (p19)\n\n" + "\n".join(
    f"- {r['preset_in_memoria']} presets: rank {r['rango']:.1f}, top 10 {100*r['R@10']:.1f}%, cosine {r['cos']:.3f}" for r in ris) + "\n")
print(open(os.path.join(out, "adapter_curve.md")).read())
