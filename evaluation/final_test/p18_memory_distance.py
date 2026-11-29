"""
p18_memory_distance.py — exploratory analysis: how far each test description is from the sentences in the memory of
the kernel adapter, and whether the distance goes with the score. Reads results_final/ and the final kernel.
Measures: similarity with the closest sentence in memory; effective number of weighted sentences (1 / sum w^2);
score against the random preset of any category of the adapter method, far and near halves of the free descriptions,
Spearman correlation. Output: results_final/analysis/memory_distance.md and .json
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
import config as K
import engine as M

R2 = K.RISULTATI.rstrip("/") + "_final"
b = M.carica_tutto(plugin=False)
d = np.load(os.path.join(K.RISULTATI, "adapter_v2", "kernel_final.npz"))
Tm = d["T"] / np.linalg.norm(d["T"], axis=1, keepdims=True); tau = float(d["tau"])
prompt = json.load(open(os.path.join(R2, "prompt_test.json")))
q = pd.read_json(os.path.join(R2, "random_any_category.jsonl"), lines=True).groupby("nome").sim_audio.mean()
t = pd.read_json(os.path.join(R2, "test.jsonl"), lines=True)
s = t[t.metodo == "adapter"].groupby(["testo", "nome"]).sim_audio.mean().reset_index()
s["score"] = (s.sim_audio - s.nome.map(q)) / (1 - s.nome.map(q)); s = s.set_index(["testo", "nome"]).score
righe = []
for testo in ("algoritmica", "guidata", "libera"):
    e = M.embedding_testo(b, [p["testi"][testo] for p in prompt]).cpu().numpy()
    S = e @ Tm.T; W = np.exp((S - S.max(1, keepdims=True)) / tau); W /= W.sum(1, keepdims=True)
    for p, m, n in zip(prompt, S.max(1), 1 / (W ** 2).sum(1)):
        righe.append({"testo": testo, "nome": p["nome"], "maxsim": float(m), "neff": float(n), "score": float(s[(testo, p["nome"])])})
D = pd.DataFrame(righe)
ris = {"mediane": D.groupby("testo")[["maxsim", "neff"]].median().round(4).to_dict()}
x = D[D.testo == "libera"]; lo = x.maxsim < x.maxsim.median()
r = spearmanr(x.maxsim, x.score)
ris["libera"] = {"score_lontane": float(x.score[lo].mean()), "score_vicine": float(x.score[~lo].mean()), "n": int(lo.sum()),
                 "mannwhitney_p": float(mannwhitneyu(x.score[lo], x.score[~lo]).pvalue),
                 "spearman": float(r.correlation), "spearman_p": float(r.pvalue)}
os.makedirs(os.path.join(R2, "analysis"), exist_ok=True)
json.dump(ris, open(os.path.join(R2, "analysis", "memory_distance.json"), "w"), indent=1)
open(os.path.join(R2, "analysis", "memory_distance.md"), "w").write("# Distance from the kernel memory (p18, exploratory)\n\n```\n" + json.dumps(ris, indent=1) + "\n```\n")
print(json.dumps(ris, indent=1))
