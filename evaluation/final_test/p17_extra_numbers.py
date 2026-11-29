"""
p17_extra_numbers.py — numbers of the thesis (kernel adapter) that the analyses p14, p10, p11 and p15 do not
produce. Reads results_final/ (p13) and writes results_final/analysis/extra_numbers.md and .json

  1. means of all metrics by method and text, references included
  2. fixed preset: RMS-cos and MSS of adapter and retrieval against the fixed preset and the random preset of any
     category (Wilcoxon, Holm over the 12 comparisons per metric: 2 methods x 2 references x 3 texts)
  3. share of retrieved presets in the true category, by text
  4. how often the search returns the fixed preset; number of distinct presets; share of the five most frequent
  5. retrieval only against the random preset of the category (score and MSS, Holm over 3)
  6. experience: Kruskal-Wallis of the score by experience level (guided and free, three methods)
  7. position of the right audio among the 122 test audio embeddings, for the raw and the adapted sentence
Usage: python p17_extra_numbers.py
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, kruskal

import config as K

R2 = K.RISULTATI.rstrip("/") + "_final"
OUT = os.path.join(R2, "analysis")
os.makedirs(OUT, exist_ok=True)
TESTI = ["algoritmica", "guidata", "libera"]
METRICHE = ["sim_audio", "MSS", "wMFCC", "SOT", "RMS_cosine", "MSE_param", "CLAP_testo"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); c = 0.0
    for j, i in enumerate(o):
        c = max(c, min(1.0, (m - j) * p[i])); adj[i] = c
    return adj


def main():
    t = pd.read_json(os.path.join(R2, "test.jsonl"), lines=True)
    q = pd.read_json(os.path.join(R2, "random_any_category.jsonl"), lines=True)
    fi = pd.read_json(os.path.join(R2, "fixed_preset.jsonl"), lines=True)
    prompt = json.load(open(os.path.join(R2, "prompt_test.json")))
    cat_vera = {p["nome"]: p["categoria_vera"] for p in prompt}
    esp = {p["nome"]: p["esperienza"] for p in prompt}
    ris, L = {}, ["# Extra numbers with the kernel adapter (p17)", ""]

    # 1. means
    per = t.groupby(["testo", "metodo", "nome"])[METRICHE].mean().reset_index()
    med = per.groupby(["testo", "metodo"])[METRICHE].mean()
    rif = {"random preset, any category": q.groupby("nome")[METRICHE[:-1]].mean().mean(),
           "random preset of the category": t[t.metodo == "casuale_categoria"].groupby("nome")[METRICHE[:-1]].mean().mean(),
           "fixed preset": fi[[m for m in METRICHE[:-1] if m in fi]].mean()}
    L += ["## 1. Means", "", med.round(4).to_string(), "", pd.DataFrame(rif).T.round(4).to_string(), ""]
    ris["medie"] = {f"{a}|{b}": v for (a, b), v in med.round(4).T.to_dict().items()}
    ris["riferimenti"] = {k: v.round(4).to_dict() for k, v in rif.items()}

    # 2. fixed preset and random preset of any category
    qa = q.groupby("nome")[["RMS_cosine", "MSS"]].mean()
    fv = fi.iloc[0] if len(fi) == 1 else fi.mean(numeric_only=True)
    for m in ("RMS_cosine", "MSS"):
        righe = []
        for testo in TESTI:
            for met in ("adapter", "retrieval"):
                v = per[(per.testo == testo) & (per.metodo == met)].set_index("nome")[m]
                for nome_r, r in (("fixed preset", pd.Series(fv[m], index=v.index)), ("random any", qa[m].loc[v.index])):
                    d = v - r
                    righe.append({"testo": testo, "metodo": met, "rif": nome_r, "diff": d.mean(), "p": wilcoxon(d).pvalue})
        ph = holm([r["p"] for r in righe])
        for r, p_ in zip(righe, ph):
            r["p_holm"] = p_
        df = pd.DataFrame(righe)
        L += [f"## 2. {m} against the fixed preset and the random preset of any category (Holm over 12)", "", df.round(4).to_string(index=False), ""]
        ris[f"fisso_{m}"] = df.round(5).to_dict(orient="records")

    # 3-4. search
    import engine as M
    b = M.carica_tutto(plugin=False)
    sr = t[t.metodo == "solo_retrieval"].copy()
    sr["cat_rec"] = sr.recuperato.map(lambda n: b.pool_categories.get(n, ""))
    sr["cat_vera"] = sr.nome.map(cat_vera)
    quota = sr.assign(ok=sr.cat_rec == sr.cat_vera).groupby("testo").ok.mean()
    fisso_nome = fi["preset"].iloc[0] if "preset" in fi else None
    conta = sr.recuperato.value_counts()
    ris["categoria_giusta"] = quota.round(4).to_dict()
    ris["ricerca"] = {"preset_fisso": fisso_nome, "volte_preset_fisso": int((sr.recuperato == fisso_nome).sum()) if fisso_nome else None,
                      "n_ricerche": int(len(sr)), "preset_diversi": int(conta.size),
                      "quota_primi_5": float(conta.head(5).sum() / len(sr)), "primi_5": conta.head(5).to_dict()}
    L += ["## 3. Category of the retrieved preset = true category", "", quota.round(3).to_string(), "",
          "## 4. Search", "", json.dumps(ris["ricerca"], ensure_ascii=False, indent=1), ""]

    # 5. retrieval only against the random preset of the category
    cc = t[t.metodo == "casuale_categoria"].groupby("nome")[["sim_audio", "MSS"]].mean()
    righe = []
    for testo in TESTI:
        v = per[(per.testo == testo) & (per.metodo == "solo_retrieval")].set_index("nome")
        c = cc.loc[v.index]
        s = (v.sim_audio - c.sim_audio) / (1 - c.sim_audio)
        righe.append({"testo": testo, "score": s.mean(), "p_score": wilcoxon(s).pvalue,
                      "dMSS": (v.MSS - c.MSS).mean(), "p_MSS": wilcoxon(v.MSS - c.MSS).pvalue})
    df = pd.DataFrame(righe); df["p_score_holm"] = holm(df.p_score); df["p_MSS_holm"] = holm(df.p_MSS)
    L += ["## 5. Retrieval only against the random preset of the category (Holm over 3)", "", df.round(4).to_string(index=False), ""]
    ris["solo_vs_categoria"] = df.round(5).to_dict(orient="records")

    # 6. experience
    righe = []
    for testo in ("guidata", "libera"):
        for met in ("diretta", "adapter", "retrieval"):
            v = per[(per.testo == testo) & (per.metodo == met)].set_index("nome")
            c = cc.loc[v.index]
            s = (v.sim_audio - c.sim_audio) / (1 - c.sim_audio)
            gr = [s[[esp[n] == e for n in s.index]].values for e in sorted(set(esp.values()))]
            righe.append({"testo": testo, "metodo": met, "p": kruskal(*[g for g in gr if len(g)]).pvalue})
    df = pd.DataFrame(righe)
    L += ["## 6. Experience (Kruskal-Wallis)", "", df.round(3).to_string(index=False), ""]
    ris["esperienza_p"] = [float(df.p.min()), float(df.p.max())]

    # 7. position of the text among the 122 audio embeddings
    from p06_adapter_selection import KernelAdapter
    kern = KernelAdapter(os.path.join(K.RISULTATI, "adapter_v2", "kernel_final.npz"))
    emb = np.load(os.path.join(K.ROOT, "model", "CLAP", "test122_audio_embeddings.npz"), allow_pickle=True)
    A = emb["A"] / np.linalg.norm(emb["A"], axis=1, keepdims=True)
    nomi_a = [str(n) for n in emb["names"]]
    pos = {}
    for testo in TESTI:
        frasi = [p["testi"][testo] for p in prompt]
        idx = [nomi_a.index(p["nome"]) for p in prompt]
        e = M.embedding_testo(b, frasi)
        for nome_v, z in (("grezzo", e), ("kernel", M.adatta(kern, e))):
            z = z.cpu().numpy(); S = z @ A.T
            g = S[np.arange(len(idx)), idx]
            r = 1 + (S > g[:, None]).sum(1) + ((np.abs(S - g[:, None]) <= 1e-9).sum(1) - 1) / 2
            pos[f"{testo}|{nome_v}"] = float(np.median(r))
    ris["posizione_testo_audio"] = pos
    L += ["## 7. Median position of the right audio among the 122 (sentence -> audio)", "", json.dumps(pos, indent=1), ""]

    open(os.path.join(OUT, "extra_numbers.md"), "w").write("\n".join(L) + "\n")
    json.dump(ris, open(os.path.join(OUT, "extra_numbers.json"), "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
