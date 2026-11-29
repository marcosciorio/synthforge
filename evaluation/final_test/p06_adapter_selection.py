"""
p06_adapter_selection.py — choice of the adapter form on the development set (the 122 test sounds are not used).

Arms (same folds as p02, seed 42; the adapter of each development preset has never seen that preset):
  attuale      affine map close to the identity (the fold adapters of p02)
  ridge        W = argmin sum ||W (t - t_mean) - (a - a_mean)||^2 + alpha ||W||^2,  b = a_mean - W t_mean
  procrustes   W = c R, R = U V^T from SVD(X^T Y) on the centred data, c = ||Y|| / ||X||,  b = a_mean - W t_mean
  kernel       g(t) = sum_i softmax(cos(t, t_i) / tau) a_k(i) over the training sentences (then normalised)

Hyper-parameters (alpha for the ridge, tau for the kernel): fixed grids; for each outer fold, inner 4-fold CV
grouped by preset on the training presets only. Rule, fixed before any generation: among the values with mean
cosine >= 0.55, the one with the lowest median rank.

Cells: a common generation configuration from the preliminary grid (p04, p05): adapter s = 2; retrieval s = 3,
t* = 0.5; retrieval only. The chosen form then gets its own grid (p07).

Measures per preset (mean over the two texts):
  sim         CLAP similarity with the reference
  dependence  sim of the right sound minus the mean sim of the sounds generated from the sentences of the other
              presets, against the same reference, same text and same arm
  dependence_cat  the same, with the other presets of the same category only
  MSS         check (right sound only)

RULE, fixed before any generation: an arm is a candidate if, for at least one method with generation (adapter or
retrieval), dependence improves significantly over the affine map (Wilcoxon, Holm over 9 = 3 arms x 3 methods) and
similarity does not get significantly worse for the same method. Among the candidates, the one with the largest
mean improvement in dependence (mean over adapter and retrieval) wins. The development texts are the captioner
caption and one rephrasing, not descriptions written by people.

Output in <results>/adapter_v2/: fold{k}_{arm}.pt|.npz, inner_cv.json, embedding_cv.md, cells.jsonl (resumable), emb/,
        development_v2.md and .json
Usage: python p06_adapter_selection.py --adapters-only    a few seconds, embeddings only (no model needed)
       python p06_adapter_selection.py                    everything (about 6 hours on a laptop CPU)
       python p06_adapter_selection.py --limit 2          first 2 presets only (quick run)
       python p06_adapter_selection.py --analysis-only    comparison only
Stops on battery power (--force to ignore; --limit and --adapters-only always run).
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
from scipy.stats import wilcoxon

import config as K

GRIGLIA = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]   # ridge alpha
GRIGLIA_TAU = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1]              # kernel temperature
SOGLIA_COS = 0.55
BRACCI = ["attuale", "ridge", "procrustes", "kernel"]
NUOVI = ["ridge", "procrustes", "kernel"]
CELLE = [("adapter", 2.0, 0.0), ("retrieval", 3.0, 0.5), ("solo_retrieval", None, 1.0)]
CAMPI = ("braccio", "nome", "testo", "metodo")


# ── 1. closed-form adapters ──────────────────────────────────────────────────

def norm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def dati():
    d = np.load(K.NPZ_ADAPTER, allow_pickle=True)
    T, A = norm(d["T"].astype(np.float64)), norm(d["A"].astype(np.float64))
    names = np.array([str(n) for n in d["names"]])
    preset = np.array(sorted(set(names)))
    P = np.stack([A[np.where(names == p)[0][0]] for p in preset])     # one audio per preset
    pos = np.searchsorted(preset, names)
    return T, names, preset, P, pos


def medie(T, pos, P, presets_tr):
    """Mean of the training sentences and of the training audio embeddings (one audio per preset)."""
    tr = np.isin(pos, presets_tr)
    return T[tr].mean(0), P[presets_tr].mean(0), tr


def fit_ridge(T, pos, P, presets_tr, alfa):
    """W, b in the TextAdapter form: z = normalize(t @ W.T + b)."""
    mt, ma, tr = medie(T, pos, P, presets_tr)
    X, Y = T[tr] - mt, P[pos[tr]] - ma
    B = np.linalg.solve(X.T @ X + alfa * np.eye(X.shape[1]), X.T @ Y)
    return B.T, ma - mt @ B


def fit_procrustes(T, pos, P, presets_tr):
    mt, ma, tr = medie(T, pos, P, presets_tr)
    X, Y = T[tr] - mt, P[pos[tr]] - ma
    U, _, Vt = np.linalg.svd(X.T @ Y)
    B = (U @ Vt) * (np.linalg.norm(Y) / np.linalg.norm(X))     # z = t @ B + b
    return B.T, ma - mt @ B


def kernel_z(Tq, Tm, Am, tau):
    """Weighted mean of the audio embeddings Am of the memory sentences Tm, weights softmax(cos / tau)."""
    L = Tq @ Tm.T / tau
    Wk = np.exp(L - L.max(1, keepdims=True))
    return norm((Wk / Wk.sum(1, keepdims=True)) @ Am)


def misura_z(z, pos, P, W=None, b=None):
    """On held-out sentences (already adapted): mean cosine with their audio and rank of their audio among all presets."""
    z = norm(z)
    S = z @ P.T
    g = S[np.arange(len(z)), pos]
    r = 1 + (S > g[:, None]).sum(1)
    G = z @ z.T
    return {"cos": float(g.mean()), "rango": float(np.median(r)), "R@10": float((r <= 10).mean()),
            "coppie": float((G.sum() - len(z)) / (len(z) * (len(z) - 1))),
            "||W-I||": float(np.linalg.norm(W - np.eye(len(W)))) if W is not None else np.nan,
            "||b||": float(np.linalg.norm(b)) if b is not None else np.nan}


def misura(W, b, T, pos, P):
    return misura_z(T @ W.T + b, pos, P, W, b)


def scegli(righe, chiave):
    """Rule fixed in advance: among the values with cosine >= SOGLIA_COS, the lowest median rank (if none passes the
    threshold, the highest cosine)."""
    ok = [x for x in righe if x["cos"] >= SOGLIA_COS]
    return (min(ok, key=lambda x: (x["rango"], x[chiave])) if ok else max(righe, key=lambda x: x["cos"]))[chiave]


def addestra(out):
    """Fold adapters (ridge, Procrustes, kernel) and embedding table; checks that the folds are those of p02."""
    import torch
    T, names, preset, P, pos = dati()
    perm = preset.copy()
    np.random.default_rng(42).shuffle(perm)
    folds = [np.searchsorted(preset, f) for f in np.array_split(perm, K.N_FOLD)]
    vecchia = json.load(open(os.path.join(K.DIR_FOLD, "fold_map.json")))["fold_map"]
    assert all(vecchia[preset[i]] == k for k, f in enumerate(folds) for i in f), "folds differ from p02"
    attuali = []
    for k in range(K.N_FOLD):
        ck = torch.load(os.path.join(K.DIR_FOLD, f"fold{k}.pt"), map_location="cpu", weights_only=False)["state_dict"]
        attuali.append((ck["W"].numpy().astype(float), ck["b"].numpy().astype(float)))
    rng = np.random.default_rng(7)
    mis = {n: [] for n in ("grezzo", "attuale", "ridge", "procrustes", "kernel")}
    scelte = []
    for k, f in enumerate(folds):
        tr = np.setdiff1d(np.arange(len(preset)), f)
        interni = np.array_split(rng.permutation(tr), 4)
        righe_a, righe_t = [], []
        for alfa in GRIGLIA:
            m = []
            for g in interni:
                W, b = fit_ridge(T, pos, P, np.setdiff1d(tr, g), alfa)
                fuori = np.isin(pos, g)
                m.append(misura(W, b, T[fuori], pos[fuori], P))
            righe_a.append({"alfa": alfa, **{c: float(np.mean([x[c] for x in m])) for c in ("cos", "rango")}})
        for tau in GRIGLIA_TAU:
            m = []
            for g in interni:
                dentro, fuori = np.isin(pos, np.setdiff1d(tr, g)), np.isin(pos, g)
                m.append(misura_z(kernel_z(T[fuori], T[dentro], P[pos[dentro]], tau), pos[fuori], P))
            righe_t.append({"tau": tau, **{c: float(np.mean([x[c] for x in m])) for c in ("cos", "rango")}})
        alfa, tau = scegli(righe_a, "alfa"), scegli(righe_t, "tau")
        scelte.append({"fold": k, "alfa": alfa, "tau": tau, "griglia_alfa": righe_a, "griglia_tau": righe_t})
        W, b = fit_ridge(T, pos, P, tr, alfa)
        Wp, bp = fit_procrustes(T, pos, P, tr)
        dentro, fuori = np.isin(pos, tr), np.isin(pos, f)
        args = (T[fuori], pos[fuori], P)
        mis["grezzo"].append(misura(np.eye(512), np.zeros(512), *args))
        mis["attuale"].append(misura(*attuali[k], *args))
        mis["ridge"].append(misura(W, b, *args))
        mis["procrustes"].append(misura(Wp, bp, *args))
        mis["kernel"].append(misura_z(kernel_z(T[fuori], T[dentro], P[pos[dentro]], tau), pos[fuori], P))
        for nome, (w_, b_) in (("ridge", (W, b)), ("procrustes", (Wp, bp))):
            torch.save({"state_dict": {"W": torch.from_numpy(w_.astype(np.float32)),
                                       "b": torch.from_numpy(b_.astype(np.float32))}, "dim": 512, "fold": k},
                       os.path.join(out, f"fold{k}_{nome}.pt"))
        np.savez(os.path.join(out, f"fold{k}_kernel.npz"), T=T[dentro].astype(np.float32),
                 A=P[pos[dentro]].astype(np.float32), tau=np.float32(tau))
    json.dump(scelte, open(os.path.join(out, "inner_cv.json"), "w"), indent=1)
    L = ["# Adapter forms: embedding measures (p02 folds, held-out sentences)", "",
         f"alpha per fold: {[x['alfa'] for x in scelte]}; tau per fold: {[x['tau'] for x in scelte]}. "
         f"Rank: position of the right audio among the {len(preset)} presets (chance about {len(preset) // 2}). "
         "Pairs: mean cosine between adapted sentences.", "",
         "| adapter | cos | median rank | R@10 | pairs | norm W-I | norm b |", "|---|---|---|---|---|---|---|"]
    for n, lst in mis.items():
        v = {c: np.nanmean([x[c] for x in lst]) if c.startswith("||") else np.mean([x[c] for x in lst]) for c in lst[0]}
        L.append(f"| {n} | {v['cos']:.3f} | {v['rango']:.1f} | {v['R@10']:.3f} | {v['coppie']:.3f} | "
                 f"{v['||W-I||']:.2f} | {v['||b||']:.2f} |")
    G = P @ P.T
    L.append(f"\nMean cosine between audio embeddings of different presets: {(G.sum() - len(P)) / (len(P) * (len(P) - 1)):.3f}")
    open(os.path.join(out, "embedding_cv.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    json.dump({n: {c: float(np.mean([x[c] for x in lst])) for c in lst[0]} for n, lst in mis.items()},
              open(os.path.join(out, "embedding_cv.json"), "w"), indent=1)


class KernelAdapter:
    """g(t) = sum_i softmax(cos(t, t_i) / tau) a_i over the memory sentences, then normalised."""
    def __init__(self, percorso):
        import torch
        C_ = K.C
        d = np.load(percorso)
        self.T = torch.from_numpy(d["T"]).to(C_.DEVICE)
        self.A = torch.from_numpy(d["A"]).to(C_.DEVICE)
        self.tau = float(d["tau"])

    def __call__(self, e):
        import torch
        w = torch.softmax((e.float() @ self.T.T) / self.tau, dim=-1)
        return torch.nn.functional.normalize(w @ self.A, dim=-1)


# ── 2. generation on the development set ─────────────────────────────────────

def genera(out, limite):
    import torch
    import engine as M
    passi = json.load(open(K.CONTROLLO_PASSI))["n_passi"]
    b = M.carica_tutto()
    fmap = json.load(open(os.path.join(K.DIR_FOLD, "fold_map.json")))["fold_map"]
    modelli = {"attuale": {k: M.carica_adapter(os.path.join(K.DIR_FOLD, f"fold{k}.pt")) for k in range(K.N_FOLD)}}
    for n in ("ridge", "procrustes"):
        modelli[n] = {k: M.carica_adapter(os.path.join(out, f"fold{k}_{n}.pt")) for k in range(K.N_FOLD)}
    modelli["kernel"] = {k: KernelAdapter(os.path.join(out, f"fold{k}_kernel.npz")) for k in range(K.N_FOLD)}
    prompt = json.load(open(K.PROMPT_SVILUPPO))[:limite]
    jl, npz = os.path.join(out, "cells.jsonl"), os.path.join(out, "emb")
    os.makedirs(npz, exist_ok=True)
    fatte = M.chiavi_fatte(jl, CAMPI)
    t0 = time.time()
    for i, p in enumerate(prompt):
        nome, ref = p["nome"], None
        for testo, frase in p["testi"].items():
            mancanti = [(br, *c) for br in BRACCI for c in CELLE if (br, nome, testo, c[0]) not in fatte]
            if not mancanti:
                continue
            if ref is None:
                ref, ref_emb = M.riferimento_sviluppo(b, nome)
                np.save(os.path.join(npz, f"rif_{p['indice']}.npy"), ref_emb)
            e = M.embedding_testo(b, [frase])
            cat = M.categoria_dal_testo(frase)
            x0 = M.rumore(b.spec.dim, K.seed_di(p["indice"], 0)).unsqueeze(0)
            for br, met, s, ts in mancanti:
                e_ad = M.adatta(modelli[br][fmap[nome]], e)
                rec = M.recupera(b, e_ad.cpu().numpy()[0], cat, escludi=nome)
                if met == "solo_retrieval":
                    preset = b.pool_params[rec]
                else:
                    xr = None
                    if met == "retrieval":
                        xr = torch.from_numpy(M.C.encode_preset(b.spec, b.pool_params[rec])).unsqueeze(0)
                    preset = M.a_preset(b, M.genera(b.vf, e_ad, x0, [s], passi, t_star=ts, x_ret=xr)[0])
                gen = M.C.render_preset(b.plugin, preset)
                q, g = M.metriche_rapide(b, ref, ref_emb, gen)
                np.save(os.path.join(npz, f"{br}_{met}_{testo}_{p['indice']}.npy"), g)     # first the vector, then the row
                M.aggiungi(jl, {"braccio": br, "nome": nome, "indice": p["indice"], "testo": testo, "metodo": met,
                                "categoria": b.pool_categories.get(nome, ""), "recuperato": None if met == "adapter" else rec,
                                "passi": passi, **q})
        dt = time.time() - t0
        print(f"  [{i + 1}/{len(prompt)}] {nome[:40]:40s} ({dt / 60:.1f} min)", flush=True)


# ── 3. comparison ────────────────────────────────────────────────────────────

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); c = 0.0
    for j, i in enumerate(o):
        c = max(c, min(1.0, (m - j) * p[i])); adj[i] = c
    return adj


def rango_medio(v, i):
    """Rank (1 = first) of element i, ties counted as half."""
    return 1 + (v > v[i] + 1e-6).sum() + ((np.abs(v - v[i]) <= 1e-6).sum() - 1) / 2


def wil(d):
    d = np.asarray(d, float)
    return 1.0 if not np.any(d) else float(wilcoxon(d).pvalue)


def analisi(out):
    R = [json.loads(x) for x in open(os.path.join(out, "cells.jsonl"))]
    nomi = sorted({r["nome"] for r in R}); ind = {r["nome"]: r["indice"] for r in R}; cat = {r["nome"]: r["categoria"] for r in R}
    testi = sorted({r["testo"] for r in R})
    em = os.path.join(out, "emb")
    Rif = norm(np.stack([np.load(os.path.join(em, f"rif_{ind[n]}.npy")) for n in nomi]))
    riga = {(r["braccio"], r["nome"], r["testo"], r["metodo"]): r for r in R}
    C_ = np.array([cat[n] for n in nomi])
    tab = {}
    for br in BRACCI:
        for met, _, _ in CELLE:
            sim, mss, dip, dipc, rk = [np.full((len(nomi), len(testi)), np.nan) for _ in range(5)]
            for j, t in enumerate(testi):
                G = norm(np.stack([np.load(os.path.join(em, f"{br}_{met}_{t}_{ind[n]}.npy")) for n in nomi]))
                S = Rif @ G.T                                             # [reference, sentence]
                for i, n in enumerate(nomi):
                    sim[i, j] = S[i, i]; mss[i, j] = riga[(br, n, t, met)]["MSS"]
                    altri = np.arange(len(nomi)) != i
                    if altri.any():
                        dip[i, j] = S[i, i] - S[i, altri].mean(); rk[i, j] = rango_medio(S[i], i)
                    stessa = altri & (C_ == C_[i])
                    if stessa.sum() >= 3:
                        dipc[i, j] = S[i, i] - S[i, stessa].mean()
            tab[(br, met)] = {"sim": sim.mean(1), "MSS": mss.mean(1), "dip": dip.mean(1), "dipc": dipc.mean(1), "rk": rk.mean(1)}
    L = ["# Adapter forms on the development set", "",
         f"{len(nomi)} presets of D_ref, texts {testi}, mean per preset. Generated by p06; rules written in the script "
         "before any generation. Dependence: similarity of the right sound minus the mean over the sounds of the other "
         "sentences (dep. cat.: same category only).", "",
         "| method | arm | sim | MSS | dependence (p) | dep. cat. (p) | median rank |", "|---|---|---|---|---|---|---|"]
    for met, _, _ in CELLE:
        for br in BRACCI:
            t = tab[(br, met)]
            dc = t["dipc"][~np.isnan(t["dipc"])]
            L.append(f"| {met} | {br} | {t['sim'].mean():.4f} | {t['MSS'].mean():.3f} | {np.nanmean(t['dip']):+.4f} "
                     f"({wil(t['dip'][~np.isnan(t['dip'])]):.4f}) | {dc.mean() if len(dc) else np.nan:+.4f} "
                     f"({wil(dc) if len(dc) else 1:.4f}) | {np.nanmedian(t['rk']):.1f} |")
    L += ["", "## New arms against the affine map (Holm over 9 = 3 arms x 3 methods, per measure)", "",
          "| arm | method | d sim | p Holm | d dependence | p Holm | d MSS | p |", "|---|---|---|---|---|---|---|---|"]
    chiavi = [(br, m) for br in NUOVI for m, _, _ in CELLE]
    ris = {"sim": {}, "dip": {}}
    for mis in ("sim", "dip"):
        d = [tab[(br, m)][mis] - tab[("attuale", m)][mis] for br, m in chiavi]
        ph = holm([wil(x[~np.isnan(x)]) for x in d])
        for (br, m), x, p_ in zip(chiavi, d, ph):
            ris[mis][f"{br}|{m}"] = (float(np.nanmean(x)), float(p_))
    for br, m in chiavi:
        dm = tab[(br, m)]["MSS"] - tab[("attuale", m)]["MSS"]
        k_ = f"{br}|{m}"
        L.append(f"| {br} | {m} | {ris['sim'][k_][0]:+.4f} | {ris['sim'][k_][1]:.4f} | {ris['dip'][k_][0]:+.4f} | "
                 f"{ris['dip'][k_][1]:.4f} | {dm.mean():+.3f} | {wil(dm):.4f} |")
    candidati = {}
    for br in NUOVI:
        ok = [m for m in ("adapter", "retrieval") if ris["dip"][f"{br}|{m}"][0] > 0 and ris["dip"][f"{br}|{m}"][1] < 0.05
              and not (ris["sim"][f"{br}|{m}"][0] < 0 and ris["sim"][f"{br}|{m}"][1] < 0.05)]
        if ok:
            candidati[br] = float(np.mean([ris["dip"][f"{br}|{m}"][0] for m in ("adapter", "retrieval")]))
    vince = max(candidati, key=candidati.get) if candidati else None
    ris["candidati"], ris["vince"] = candidati, vince
    L += ["", "**Outcome (rule fixed in advance):** "
          + (f"winner: {vince} (candidates: {', '.join(f'{k} {v:+.4f}' for k, v in candidati.items())})." if vince
             else "negative: the affine map is kept.")]
    if len(nomi) < K.N_SVILUPPO:
        L.append(f"\nWARNING: only {len(nomi)} presets out of {K.N_SVILUPPO}: outcome not valid.")
    # check: regenerated affine map against the p04 cells (the synthesizer is not fully deterministic)
    vecchie = {}
    for x in (json.loads(r) for r in open(K.SVILUPPO_JSONL)):
        for m, s, ts in CELLE:
            if x["metodo"] == m and x["s"] == s and abs(x["t_star"] - ts) < 1e-9:
                vecchie[(x["nome"], x["testo"], m)] = x["sim_audio"]
    d = [riga[("attuale", n, t, m)]["sim_audio"] - vecchie[(n, t, m)] for n in nomi for t in testi for m, _, _ in CELLE
         if (n, t, m) in vecchie]
    L.append(f"\nCheck: regenerated affine map minus p04, mean difference {np.mean(d):+.4f}, max absolute {np.max(np.abs(d)):.4f}.")
    open(os.path.join(out, "development_v2.md"), "w").write("\n".join(L) + "\n")
    json.dump(ris, open(os.path.join(out, "development_v2.json"), "w"), indent=1)
    print("\n".join(L))


def a_batteria():
    try:
        return "AC Power" not in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    except OSError:
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for o in ("--adapters-only", "--analysis-only", "--force"):
        ap.add_argument(o, action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT = os.path.join(K.RISULTATI, "adapter_v2")
    os.makedirs(OUT, exist_ok=True)
    if not (a.limit or a.adapters_only or a.analysis_only or a.force) and a_batteria():
        raise SystemExit("[STOP] Running on battery: connect the power adapter (or use --force).")
    if a.analysis_only:
        analisi(OUT)
    else:
        addestra(OUT)
        if not a.adapters_only:
            genera(OUT, a.limit)
            analisi(OUT)
