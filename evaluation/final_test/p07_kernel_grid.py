"""
p07_kernel_grid.py — guidance scale s and restart time t* for the kernel adapter on the development set (after
p06: the kernel wins). Same procedure as p04 + p05, with the kernel fold adapters of p06. The 122 test sounds are
not used.

Cells for each development preset and text (algorithmic caption, rephrasing), one noise point per preset
(seed_di(index, 0), as in p04):
  adapter          embedding adapted with the fold kernel, s in GRIGLIA_S
  retrieval        search with the ADAPTED embedding for the closest preset of D_ref (the preset itself excluded),
                   restart from t* in GRIGLIA_TSTAR, s in GRIGLIA_S
  solo_retrieval   the retrieved preset as it is (reference)
Fixed before generating: the search uses the adapted embedding (the kernel ranks the presets far better than the raw
text embedding), and direct generation is unchanged (it does not use the adapter).

Choice: the rule of p05 (configuration with the highest mean; among those within one standard error, the smallest s).

Output in <results>/adapter_v2/: development_kernel.jsonl (resumable), kernel_parameters.json, development_kernel_grid.md
Usage: python p07_kernel_grid.py            everything (about 7 hours on a laptop CPU)
       python p07_kernel_grid.py --limit 2  first 2 presets only (quick run)
       python p07_kernel_grid.py --choice-only
Stops on battery power (--force to ignore).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import config as K
from p05_select_parameters import scegli, _md
from p06_adapter_selection import KernelAdapter, a_batteria

CAMPI = ("nome", "testo", "metodo", "s", "t_star")


def genera(out, limite):
    import torch
    import engine as M
    passi = json.load(open(K.CONTROLLO_PASSI))["n_passi"]
    b = M.carica_tutto()
    fmap = json.load(open(os.path.join(K.DIR_FOLD, "fold_map.json")))["fold_map"]
    dir_ad = os.path.join(K.RISULTATI, "adapter_v2")          # fold adapters of p06
    kern = {k: KernelAdapter(os.path.join(dir_ad, f"fold{k}_kernel.npz")) for k in range(K.N_FOLD)}
    prompt = json.load(open(K.PROMPT_SVILUPPO))[:limite]
    jl = os.path.join(out, "development_kernel.jsonl")
    fatte = M.chiavi_fatte(jl, CAMPI)
    S = K.GRIGLIA_S
    t0 = time.time()
    for i, p in enumerate(prompt):
        nome, ref = p["nome"], None
        for testo, frase in p["testi"].items():
            celle = [("adapter", s, 0.0) for s in S] + [("retrieval", s, ts) for ts in K.GRIGLIA_TSTAR for s in S]
            celle += [("solo_retrieval", None, 1.0)]
            mancanti = [c for c in celle if (nome, testo, *c) not in fatte]
            if not mancanti:
                continue
            if ref is None:
                ref, ref_emb = M.riferimento_sviluppo(b, nome)
            e_ad = M.adatta(kern[fmap[nome]], M.embedding_testo(b, [frase]))
            cat = M.categoria_dal_testo(frase)
            rec = M.recupera(b, e_ad.cpu().numpy()[0], cat, escludi=nome)
            x0 = M.rumore(b.spec.dim, K.seed_di(p["indice"], 0)).unsqueeze(0)
            gruppi = {}
            for m, s, ts in mancanti:
                if m != "solo_retrieval":
                    gruppi.setdefault((m, ts), []).append(s)
            uscite = {}
            for (m, ts), scale in gruppi.items():
                B = len(scale)
                xr = None
                if m == "retrieval":
                    xr = torch.from_numpy(M.C.encode_preset(b.spec, b.pool_params[rec])).unsqueeze(0).expand(B, -1)
                xs = M.genera(b.vf, e_ad, x0.expand(B, -1), scale, passi, t_star=ts, x_ret=xr)
                for s, x in zip(scale, xs):
                    uscite[(m, s, ts)] = x
            for m, s, ts in mancanti:
                preset = b.pool_params[rec] if m == "solo_retrieval" else M.a_preset(b, uscite[(m, s, ts)])
                q, _ = M.metriche_rapide(b, ref, ref_emb, M.C.render_preset(b.plugin, preset))
                M.aggiungi(jl, {"nome": nome, "testo": testo, "metodo": m, "s": s, "t_star": ts,
                                "categoria_testo": cat, "recuperato": rec if m != "adapter" else None,
                                "passi": passi, **q})
        dt = time.time() - t0
        print(f"  [{i + 1}/{len(prompt)}] {nome[:40]:40s} ({dt / 60:.1f} min)", flush=True)


def scelta(out):
    df = pd.read_json(os.path.join(out, "development_kernel.jsonl"), lines=True)
    passi = json.load(open(K.CONTROLLO_PASSI))["n_passi"]
    res = {"n_passi": passi, "forcing": K.FORCING, "adapter_variante": "kernel (p06)", "ricerca": "adattato",
           "n_preset_sviluppo": int(df["nome"].nunique())}
    md = ["# Development grid with the kernel adapter\n",
          f"{res['n_preset_sviluppo']} presets of D_ref, 2 texts each, {passi} RK4 steps, kernel fold adapters (p06). "
          "Rule of p05. Measure: audio-audio CLAP similarity with the reference.\n"]
    for metodo in ("adapter", "retrieval"):
        d = df[df["metodo"] == metodo]
        tab, migliore, sc = scegli(d)
        per_testo = {t: {"s": float(scegli(dt)[1]["s"]), "t_star": float(scegli(dt)[1]["t_star"])}
                     for t, dt in d.groupby("testo")}
        res[metodo] = {"s": float(sc["s"]), "t_star": float(sc["t_star"]), "media": float(sc["media"]),
                       "se": float(sc["se"]), "migliore_assoluta": {"s": float(migliore["s"]),
                       "t_star": float(migliore["t_star"]), "media": float(migliore["media"])},
                       "migliore_per_testo": per_testo}
        md += [f"\n## {metodo}\n", _md(tab), f"\n\nChoice: s = {sc['s']:g}"
               + (f", t* = {sc['t_star']:g}" if metodo == "retrieval" else "")
               + f" (mean {sc['media']:.4f} ± {sc['se']:.4f}). Best per text type: {per_testo}.\n"]
    rif = df[df["metodo"] == "solo_retrieval"].groupby("nome")["sim_audio"].mean()
    res["solo_retrieval_media"] = float(rif.mean())
    md.append(f"\nRetrieval only reference: {rif.mean():.4f} ± {rif.std(ddof=1) / np.sqrt(len(rif)):.4f}\n")
    json.dump(res, open(os.path.join(out, "kernel_parameters.json"), "w"), indent=1)
    open(os.path.join(out, "development_kernel_grid.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for o in ("--choice-only", "--force"):
        ap.add_argument(o, action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT = os.path.join(K.RISULTATI, "adapter_v2")
    os.makedirs(OUT, exist_ok=True)
    if not (a.limit or a.choice_only or a.force) and a_batteria():
        raise SystemExit("[STOP] Running on battery: connect the power adapter (or use --force).")
    if not a.choice_only:
        genera(OUT, a.limit)
    scelta(OUT)
