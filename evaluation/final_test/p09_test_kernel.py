"""
p09_test_kernel.py — the 122 sounds of D_test with the kernel adapter, in a single run.

1. Final kernel adapter: memory = all 3759 sentences of D_ref with their audio embeddings; tau chosen with the rule
   of p06 (5-fold CV grouped by preset on all 575 presets, the same folds as p02: among the values of tau with
   cosine >= 0.55, the lowest median rank). Saved as results/adapter_v2/kernel_final.npz; the SynthForge server
   reads a copy of this file (model/kaggle_training_cfm/adapter_kernel.npz).
2. For each sound and each text (algorithmic, guided, free), with the parameters of p07 (kernel_parameters.json):
     adapter         embedding adapted with the kernel, s_adapter, K_SEED_TEST seeds
     retrieval       closest preset of D_ref to the adapted embedding, restart from t*, s_retrieval, K seeds
     solo_retrieval  the retrieved preset as it is
   Same seeds, rendering procedure and metrics as p08. Direct generation, the reference and the random presets do
   not depend on the adapter and are taken from p08 (results/test.jsonl), see p13.

Output: results/adapter_v2/kernel_test.jsonl (resumable), kernel_final.npz, kernel_final_cv.json
Usage: python p09_test_kernel.py                  everything (about 5 hours on a laptop CPU)
       python p09_test_kernel.py --limit 2        first 2 sounds only (quick run)
       python p09_test_kernel.py --adapter-only
Stops on battery power (--force to ignore).
"""
import argparse
import json
import os
import time

import numpy as np

import config as K
from p08_test_base import preset_vero, misura
from p06_adapter_selection import (GRIGLIA_TAU, KernelAdapter, a_batteria, dati, kernel_z, misura_z, scegli)

CAMPI = ("nome", "testo", "metodo", "k")
DIR_V2 = os.path.join(K.RISULTATI, "adapter_v2")


def adapter_finale(out):
    T, names, preset, P, pos = dati()
    perm = preset.copy()
    np.random.default_rng(42).shuffle(perm)
    folds = [np.searchsorted(preset, f) for f in np.array_split(perm, K.N_FOLD)]
    righe = []
    for tau in GRIGLIA_TAU:
        m = []
        for f in folds:
            dentro, fuori = ~np.isin(pos, f), np.isin(pos, f)
            m.append(misura_z(kernel_z(T[fuori], T[dentro], P[pos[dentro]], tau), pos[fuori], P))
        righe.append({"tau": tau, **{c: float(np.mean([x[c] for x in m])) for c in ("cos", "rango", "R@10", "coppie")}})
    tau = scegli(righe, "tau")
    np.savez(os.path.join(out, "kernel_final.npz"), T=T.astype(np.float32), A=P[pos].astype(np.float32),
             tau=np.float32(tau))
    json.dump({"tau": tau, "griglia": righe, "n_frasi": int(len(T)), "n_preset": int(len(preset))},
              open(os.path.join(out, "kernel_final_cv.json"), "w"), indent=1)
    print(f"[OK] final kernel: tau = {tau}, {len(T)} sentences of {len(preset)} presets")
    for r in righe:
        print(f"   tau {r['tau']:<6} cos {r['cos']:.3f}  rank {r['rango']:.1f}  R@10 {r['R@10']:.3f}  pairs {r['coppie']:.3f}")


def test(out, limite):
    import soundfile as sf
    import torch
    import engine as M
    from config import C
    P = json.load(open(os.path.join(DIR_V2, "kernel_parameters.json")))
    passi = P["n_passi"]
    b = M.carica_tutto()
    kern = KernelAdapter(os.path.join(out, "kernel_final.npz"))
    prompt = json.load(open(K.PROMPT_TEST))[:limite]
    jl = os.path.join(out, "kernel_test.jsonl")
    fatte = M.chiavi_fatte(jl, CAMPI)
    seeds = list(range(K.K_SEED_TEST))
    comuni = {"passi": passi, "variante_adapter": "kernel"}
    metodi = ["adapter", "retrieval"]
    t0 = time.time()
    for i, p in enumerate(prompt):
        nome = p["nome"]
        testi = [t for t in p["testi"] if not (all((nome, t, m, k) in fatte for m in metodi for k in seeds)
                                             and (nome, t, "solo_retrieval", -1) in fatte)]
        if testi:
            ref, sr = sf.read(p["wav"], dtype="float32")
            ref = C._to_mono(ref)
            assert sr == C.RENDER_SR, f"{nome}: sr {sr}"
            ref_emb = M.emb_audio(b, ref)
            x_vero = C.encode_preset(b.spec, preset_vero(nome))
        for testo in testi:
            frase = p["testi"][testo]
            e_raw = M.embedding_testo(b, [frase])
            e_raw_np = e_raw.cpu().numpy()[0]
            e_ad = M.adatta(kern, e_raw)
            cat = M.categoria_dal_testo(frase)
            rec = M.recupera(b, e_ad.cpu().numpy()[0], cat)
            x_ret = C.encode_preset(b.spec, b.pool_params[rec])
            X0 = torch.stack([M.rumore(b.spec.dim, K.seed_di(p["indice"], k)) for k in seeds])
            uscite = {
                "adapter": M.genera(b.vf, e_ad, X0, P["adapter"]["s"], passi),
                "retrieval": M.genera(b.vf, e_ad, X0, P["retrieval"]["s"], passi, t_star=P["retrieval"]["t_star"],
                                      x_ret=torch.from_numpy(x_ret).unsqueeze(0).expand(len(seeds), -1)),
            }
            info = {"categoria_testo": cat, "recuperato": rec, "ricerca": "adattato"}

            def scrivi(metodo, k, base, clap, extra):
                M.aggiungi(jl, {"nome": nome, "testo": testo, "metodo": metodo, "k": k, **base, "CLAP_testo": clap,
                                **extra, **comuni})

            if (nome, testo, "solo_retrieval", -1) not in fatte:
                base, clap = misura(b, ref, ref_emb, C.render_preset(b.plugin, b.pool_params[rec]), x_vero, x_ret,
                                    {testo: e_raw_np})
                scrivi("solo_retrieval", -1, base, clap[testo], info)
            for metodo, xs in uscite.items():
                for k, x in zip(seeds, xs):
                    if (nome, testo, metodo, k) in fatte:
                        continue
                    preset = M.a_preset(b, x)
                    base, clap = misura(b, ref, ref_emb, C.render_preset(b.plugin, preset), x_vero, x,
                                        {testo: e_raw_np})
                    scrivi(metodo, k, base, clap[testo], {**info, "preset": {n: float(v) for n, v in preset.items()}})
        dt = time.time() - t0
        print(f"  [{i + 1}/{len(prompt)}] {nome[:40]:40s} ({dt / 60:.1f} min)", flush=True)
    print(f"[OK] kernel test -> {jl}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for o in ("--adapter-only", "--force"):
        ap.add_argument(o, action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT = os.path.join(K.RISULTATI, "adapter_v2")
    os.makedirs(OUT, exist_ok=True)
    if not (a.limit or a.adapter_only or a.force) and a_batteria():
        raise SystemExit("[STOP] Running on battery: connect the power adapter (or use --force).")
    adapter_finale(OUT)
    if not a.adapter_only:
        test(OUT, a.limit)
