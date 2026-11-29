"""
p13_prepare_results.py — builds results_final/, the results folder of the test with the kernel adapter, so that the
analysis scripts (p14, p10, p11, p15) can run on it unchanged. results/ is not modified.

results_final/test.jsonl = results/test.jsonl without the adapter, retrieval and solo_retrieval rows
                        + the rows of results/adapter_v2/kernel_test.jsonl (p09).
Direct generation, the reference and the random preset of the category come from p08 (they do not use the adapter).
Copied as they are: prompts, step check, random preset of any category (p11), ideal condition (p10), fixed preset
(p12). selected_parameters.json: the original one, with adapter and retrieval replaced by those of p07.

Then the analyses run on this folder (run_all.sh does it):
  FINAL_TEST_RESULTS=$PWD/results_final python p14_analysis.py
  FINAL_TEST_RESULTS=$PWD/results_final python p11_random_any_category.py --analysis-only
  FINAL_TEST_RESULTS=$PWD/results_final python p10_ideal_condition.py --analysis-only
  FINAL_TEST_RESULTS=$PWD/results_final python p15_right_description.py      (renders again, 1-2 hours)
"""
import json
import os
import shutil

import pandas as pd

import config as K

R1 = K.RISULTATI                       # results/ (or results_quick/ in the quick run)
R2 = K.RISULTATI.rstrip("/") + "_final"   # results_final/
V2 = os.path.join(R1, "adapter_v2")
DIPENDE = ["adapter", "retrieval", "solo_retrieval"]

os.makedirs(os.path.join(R2, "analysis"), exist_ok=True)
for f in ("prompt_test.json", "prompt_development.json", "step_check.json", "random_any_category.jsonl",
          "ideal_condition.jsonl", "fixed_preset.jsonl"):
    shutil.copy2(os.path.join(R1, f), os.path.join(R2, f))

vecchio = pd.read_json(os.path.join(R1, "test.jsonl"), lines=True)
nuovo = pd.read_json(os.path.join(V2, "kernel_test.jsonl"), lines=True)
n_suoni = nuovo["nome"].nunique()
attese = n_suoni * 3 * (3 + 3 + 1)
assert len(nuovo) == attese, f"kernel_test: {len(nuovo)} rows instead of {attese}"
vecchio = vecchio[vecchio["nome"].isin(nuovo["nome"].unique())]
resto = vecchio[~vecchio["metodo"].isin(DIPENDE)]
unito = pd.concat([resto, nuovo], ignore_index=True)
with open(os.path.join(R2, "test.jsonl"), "w") as fh:
    for r in unito.to_dict(orient="records"):
        fh.write(json.dumps({k: v for k, v in r.items() if not (isinstance(v, float) and pd.isna(v))}) + "\n")

P = json.load(open(os.path.join(R1, "selected_parameters.json")))
Pk = json.load(open(os.path.join(V2, "kernel_parameters.json")))
P["adapter"] = Pk["adapter"]
P["retrieval"] = dict(Pk["retrieval"], ricerca="adattato")
P["variante_adapter"] = "kernel (p06-p09)"
json.dump(P, open(os.path.join(R2, "selected_parameters.json"), "w"), indent=1)
print(f"[OK] {R2}: {len(resto)} original rows + {len(nuovo)} kernel rows = {len(unito)}")
print(unito.groupby("metodo").size())
