# Evaluation

This folder contains the evaluation of the system: from a text description, how close is the generated preset to the sound that was described?

The test uses **122 sounds** (`D_test`): presets made by people, each with three descriptions. One is written by the captioner, the algorithm that describes a preset with a closed vocabulary. The other two were written by a person in the Listening Test, one by choosing words from menus (*guided*) and one freely (*free*). For each description the system generates a preset, the preset is rendered with TAL-NoiseMaker, and the result is compared with the audio of the true sound.

Every choice of the model is made on a separate **development set**: 100 presets of the reference library `D_ref`, never on the 122 test sounds. The test sounds are used only to measure.

## The stages

The scripts are numbered in the order in which they run. `run_all.sh` runs them all.

### 1. Preparation

| Script | What it does |
|---|---|
| `p01_prepare_prompts.py` | Collects the three descriptions of each test sound and draws the development set. |
| `p02_fold_adapters.py` | Splits `D_ref` into five folds grouped by preset. Each development preset then uses an adapter that has never seen it. |
| `p03_step_check.py` | Checks how many integration steps are enough (50 against 100). |

### 2. Choice of the model, on the development set

The generator is trained on audio embeddings, but at inference it receives a sentence. The **adapter** brings the CLAP text embedding into the region of the audio embeddings. This stage chooses its form and the generation parameters.

| Script | What it does |
|---|---|
| `p04_development_grid.py`, `p05_select_parameters.py` | Preliminary grid of the guidance scale `s` and of the restart time `t*`, with an affine adapter close to the identity. It fixes a common configuration for the next step. |
| `p06_adapter_selection.py` | Compares adapter forms first on the embeddings (translation, affine, ridge, Procrustes, kernel), then on the generated presets. The rule, fixed before generating, prefers the form that makes the generated sound depend most on the sentence. The **kernel** wins: it returns the weighted mean of the audio embeddings of the most similar sentences in memory. |
| `p07_kernel_grid.py` | Grid of `s` and `t*` with the kernel adapter: the final generation parameters. |

### 3. Test on the 122 sounds

| Script | What it does |
|---|---|
| `p08_test_base.py` | Renders and measures the conditions that do not depend on the adapter: direct generation (raw text embedding), the true sound and five random presets of the true category. It also runs the methods of the preliminary configuration, which `p13` replaces with those of the kernel. |
| `p09_test_kernel.py` | Builds the final kernel adapter (memory of all 3759 sentences of `D_ref`) and runs the methods that use it: generation with the adapter, generation restarting from a retrieved preset, and the retrieved preset as it is. Same seeds, rendering and metrics as `p08`. |
| `p10_ideal_condition.py` | Ideal condition: the generator receives the CLAP embedding of the true audio instead of the sentence. It separates the limits of the generator from those of the text. |
| `p11_random_any_category.py`, `p12_fixed_preset.py` | Two more references: a random preset of any category, and one fixed preset for all sounds. |
| `p13_prepare_results.py` | Builds `results_final/`: the results of `p08` that do not depend on the adapter, plus those of `p09`. The analyses read this folder. |

### 4. Analysis, on `results_final/`

| Script | What it does |
|---|---|
| `p14_analysis.py` | Normalised score, planned comparisons (Wilcoxon signed-rank test, Holm correction), means of all metrics. |
| `p15_right_description.py` | Does the sound depend on the description? For each sound, the preset generated from its description is compared with those generated from the other 121. |
| `p16_tag_agreement.py` | Agreement between the words chosen by people and those of the captioner. |
| `p17_extra_numbers.py` | Further numbers of the thesis: fixed preset, category of the retrieved preset, variety of the search, experience of the participants, position of the text among the 122 audio embeddings. |
| `p18_memory_distance.py` | How far each description is from the sentences in the memory of the kernel (exploratory). |
| `p19_adapter_curve.py` | How the kernel improves with more presets in memory (exploratory). |

`p20_contrastive_adapter_dev.py` is a side experiment: generation on the development set with an affine adapter trained with a contrastive term, one of the forms compared on the embeddings in `p06`.

## Running

```sh
./run_all.sh           # quick run on two presets, then the full run
./run_all.sh --quick   # quick run only, in results_quick/
```

Each script resumes from the missing results if it is interrupted, and stops on battery power unless `--force` is given. On a laptop CPU the longest stages, `p04`, `p06`, `p07`, `p08` and `p09`, take several hours each.

## Results

- `results/`: the results of each stage, as they are produced.
- `results/adapter_v2/`: the adapter forms (`p06`), the kernel grid (`p07`), the final kernel and its test (`p09`).
- `results_final/`: the test with the final configuration, and `results_final/analysis/` with all the analyses.

The inference server of SynthForge uses the final kernel: copy `results/adapter_v2/kernel_final.npz` to `model/kaggle_training_cfm/adapter_kernel.npz`.
