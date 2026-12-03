# Text to Synthesizer Parameters via Conditional Flow Matching

Code of my Master's thesis in Computer Engineering (Sound Engineering) at the University of Naples Federico II, co-supervised at Queen Mary University of London.

The system generates a preset for the TAL-NoiseMaker synthesizer from a text description of the sound, for example *"a warm analog pad"*. A generative model based on conditional flow matching produces the 63 synthesizer parameters from a CLAP audio embedding. At inference time the condition comes from the text: an adapter maps the CLAP text embedding into the audio embedding space, and generation can also restart from the closest human-made preset in a reference library. The adapter is a kernel (Nadaraya-Watson) regression: for a new sentence it returns the weighted mean of the audio embeddings of the most similar sentences in a memory of described presets; it was chosen on a development set among six forms (translation, affine maps, ridge, Procrustes, kernel). **SynthForge**, an AU/VST3 plugin, brings the system into a DAW.

## Download and install (macOS)

The plugin can be installed without building anything:

1. Install [TAL-NoiseMaker](https://tal-software.com/products/tal-noisemaker) (free) and [Python 3.11](https://www.python.org/downloads/release/python-3119/) (macOS 64-bit universal2 installer).
2. Download `SynthForge-macOS.zip` from the [latest release](https://github.com/marcosciorio/synthforge/releases/latest) and unzip it.
3. Open `Install SynthForge.command` (the first time: right click > Open, because the script is not signed). It installs the AU and VST3 plugin, creates `~/Library/Application Support/SynthForge` with the inference server and its Python environment, downloads the model files (about 2.6 GB, checked with SHA-256) and copies the MIDI setup preset into the TAL-NoiseMaker preset folder.
4. In the DAW, load the preset `SynthForge_MIDI_Setup` in TAL-NoiseMaker once, and insert SynthForge as a MIDI effect in front of it.

`Uninstall SynthForge.command` removes everything. The plugin is not notarized by Apple; the installer removes the quarantine flag from the installed copies. The release also contains the trained model (`cfm_final.pt`), the kernel adapter (`adapter_kernel.npz`), the retrieval embeddings (`adapter_embeddings.npz`) and the 575 reference presets with their captions (`reference_presets.zip`); the CLAP checkpoint is downloaded from the official [LAION-CLAP repository](https://huggingface.co/lukewys/laion_clap).

## Repository structure

The folders follow the stages of the project.

| Folder | Content |
|---|---|
| `dataset_creation` | Synthetic preset generation (sampling priors and logical constraints), rendering of the handcrafted presets, Kaggle notebook that builds the training shards with CLAP embeddings |
| `captioning` | Algorithmic captioner with a closed vocabulary, and the analyses behind its thresholds |
| `model` | Training notebook of the flow matching model, affine and contrastive adapters (candidate forms), inference server of SynthForge (kernel adapter) |
| `evaluation` | Evaluation: shared rendering and metrics code, and the evaluation scripts in the order in which they run (`final_test/p01`–`p20`, described in `final_test/README.md`) |
| `listening_test` | Website used to collect human descriptions of the test sounds (FastAPI backend, React frontend) |
| `plugin` | SynthForge plugin (C++, JUCE): sends the generated parameters to TAL-NoiseMaker as MIDI control-change messages |
| `installer` | macOS installer and uninstaller of the release package, and the Python requirements of the inference server |

## Requirements

- Python 3.11, with the environment in `synth/` at the repository root:
  `python3.11 -m venv synth && synth/bin/pip install -r requirements.txt`
- [TAL-NoiseMaker](https://tal-software.com/products/tal-noisemaker), free VST3/AU synthesizer, installed in the standard plugin folder
- The LAION-CLAP checkpoint `music_audioset_epoch_15_esc_90.14.pt`, placed in `model/kaggle_training_cfm/`
- For the plugin: CMake 3.22 or later and a C++17 compiler; JUCE 8.0.4 is downloaded by CMake

Datasets, trained weights and the Listening Test responses are not included in the repository (the trained weights, the adapter and the reference presets used by the plugin are attached to the release). The scripts expect the data in `data/Dataset_TAL_48kHz/` and the model files in `model/kaggle_training_cfm/`. The final test also reads the Listening Test descriptions from `listening_test/backend/results_server/unified_descriptions.json` and the English translations of the free descriptions from `evaluation/final_test/free_translations.json`.

## Usage

**Final test.** From `evaluation/final_test`:

```sh
./run_all.sh           # quick run on two presets, then the full run
```

The script runs the four stages of the evaluation in order: preparation (`p01`–`p03`), choice of the model on the development set (`p04`–`p07`), test on the 122 sounds (`p08`–`p13`) and analysis (`p14`–`p19`). `final_test/README.md` explains each stage.

**Plugin.** From `plugin`:

```sh
cmake -B build -DSYNTHFORGE_PROJECT_ROOT="/path/to/this/repository"
cmake --build build --config Release
```

The plugin starts the inference server (`model/kaggle_training_cfm/synthforge_server.py`) with the Python environment in `synth/` under the project root. The root is taken from the environment variable `SYNTHFORGE_PROJECT_ROOT`, then from the CMake option of the same name, and otherwise is `~/Library/Application Support/SynthForge`, the folder created by the installer. With `-DSYNTHFORGE_COPY_AFTER_BUILD=OFF` the build does not copy the plugin into the user's plug-in folders. The server reads the kernel adapter from `model/kaggle_training_cfm/adapter_kernel.npz`, a copy of `evaluation/final_test/results/adapter_v2/kernel_final.npz` produced by `p09_test_kernel.py`. Load the preset produced by `generate_midi_setup_preset.py` in TAL-NoiseMaker once, so that the control-change messages are mapped to the synthesizer parameters (see `MIDI_CC_MAPPING.md`).

**Listening Test.** Backend: `uvicorn main:app` in `listening_test/backend`. Frontend: `npm install` and `npm run dev` in `listening_test/frontend`.

## Third-party components

- JUCE, under its own licence
- Inter, JetBrains Mono and Rajdhani fonts, embedded in the plugin, under the SIL Open Font License 1.1
- LAION-CLAP, DawDreamer and pedalboard, installed as Python packages
