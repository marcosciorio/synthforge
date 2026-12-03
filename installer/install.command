#!/bin/bash
# SynthForge installer for macOS (Intel and Apple Silicon).
# Double-click it in Finder (the first time: right click > Open), or run it in Terminal.
#
# What it does:
#   1. installs the SynthForge plugin (AU and VST3) in ~/Library/Audio/Plug-Ins
#   2. creates ~/Library/Application Support/SynthForge with the inference server,
#      a Python 3.11 environment and the model files (downloaded, about 2.6 GB)
#   3. copies the MIDI setup preset into the TAL-NoiseMaker preset folder
set -euo pipefail

VERSION="v1.0.0"
RELEASE_URL="https://github.com/marcosciorio/synthforge/releases/download/${VERSION}"
CLAP_NAME="music_audioset_epoch_15_esc_90.14.pt"
CLAP_URL="https://huggingface.co/lukewys/laion_clap/resolve/main/${CLAP_NAME}"
CLAP_SHA256="fae3e9c087f2909c28a09dc31c8dfcdacbc42ba44c70e972b58c1bd1caf6dedd"

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HOME/Library/Application Support/SynthForge"
MODEL_DIR="$ROOT/model/kaggle_training_cfm"
DATA_DIR="$ROOT/data/Dataset_TAL_48kHz/not_in_pool"
TAL_PRESETS="$HOME/Library/Application Support/ToguAudioLine/TAL-NoiseMaker/presets"

say()  { printf '\n\033[1m==> %s\033[0m\n' "$1"; }
warn() { printf '\033[33m[!] %s\033[0m\n' "$1"; }
fail() { printf '\033[31m[x] %s\033[0m\n' "$1"; echo; read -r -p "Press Enter to close." _ || true; exit 1; }

sha_of() { shasum -a 256 "$1" | awk '{print $1}'; }
expected_sha() { awk -v f="$1" '$2 == f {print $1}' "$HERE/SHA256SUMS"; }

download() {  # download <url> <destination> <sha256>
    local url="$1" dest="$2" sha="$3"
    if [ -f "$dest" ] && [ "$(sha_of "$dest")" = "$sha" ]; then
        echo "    already present: $(basename "$dest")"; return 0
    fi
    echo "    downloading $(basename "$dest") ..."
    curl -fL --retry 3 --progress-bar -o "$dest.part" "$url" || fail "Download failed: $url"
    [ "$(sha_of "$dest.part")" = "$sha" ] || { rm -f "$dest.part"; fail "Checksum mismatch for $(basename "$dest")"; }
    mv "$dest.part" "$dest"
}

echo "SynthForge ${VERSION} installer"
[ "$(uname)" = "Darwin" ] || fail "This installer is for macOS."

# ---------------------------------------------------------------- Python 3.11
say "Looking for Python 3.11"
PY=""
for c in python3.11 /Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11 \
         /opt/homebrew/bin/python3.11 /usr/local/bin/python3.11; do
    if command -v "$c" >/dev/null 2>&1; then PY="$(command -v "$c")"; break; fi
done
if [ -z "$PY" ]; then
    warn "Python 3.11 was not found. Install it from python.org (macOS 64-bit universal2 installer),"
    warn "then run this installer again."
    open "https://www.python.org/downloads/release/python-3119/" || true
    fail "Python 3.11 is required."
fi
echo "    $PY ($("$PY" --version))"

# ---------------------------------------------------------------- TAL-NoiseMaker
say "Checking TAL-NoiseMaker"
TAL_FOUND=0
for d in "/Library/Audio/Plug-Ins/Components" "$HOME/Library/Audio/Plug-Ins/Components" \
         "/Library/Audio/Plug-Ins/VST3" "$HOME/Library/Audio/Plug-Ins/VST3"; do
    ls "$d" 2>/dev/null | grep -qi "TAL-NoiseMaker" && TAL_FOUND=1
done
if [ "$TAL_FOUND" = 1 ]; then echo "    found"; else
    warn "TAL-NoiseMaker not found. It is free: https://tal-software.com/products/tal-noisemaker"
    warn "SynthForge controls it, so install it before using the plugin (the installation continues)."
fi

# ---------------------------------------------------------------- files
say "Installing the inference server in $ROOT"
mkdir -p "$MODEL_DIR" "$DATA_DIR"
cp "$HERE/server/synthforge_server.py" "$MODEL_DIR/"

say "Downloading the model files"
for f in cfm_final.pt adapter_kernel.npz adapter_embeddings.npz reference_presets.zip; do
    sha="$(expected_sha "$f")"; [ -n "$sha" ] || fail "SHA256SUMS has no entry for $f"
    download "$RELEASE_URL/$f" "$MODEL_DIR/$f" "$sha"
done
download "$CLAP_URL" "$MODEL_DIR/$CLAP_NAME" "$CLAP_SHA256"
echo "    unpacking the reference presets ..."
rm -rf "$DATA_DIR/json" "$DATA_DIR/captions"
unzip -q -o "$MODEL_DIR/reference_presets.zip" -d "$DATA_DIR"
rm -f "$MODEL_DIR/reference_presets.zip"

# ---------------------------------------------------------------- Python environment
say "Creating the Python environment (a few minutes, about 1.5 GB)"
[ -x "$ROOT/synth/bin/python3" ] || "$PY" -m venv "$ROOT/synth"
VPY="$ROOT/synth/bin/python3"
"$VPY" -m pip install --quiet --upgrade pip
"$VPY" -m pip install --quiet -r "$HERE/requirements-server.txt" || fail "pip could not install the packages."
"$VPY" -m pip install --quiet --no-deps laion_clap==1.1.7 || fail "pip could not install laion_clap."
echo "    checking the environment and caching the text tokenizer ..."
"$VPY" -c "import torch, laion_clap, soundfile; from transformers import RobertaTokenizer; RobertaTokenizer.from_pretrained('roberta-base')" \
    >/dev/null 2>&1 || fail "The Python environment does not work (import test failed)."

# ---------------------------------------------------------------- plugin
say "Installing the plugin"
mkdir -p "$HOME/Library/Audio/Plug-Ins/VST3" "$HOME/Library/Audio/Plug-Ins/Components"
rm -rf "$HOME/Library/Audio/Plug-Ins/VST3/SynthForge.vst3" "$HOME/Library/Audio/Plug-Ins/Components/SynthForge.component"
cp -R "$HERE/plugin/SynthForge.vst3" "$HOME/Library/Audio/Plug-Ins/VST3/"
cp -R "$HERE/plugin/SynthForge.component" "$HOME/Library/Audio/Plug-Ins/Components/"
xattr -dr com.apple.quarantine "$HOME/Library/Audio/Plug-Ins/VST3/SynthForge.vst3" 2>/dev/null || true
xattr -dr com.apple.quarantine "$HOME/Library/Audio/Plug-Ins/Components/SynthForge.component" 2>/dev/null || true
# ad-hoc signature: Apple Silicon Macs refuse to load unsigned plug-ins
codesign --force --deep --sign - "$HOME/Library/Audio/Plug-Ins/VST3/SynthForge.vst3" >/dev/null 2>&1 || true
codesign --force --deep --sign - "$HOME/Library/Audio/Plug-Ins/Components/SynthForge.component" >/dev/null 2>&1 || true
killall -9 AudioComponentRegistrar 2>/dev/null || true   # lets the DAW rescan the AU plugins
echo "    VST3: ~/Library/Audio/Plug-Ins/VST3/SynthForge.vst3"
echo "    AU:   ~/Library/Audio/Plug-Ins/Components/SynthForge.component"

# ---------------------------------------------------------------- TAL preset
say "Copying the MIDI setup preset for TAL-NoiseMaker"
mkdir -p "$TAL_PRESETS"
cp "$HERE/SynthForge_MIDI_Setup.noisemakerpreset" "$TAL_PRESETS/"
echo "    $TAL_PRESETS/SynthForge_MIDI_Setup.noisemakerpreset"

say "Done"
cat <<'EOF'
How to use it:
  1. In your DAW, put TAL-NoiseMaker on an instrument track and load the preset
     "SynthForge_MIDI_Setup" once: it maps the MIDI messages to the synthesizer controls.
  2. Insert SynthForge as a MIDI effect in front of TAL-NoiseMaker (in Logic: MIDI FX slot).
  3. Type a description of the sound and press Generate. The first generation takes
     some seconds, because the plugin starts the model in the background.
To uninstall, run "Uninstall SynthForge.command".
EOF
echo; read -r -p "Press Enter to close." _ || true
