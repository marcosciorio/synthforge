#!/bin/bash
# Removes SynthForge: plugin, inference server, Python environment and model files.
# TAL-NoiseMaker and its presets are not touched.
set -u
echo "This removes SynthForge from this Mac:"
echo "  ~/Library/Audio/Plug-Ins/VST3/SynthForge.vst3"
echo "  ~/Library/Audio/Plug-Ins/Components/SynthForge.component"
echo "  ~/Library/Application Support/SynthForge (server, Python environment, model files)"
read -r -p "Continue? [y/N] " ans
case "$ans" in y|Y|yes|YES) ;; *) echo "Nothing removed."; exit 0;; esac
pkill -f "Application Support/SynthForge/model/kaggle_training_cfm/synthforge_server.py" 2>/dev/null || true
rm -rf "$HOME/Library/Audio/Plug-Ins/VST3/SynthForge.vst3" \
       "$HOME/Library/Audio/Plug-Ins/Components/SynthForge.component" \
       "$HOME/Library/Application Support/SynthForge"
killall -9 AudioComponentRegistrar 2>/dev/null || true
echo "SynthForge removed."
read -r -p "Press Enter to close." _ || true
