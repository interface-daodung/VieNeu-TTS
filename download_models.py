import os
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download

BASE_DIR = Path(__file__).resolve().parent
ONNX_DIR = BASE_DIR / "model" / "onnx_int8"
CODEC_DIR = BASE_DIR / "model" / "codec"

ONNX_DIR.mkdir(parents=True, exist_ok=True)
CODEC_DIR.mkdir(parents=True, exist_ok=True)

GRAPH_FILES = [
    "vieneu_prefill.onnx", "vieneu_decode_step.onnx",
    "vieneu_acoustic_cached.onnx", "vieneu_backbone_shared.data",
    "vieneu_v3_heads.npz", "config.json", "tokenizer.json",
]

CODEC_FILES = [
    "moss_audio_tokenizer_decode_step.onnx", "moss_audio_tokenizer_decode_shared.data",
    "codec_browser_onnx_meta.json",
]

print("=== Downloading VieNeu-TTS v3 Turbo ONNX (int8) ===")
for fn in GRAPH_FILES:
    target = ONNX_DIR / fn
    if target.exists() and target.stat().st_size > 0:
        print(f"Already exists: {fn}")
        continue
    print(f"Downloading {fn}...")
    cached_path = hf_hub_download(
        repo_id="pnnbao-ump/VieNeu-TTS-v3-Turbo",
        filename=fn,
        subfolder="onnx_int8",
        repo_type="model",
    )
    shutil.copy2(cached_path, target)
    print(f"Saved: {target}")

print("\n=== Downloading MOSS Audio Tokenizer Codec ===")
for fn in CODEC_FILES:
    target = CODEC_DIR / fn
    if target.exists() and target.stat().st_size > 0:
        print(f"Already exists: {fn}")
        continue
    print(f"Downloading {fn}...")
    cached_path = hf_hub_download(
        repo_id="OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX",
        filename=fn,
        repo_type="model",
    )
    shutil.copy2(cached_path, target)
    print(f"Saved: {target}")

print("\nAll models downloaded successfully!")
