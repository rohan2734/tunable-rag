# download_model.py — compact version
from pathlib import Path
import os, sys
from config import HF_HOME, HF_EMBEDDING_MODEL_GEMMA300M, HF_EMBEDDING_MODEL_GEMMA300M_CACHE, HF_TOKEN


repo_root = Path(__file__).resolve().parent
target = (repo_root / Path(HF_HOME) / HF_EMBEDDING_MODEL_GEMMA300M_CACHE).resolve()
target.mkdir(parents=True, exist_ok=True)

from huggingface_hub import snapshot_download
print("Downloading to:", target)
snapshot_download(repo_id=HF_EMBEDDING_MODEL_GEMMA300M, local_dir=str(target),
                  local_dir_use_symlinks=False, use_auth_token=HF_TOKEN if HF_TOKEN else None)

# find folder that actually contains weights
def find_weights_dir(base: Path):
    weight_names = ("pytorch_model.bin", "model.safetensors", "tf_model.h5", "flax_model.msgpack")
    if any((base / n).exists() for n in weight_names): return base
    snaps = sorted((base / "snapshots").glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for s in snaps:
        if any((s / n).exists() for n in weight_names): return s
    return None

weights_dir = find_weights_dir(target)
if not weights_dir:
    print("No model weights found under", target); sys.exit(2)

print("Loading model from:", weights_dir)
from sentence_transformers import SentenceTransformer
m = SentenceTransformer(str(weights_dir), use_auth_token=HF_TOKEN if HF_TOKEN else None)
print("Loaded OK — embedding dim:", m.encode("test", convert_to_numpy=True).shape[-1])
