"""Download only the safetensors weights, config and tokenizer files, then record the weights' hash."""
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import MODEL_DIR, RESULTS, sha256  # noqa: E402

ALLOWED = ["model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
           "special_tokens_map.json", "vocab.json", "merges.txt", "chat_template*"]

snapshot_download("HuggingFaceTB/SmolLM2-135M-Instruct", local_dir=MODEL_DIR, allow_patterns=ALLOWED)
files = sorted(p for p in MODEL_DIR.iterdir() if p.is_file())
for p in files:
    print(p.stat().st_size, p.name)
assert not [p for p in files if p.suffix in (".bin", ".pt", ".pth", ".pkl", ".py", ".onnx")], "Unexpected file type"
RESULTS.mkdir(exist_ok=True)
digest = sha256(MODEL_DIR / "model.safetensors")
(RESULTS / "original_model.json").write_text(json.dumps({"model.safetensors": digest}, indent=2) + "\n")
print(digest)
