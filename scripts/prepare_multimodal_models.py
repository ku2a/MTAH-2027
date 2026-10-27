"""Download public weights only. No match data is sent to Hugging Face."""
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "video": ("MCG-NJU/videomae-base", "dc740ceda42fce44faed2ea03c6d447db72f6af9"),
    "audio": ("MIT/ast-finetuned-audioset-10-10-0.4593", "f826b80d28226b62986cc218e5cec390b1096902"),
}


def main():
    directory = ROOT / "out" / "multimodal" / "models"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, (repo, revision) in MODELS.items():
        files = HfApi().list_repo_files(repo, revision=revision)
        weight = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
        path = directory / name
        snapshot_download(repo, revision=revision, local_dir=path,
                          allow_patterns=["config.json", "preprocessor_config.json", weight])
        manifest[name] = {"repo": repo, "revision": revision, "path": str(path),
                          "weight": weight}
        print(f"Downloaded {name}: {repo}@{revision}", flush=True)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
