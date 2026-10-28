"""Fetch pinned public model code and verify official checkpoint hashes."""
import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"out/structured"
REPOSITORIES={
    "pathcrf":("https://github.com/hyunsungkim-ds/pathcrf.git","1b7c6f85a6b78c92e4543fde72ca2b86a933f997"),
    "tdeed":("https://github.com/arturxe2/T-DEED.git","d953b4de8a2ad941c565e1683c5b07255cbe644e"),
}
CHECKPOINTS={
    "pathcrf":(ROOT/"out/third_party/pathcrf/saved/140/model/state_dict_best.pt",
               "c82235a17416354b5544f85721ca850304765737a2d9d5435dcdefd52a0d3700"),
    "tdeed":(BASE/"tdeed.pt","8624c0a461ac32987a3f82807d1c73a2033c98378100544ec05421d7efb08763"),
}


def main():
    BASE.mkdir(parents=True,exist_ok=True)
    manifest={"repositories":{},"checkpoints":{},"packages":{},"target_data_uploaded":False}
    for name,(url,revision) in REPOSITORIES.items():
        folder=ROOT/"out/third_party"/name
        if not folder.exists():
            subprocess.run(["git","clone",url,str(folder)],check=True)
            subprocess.run(["git","-C",str(folder),"checkout","--detach",revision],check=True)
        current=subprocess.check_output(["git","-C",str(folder),"rev-parse","HEAD"],text=True).strip()
        if current!=revision:
            raise RuntimeError(f"Unexpected {name} revision: {current}; expected {revision}")
        if subprocess.check_output(["git","-C",str(folder),"diff","--name-only"],text=True).strip():
            raise RuntimeError(f"Modified upstream source in {folder}")
        manifest["repositories"][name]={"url":url,"revision":revision}
    if not (BASE/"tdeed.pt").exists():
        import gdown
        gdown.download(id="1uCWam8EhAXt3z6QQAfhRfzHITUcml438",output=str(BASE/"tdeed.pt"))
    for name,(path,expected) in CHECKPOINTS.items():
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=expected:
            raise RuntimeError(f"Checksum mismatch for {name}")
        manifest["checkpoints"][name]={"path":str(path.relative_to(ROOT)),"sha256":actual,"bytes":path.stat().st_size}
    for name in ("torch","torchvision","timm","torch-geometric","gdown","numpy","scipy"):
        manifest["packages"][name]=importlib.metadata.version(name)
    manifest["licenses"]={"pathcrf":"MPL-2.0","tdeed":"GPL-3.0"}
    (BASE/"models_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("Pinned repositories and both checkpoint SHA-256 hashes verified")


if __name__=="__main__":
    main()
