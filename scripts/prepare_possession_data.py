"""Download other matches, never human labels about the challenge match.

Source: Metrica Sports sample-data, acknowledged as requested by its README.
"""
import hashlib
import argparse
import json
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
REVISION = "e706dd506b360d69d9d123d5b8026e7294b13996"
BASE = f"https://raw.githubusercontent.com/metrica-sports/sample-data/{REVISION}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-third", action="store_true")
    args = parser.parse_args()
    destination = ROOT / "out" / "supervised" / "external"
    destination.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1)))
    files = ["README.md", "documentation/events-definitions.pdf"]
    for game in (1, 2):
        stem = f"Sample_Game_{game}"
        files += [f"data/{stem}/{stem}_{suffix}.csv" for suffix in
                  ("RawEventsData", "RawTrackingData_Home_Team", "RawTrackingData_Away_Team")]
    if args.include_third:
        files += [f"data/Sample_Game_3/Sample_Game_3_{suffix}" for suffix in
                  ("events.json", "metadata.xml", "tracking.txt")]
    manifest = {"source": "https://github.com/metrica-sports/sample-data",
                "revision": REVISION, "acknowledgement": "Metrica Sports sample tracking and event data",
                "games": [1, 2, 3] if args.include_third else [1, 2], "files": {}}
    for relative in files:
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            response = session.get(f"{BASE}/{relative}", timeout=(15, 180), stream=True)
            response.raise_for_status()
            temporary = path.with_suffix(path.suffix + ".download")
            with temporary.open("wb") as output:
                for chunk in response.iter_content(1 << 20):
                    output.write(chunk)
            temporary.replace(path)
        manifest["files"][relative] = {"bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(f"Ready {relative}: {path.stat().st_size / 1e6:.2f} MB", flush=True)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
