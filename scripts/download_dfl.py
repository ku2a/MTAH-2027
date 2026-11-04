"""Download the DFL/IDSSE open data (Bassek et al. 2025, Sci Data 12:195; CC-BY 4.0; 7 Bundesliga and
2. Bundesliga matches, 2022/23: match information, raw events and 25 Hz positions) from figshare
(https://doi.org/10.6084/m9.figshare.28196177) to data/external/dfl/. ~2.6 GB, mostly position XML.
Used as a second external judge (other matches' data are allowed by the rules).
    uv run python scripts/download_dfl.py
"""
import hashlib
import json
import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "data", "external", "dfl")
ARTICLE = "https://api.figshare.com/v2/articles/28196177"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


os.makedirs(DEST, exist_ok=True)
manifest = os.path.join(ROOT, "scripts", "dfl_downloads.json")
if os.path.exists(manifest):
    with open(manifest) as handle:
        files = json.load(handle)
else:
    with urllib.request.urlopen(ARTICLE) as r:
        files = json.load(r)["files"]
    with open(manifest, "w") as handle:
        json.dump(files, handle, indent=2)
        handle.write("\n")
for f in files:
    path = os.path.join(DEST, f["name"])
    if (os.path.exists(path) and os.path.getsize(path) == f["size"]
            and (not f.get("computed_md5") or md5(path) == f["computed_md5"])):
        continue
    print("downloading %s (%.1f MB)" % (f["name"], f["size"] / 1e6), flush=True)
    urllib.request.urlretrieve(f["download_url"], path + ".part")
    if f.get("computed_md5") and md5(path + ".part") != f["computed_md5"]:
        raise RuntimeError("md5 mismatch for " + f["name"])
    os.replace(path + ".part", path)
print("DFL open data (%d files) in %s" % (len(files), DEST))
