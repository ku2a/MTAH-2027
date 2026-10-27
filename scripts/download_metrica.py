"""Download the public Metrica Sports sample data (3 anonymised matches with tracking and human event
labels; https://github.com/metrica-sports/sample-data) to data/external/metrica/. Used to train the
ball-free live/dead model (other matches' human labels are allowed by the rules).
    uv run python scripts/download_metrica.py
"""
import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "data", "external", "metrica")
BASE = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/"
FILES = [
    "README.md",
    "data/Sample_Game_1/Sample_Game_1_RawEventsData.csv",
    "data/Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv",
    "data/Sample_Game_1/Sample_Game_1_RawTrackingData_Home_Team.csv",
    "data/Sample_Game_2/Sample_Game_2_RawEventsData.csv",
    "data/Sample_Game_2/Sample_Game_2_RawTrackingData_Away_Team.csv",
    "data/Sample_Game_2/Sample_Game_2_RawTrackingData_Home_Team.csv",
    "data/Sample_Game_3/Sample_Game_3_events.json",
    "data/Sample_Game_3/Sample_Game_3_metadata.xml",
    "data/Sample_Game_3/Sample_Game_3_tracking.txt",
]

for f in FILES:
    path = os.path.join(DEST, f)
    if os.path.exists(path):
        continue
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("downloading", f)
    urllib.request.urlretrieve(BASE + f, path)
print("Metrica sample data in", DEST)
