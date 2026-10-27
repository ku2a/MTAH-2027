"""Three external matches, metadata-correct EPTS parsing and offline contact cues."""
import io
import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from mtah_2027.possession_features import (BASE as OLD_BASE, ROOT, STRIDE, control_features,
    event_labels, load_external, observation_noise, previous_value)

BASE = ROOT / "out" / "controlnet"


def load_third():
    folder = OLD_BASE / "external" / "data" / "Sample_Game_3"
    metadata = ET.parse(folder / "Sample_Game_3_metadata.xml")
    players = list(metadata.iter("Player"))
    player_index = {p.get("id"): i for i, p in enumerate(players)}
    local = next(metadata.iter("Team")).get("id")
    teams = np.array([0 if p.get("teamId") == local else 1 for p in players])
    channels = {c.get("id"): player_index[c.get("playerId")] for c in metadata.iter("PlayerChannel")}
    raw = (folder / "Sample_Game_3_tracking.txt").read_bytes().translate(bytes.maketrans(b":;", b",,"))
    data = pd.read_csv(io.BytesIO(raw), header=None, dtype=np.float32).to_numpy()
    frames = data[:, 0].astype(int)
    if not np.array_equal(frames, np.arange(1, len(frames) + 1)):
        raise ValueError("Game 3 frame sequence is not contiguous")
    xy = np.full((frames[-1] + 1, len(players), 2), np.nan, np.float32)
    ball = np.full((len(xy), 2), np.nan, np.float32)
    covered = np.zeros(len(xy), bool)
    for specification in metadata.iter("DataFormatSpecification"):
        start, end = int(specification.get("startFrame")), int(specification.get("endFrame"))
        refs = list(specification.iter("PlayerChannelRef"))
        slots = [channels[r.get("playerChannelId")] for r in refs[::2]]
        if len(refs) != 2 * len(slots):
            raise ValueError("Invalid EPTS channel pairs")
        for a, b in zip(refs[::2], refs[1::2]):
            assert channels[a.get("playerChannelId")] == channels[b.get("playerChannelId")]
        selected = (frames >= start) & (frames <= end)
        rows = frames[selected]
        assert not covered[rows].any(), "Overlapping EPTS format ranges"
        xy[rows[:, None], np.array(slots)[None]] = data[selected, 1:1 + 2*len(slots)].reshape(-1, len(slots), 2)
        ball[rows] = data[selected, 1 + 2*len(slots):3 + 2*len(slots)]
        covered[rows] = True
    assert covered[1:].all(), "Missing EPTS format coverage"
    parameters = {p.findtext("Name"): p.findtext("Value") for p in metadata.iter("ProviderParameter")}
    periods = np.zeros(len(xy), int)
    for half, word in ((1, "first"), (2, "second")):
        a, b = int(parameters[f"{word}_half_start"]), int(parameters[f"{word}_half_end"])
        periods[a:b+1] = half
    records = []
    document = json.loads((folder / "Sample_Game_3_events.json").read_text())
    for item in document["data"]:
        subtype = item.get("subtypes") or []
        if isinstance(subtype, dict):
            subtype = [subtype]
        kind = item["type"]["name"]
        records.append({"Team": "Home" if item["team"]["id"] == local else "Away",
            "Type": "PASS" if kind == "CARRY" else kind,
            "Subtype": "-".join(x["name"] for x in subtype), "Period": item["period"],
            "Start Frame": item["start"]["frame"], "End Frame": item["end"]["frame"]})
    labels = event_labels(pd.DataFrame(records), periods)
    return xy, ball, teams, periods, labels


def advanced_features(xy, ball, teams, periods):
    core, swap, names = control_features(xy, ball, teams, periods)
    home = core[:, names.index("contact_home")]
    away = core[:, names.index("contact_away")]
    known = np.isfinite(ball).all(1) & (np.maximum(home, away) > np.exp(-1)) & (np.abs(home-away) > .15)
    extra = np.zeros((len(ball), 9), np.float32)
    edges = np.flatnonzero(np.diff(np.r_[-1, periods, -1]))
    for a, b in zip(edges[:-1], edges[1:]):
        if periods[a] == 0:
            continue
        observed = known[a:b]
        extra[a:b, 0] = previous_value((home[a:b] > away[a:b])[::-1], observed[::-1])[::-1]
        extra[a:b, 1] = previous_value((away[a:b] > home[a:b])[::-1], observed[::-1])[::-1]
        t = np.arange(b-a)
        prev = np.maximum.accumulate(np.where(observed, t, -1000))
        future = np.minimum.accumulate(np.where(observed, t, b-a+1000)[::-1])[::-1]
        extra[a:b, 2] = np.minimum(t-prev, 500)/500
        extra[a:b, 3] = np.minimum(future-t, 500)/500
        visible = np.isfinite(ball[a:b]).all(1)
        for axis in (0, 1):
            extra[a:b, 4+axis] = previous_value(np.nan_to_num(ball[a:b, axis]), visible)
            extra[a:b, 6+axis] = previous_value(np.nan_to_num(ball[a:b, axis])[::-1], visible[::-1])[::-1]
        motion = np.linalg.norm(np.diff(ball[a:b], axis=0, prepend=ball[a:a+1]) * [105.3, 68], axis=1) * 25
        still = np.isfinite(motion) & (motion < .75)
        numerator = uniform_filter1d(still.astype(float), 25, mode="nearest")
        denominator = uniform_filter1d(visible.astype(float), 25, mode="nearest")
        extra[a:b, 8] = numerator / np.maximum(denominator, .04)
    full_swap = np.r_[swap, np.arange(core.shape[1], core.shape[1]+9)]
    full_swap[-9], full_swap[-8] = full_swap[-8], full_swap[-9]
    return np.column_stack([core, extra]), full_swap, core


def prepare():
    BASE.mkdir(parents=True, exist_ok=True)
    with np.load(OLD_BASE / "gap_profile.npz") as profile:
        gap_profile = profile["missing"]
    manifest = {"source": "Metrica sample games 1, 2, 3; external event-derived labels",
                "gap_profile": "automatic target visibility only, no target possession labels", "games": {}}
    for number in (1, 2, 3):
        xy, ball, teams, periods, labels = load_third() if number == 3 else load_external(number)
        views, cores = [], []
        for view in range(3):
            positions, observed = (xy, ball) if view == 0 else observation_noise(xy, ball, 100*view+1+number, gap_profile)
            features, swap, core = advanced_features(positions, observed, teams, periods)
            views.append(features[::STRIDE])
            cores.append(core[::STRIDE])
        np.savez_compressed(BASE / f"game{number}.npz", x=np.stack(views), core=np.stack(cores),
            y=labels[::STRIDE], full_labels=labels, periods=periods[::STRIDE], swap=swap)
        manifest["games"][str(number)] = {"frames": len(ball), "slots": len(teams),
            "features": views[0].shape[1], "labels": {c:int((labels==i).sum()) for i,c in enumerate("HADX")}}
        print(f"Prepared game {number}: {manifest['games'][str(number)]}", flush=True)
    (BASE / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    prepare()
