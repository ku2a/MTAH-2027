"""DFL / IDSSE open data (Bassek et al. 2025, Sci Data 12:195, CC-BY 4.0): 7 German matches
(Bundesliga + 2. Bundesliga, 2022/23) with match information, raw events and 25 Hz positions.
Downloaded with `scripts/download_dfl.py` to data/external/dfl/ (gitignored). Public data from
OTHER matches: rows may be shown, unlike BAR-ATH.

The ball FrameSet carries the provider's per-frame labels `BallPossession` (1 = home, 2 = guest)
and `BallStatus` (1 = alive, 0 = dead), i.e. an H/A/D label made from the tracking, the same
recipe as the competition GT (see docs/notes/competition/possession-definition.md).

Game mirrors metrica_lib.Game so the Metrica pipelines can run on it: metres with (0,0) at the
top-left corner (x = X + L/2, y = W/2 - Y), 25 fps, both halves concatenated.

    from dfl_lib import MATCHES, load_game, label_hapd
    g = load_game("J03WMX")
    g.xy (N, S, 2), g.team (S,) 0 home / 1 guest, g.ball (N, 2), g.period (N,) 1/2,
    g.events (one row per raw event), g.poss (N,) 1/2, g.status (N,) 0/1, g.ball_z, g.ball_speed (km/h)

First call parses the XML (~1 min per match) and caches it in out/explore/dfl/<id>.npz + .pkl.
    uv run python scripts/explore/dfl_lib.py     # builds the cache of the 7 matches, one at a time
"""
import glob
import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DDIR = os.path.join(ROOT, "data", "external", "dfl")
CACHE = os.path.join(ROOT, "out", "explore", "dfl")
FPS = 25
MATCHES = sorted(re.search(r"DFL-MAT-(\w+)\.xml", p).group(1)
                 for p in glob.glob(os.path.join(DDIR, "DFL_02_01_matchinformation_*.xml")))


@dataclass
class Game:
    gid: str
    xy: np.ndarray          # (N, S, 2) metres, NaN = not on the pitch
    team: np.ndarray        # (S,) 0 = home, 1 = guest
    ball: np.ndarray        # (N, 2) metres
    period: np.ndarray      # (N,) int8, 1 / 2
    events: pd.DataFrame    # type, subtype, team (0/1/-1; Foul is -1), frame (0-based, global), period, x, y,
    #                         attrs (JSON string: read events["attrs"], events.attrs is pandas metadata)
    poss: np.ndarray = None        # (N,) int8 provider BallPossession: 1 home, 2 guest, 0 missing
    status: np.ndarray = None      # (N,) int8 provider BallStatus: 1 alive, 0 dead, -1 missing
    ball_z: np.ndarray = None      # (N,) metres
    ball_speed: np.ndarray = None  # (N,) provider S in km/h (not m/s); unreliable for the ball, see eda/dfl-ball.md
    frame_n: np.ndarray = None     # (N,) provider frame number N (10000.. first half, 100000.. second)
    t_ms: np.ndarray = None        # (N,) UTC epoch milliseconds
    speed: np.ndarray = None       # (N, S) provider S of each player in km/h (/3.6 for m/s)
    referee: np.ndarray = None     # (N, R, 2) referees
    players: pd.DataFrame = None   # one row per slot: person, team, shirt, position, starting, name
    info: dict = field(default_factory=dict)  # match title, competition, result, pitch size...

    @property
    def dead(self):
        return self.status == 0


# ----------------------------------------------------------------------------------- parsing

def _path(kind, gid):
    return glob.glob(os.path.join(DDIR, f"DFL_{kind}_*DFL-MAT-{gid}.xml"))[0]


def _ms(stamp):
    return int(datetime.fromisoformat(stamp).timestamp() * 1000)


def _match_info(gid):
    root = ET.parse(_path("02_01_matchinformation", gid)).getroot()
    gen = root.find(".//General").attrib
    env = root.find(".//Environment").attrib
    rows, teams = [], {}
    for t in root.iter("Team"):
        side = 0 if t.get("Role") == "home" else 1
        teams[t.get("TeamId")] = side
        for p in t.iter("Player"):
            rows.append(dict(person=p.get("PersonId"), team=side, shirt=int(p.get("ShirtNumber")),
                             position=p.get("PlayingPosition", ""), starting=p.get("Starting") == "true",
                             name=p.get("Shortname", "")))
    info = dict(title=gen.get("MatchTitle"), competition=gen.get("CompetitionName"),
                matchday=gen.get("MatchDay"), result=gen.get("Result"), kickoff=gen.get("KickoffTime"),
                pitch=(float(env.get("PitchX")), float(env.get("PitchY"))),
                home=gen.get("HomeTeamName"), guest=gen.get("GuestTeamName"),
                lineups={teams[t.get("TeamId")]: t.get("LineUp") for t in root.iter("Team")})
    return info, teams, pd.DataFrame(rows)


_FS = re.compile(r'<FrameSet GameSection="(\w+)" MatchId="[^"]*" TeamId="([^"]*)" PersonId="([^"]*)"')
_FR = re.compile(r'<Frame N="(\d+)" T="([^"]+)" X="([-\d.]+)" Y="([-\d.]+)"(?: Z="([-\d.]+)")?'
                 r'.*? S="([-\d.]+)"(?:.*?BallPossession="(\d)")?(?:.*?BallStatus="(\d)")?')


def _positions(gid):
    """{(half, team_id, person): (n, t_ms_first, x, y, z, s, poss, status)} from the raw position XML."""
    sets, cur, buf = {}, None, None
    with open(_path("04_03_positions_raw_observed", gid), encoding="utf-8") as f:
        for line in f:
            if line.startswith("<Frame "):
                m = _FR.match(line)
                buf.append((int(m[1]), m[2], float(m[3]), float(m[4]), float(m[5] or "nan"), float(m[6]),
                            int(m[7] or 0), int(m[8] or -1)))
            elif line.startswith("<FrameSet"):
                m = _FS.match(line)
                cur, buf = (m[1], m[2], m[3]), []
            elif line.startswith("</FrameSet") and cur is not None:
                n = np.array([b[0] for b in buf], np.int64)
                vals = np.array([b[2:] for b in buf], np.float32)
                times = (buf[0][1], buf[-1][1]) if buf else None
                sets.setdefault(cur, []).append((n, times, vals))
                cur = None
    return sets


def _events(gid, teams, t_ms, period):
    root = ET.parse(_path("03_02_events_raw", gid)).getroot()
    rows = []
    for ev in root.iter("Event"):
        kids = list(ev)
        if not kids:
            continue
        top = kids[0]
        chain, attrs, team = [], {}, None
        for el in top.iter():
            if el is not top:
                chain.append(el.tag)
            attrs.update({f"{el.tag}.{k}": v for k, v in el.attrib.items()})
            if team is None:
                team = el.get("Team") or el.get("WinnerTeam")
        ms = _ms(ev.get("EventTime"))
        rows.append(dict(type=top.tag, subtype="/".join(chain), team=teams.get(team, -1), t_ms=ms,
                         x=float(ev.get("X-Position", "nan")), y=float(ev.get("Y-Position", "nan")),
                         event_id=ev.get("EventId"), attrs=json.dumps(attrs, ensure_ascii=False)))
    df = pd.DataFrame(rows).sort_values("t_ms", kind="stable").reset_index(drop=True)
    idx = np.clip(np.searchsorted(t_ms, df["t_ms"].values), 0, len(t_ms) - 1)
    # distance (ms) to the nearest tracked frame: events in the half-time break or before kick-off are far
    df["frame"] = idx
    df["gap_ms"] = np.abs(t_ms[idx] - df["t_ms"].values)
    df["period"] = period[idx]
    return df


def _parse(gid):
    info, teams, roster = _match_info(gid)
    L, W = info["pitch"]
    sets = _positions(gid)
    halves = ["firstHalf", "secondHalf"]
    ball = {h: sets[(h, "BALL", p)][0] for (h, t, p) in sets if t == "BALL"}
    # global timeline = the ball frames of each half
    n_all = np.concatenate([ball[h][0] for h in halves])
    period = np.concatenate([np.full(len(ball[h][0]), i + 1, np.int8) for i, h in enumerate(halves)])
    t0 = {h: _ms(ball[h][1][0]) for h in halves}
    t_ms = np.concatenate([t0[h] + (ball[h][0] - ball[h][0][0]) * 1000 // FPS for h in halves])
    pos = {(p, n): i for i, (p, n) in enumerate(zip(period, n_all))}
    N = len(n_all)

    def to_pitch(x, y):
        return np.stack([x + L / 2, W / 2 - y], -1)

    bvals = np.concatenate([ball[h][2] for h in halves])
    persons = [p for p in roster["person"] if any((h, t, p) in sets for h in halves for t in teams)]
    roster = roster.set_index("person").loc[persons].reset_index()
    xy = np.full((N, len(persons), 2), np.nan, np.float32)
    spd = np.full((N, len(persons)), np.nan, np.float32)
    refs = sorted({p for (h, t, p) in sets if t == "referee"})
    rxy = np.full((N, len(refs), 2), np.nan, np.float32)
    for (h, t, p), chunks in sets.items():
        if t == "BALL":
            continue
        per = halves.index(h) + 1
        for n, _, v in chunks:
            idx = np.array([pos.get((per, k), -1) for k in n])
            ok = idx >= 0
            if t == "referee":
                rxy[idx[ok], refs.index(p)] = to_pitch(v[ok, 0], v[ok, 1])
            else:
                s = persons.index(p)
                xy[idx[ok], s] = to_pitch(v[ok, 0], v[ok, 1])
                spd[idx[ok], s] = v[ok, 3]
    ev = _events(gid, teams, t_ms, period)
    arrays = dict(xy=xy, team=roster["team"].values.astype(np.int8), ball=to_pitch(bvals[:, 0], bvals[:, 1]),
                  period=period, poss=bvals[:, 4].astype(np.int8), status=bvals[:, 5].astype(np.int8),
                  ball_z=bvals[:, 2], ball_speed=bvals[:, 3], frame_n=n_all, t_ms=t_ms, speed=spd, referee=rxy)
    return arrays, ev, roster, info


def load_game(gid):
    os.makedirs(CACHE, exist_ok=True)
    npz, pkl = os.path.join(CACHE, f"{gid}.npz"), os.path.join(CACHE, f"{gid}.pkl")
    if not os.path.exists(npz):
        arrays, ev, roster, info = _parse(gid)
        np.savez_compressed(npz, **arrays)
        pd.to_pickle(dict(events=ev, players=roster, info=info), pkl)
    a = dict(np.load(npz))
    meta = pd.read_pickle(pkl)
    return Game(gid=gid, events=meta["events"], players=meta["players"], info=meta["info"], **a)


def label_hapd(g):
    """Provider label as a char array in the competition alphabet: H / A (alive) or D (dead)."""
    out = np.where(g.poss == 1, "H", "A").astype("<U1")
    out[g.status != 1] = "D"
    return out


def spells(labels):
    """[(start, end_exclusive, label)] runs of a label array."""
    cut = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(labels)]
    return [(int(a), int(b), labels[a]) for a, b in zip(starts, ends)]


if __name__ == "__main__":
    for gid in MATCHES:
        g = load_game(gid)
        lab = label_hapd(g)
        print(f"{gid} {g.info['title']:<45} {g.info['result']:>4} N={len(g.period)} slots={g.xy.shape[1]} "
              f"events={len(g.events)} D={100 * (lab == 'D').mean():.1f}%", flush=True)
