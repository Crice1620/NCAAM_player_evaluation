# College Basketball Player Valuation Model


First we need to import our packages.

``` python
import requests
import re
import json
import time
import os
import pickle
import csv
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import numpy as np
from scipy import sparse
from sklearn.linear_model import RidgeCV
```

Next we need to define our functions that we are going to use to get our
model evaluations.

``` python
HEADERS = {"User-Agent": "Mozilla/5.0"}
NON_D1_PLACEHOLDER = "NON_D1_OPP"

STINTS_CACHE = "season_stints.pkl"
GAME_LOG_CACHE = "game_processing_log.json"
NAMES_CACHE = "player_names.json"
TEAMS_CACHE = "player_teams.json"
GAME_IDS_FILE = "game_ids_2025_26.csv"
SEASON_START = date(2025, 11, 3)
SEASON_END = date(2026, 4, 7)


def fetch_espn_json(url):
    resp = requests.get(url, headers=HEADERS, timeout=15)
    match = re.search(r"window\['__espnfitt__'\]\s*=\s*({.*?});\s*</script>", resp.text)
    if not match:
        return None
    return json.loads(match.group(1))


def get_game_ids_for_date(date_str):
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard"
    params = {"dates": date_str, "groups": "50", "limit": 999}
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
        data = resp.json()
        return [event["id"] for event in data.get("events", [])]
    except Exception as e:
        print(f"  [warn] failed to fetch scoreboard for {date_str}: {e}")
        return []


def get_d1_team_ids():
    MANUAL_D1_OVERRIDES = {"88", "2815", "2511"}
    standings_url = "https://www.espn.com/mens-college-basketball/standings"
    data = fetch_espn_json(standings_url)
    if data is None:
        raise RuntimeError("Failed to fetch/parse ESPN standings page")

    conferences = data["page"]["content"]["standings"]["groups"]["groups"]
    ids = set()
    for conf in conferences:
        for entry in conf.get("standings", []):
            team_id = entry.get("team", {}).get("id")
            if team_id:
                ids.add(team_id)

    before = len(ids)
    ids |= MANUAL_D1_OVERRIDES
    print(f"Found {before} D1 teams from standings, +{len(MANUAL_D1_OVERRIDES)} "
          f"manual overrides = {len(ids)} total.")
    return ids


def get_boxscore_data(game_id):
    url = f"https://www.espn.com/mens-college-basketball/boxscore/_/gameId/{game_id}"
    return fetch_espn_json(url)


def get_pbp_data(game_id):
    url = f"https://www.espn.com/mens-college-basketball/playbyplay/_/gameId/{game_id}"
    return fetch_espn_json(url)


def get_starters_and_teams(game_id):
    data = get_boxscore_data(game_id)
    if data is None:
        return None
    bxscr = data["page"]["content"]["gamepackage"].get("bxscr")
    if not bxscr:
        return None

    result = {}
    names = {}
    teams = {}  # player_id -> team display name
    for team in bxscr:
        side = "home" if team["tm"]["hm"] else "away"
        team_id = team["tm"]["id"]
        team_name = team["tm"]["dspNm"]
        starter_group = team["stats"][0]
        starter_ids = [a["athlt"]["id"] for a in starter_group.get("athlts", [])]
        result[side] = {"team_id": team_id, "starters": starter_ids, "team_name": team_name}

        for group in team["stats"]:
            for a in group.get("athlts", []):
                athlt = a.get("athlt", {})
                pid = athlt.get("id")
                name = athlt.get("dspNm")
                if pid and name:
                    names[pid] = name
                    teams[pid] = team_name

    result["_names"] = names
    result["_teams"] = teams
    return result


def build_lineups(game_id, d1_team_ids):
    box_info = get_starters_and_teams(game_id)
    if box_info is None or "home" not in box_info or "away" not in box_info:
        return None, {}, {}
    if len(box_info["home"]["starters"]) != 5 or len(box_info["away"]["starters"]) != 5:
        return None, {}, {}

    names = dict(box_info.get("_names", {}))
    teams = dict(box_info.get("_teams", {}))

    pbp_data = get_pbp_data(game_id)
    if pbp_data is None:
        return None, names, teams
    plays = pbp_data["page"]["content"]["gamepackage"].get("pbp", {}).get("plays", [])
    if not plays:
        return None, names, teams

    n_subs = sum(1 for p in plays if p.get("type", {}).get("txt") == "Substitution")
    if n_subs == 0:
        return None, names, teams

    is_d1 = {
        "home": box_info["home"]["team_id"] in d1_team_ids,
        "away": box_info["away"]["team_id"] in d1_team_ids,
    }

    def maybe_placeholder(side, player_id):
        return player_id if is_d1[side] else NON_D1_PLACEHOLDER

    lineup = {}
    for side in ("home", "away"):
        starters = box_info[side]["starters"]
        lineup[side] = set(starters) if is_d1[side] else {NON_D1_PLACEHOLDER}

    tagged = []
    for p in plays:
        if p.get("type", {}).get("txt") == "Substitution":
            side = p.get("homeAway")
            athlete = p.get("athlete", {})
            player_id = athlete.get("id")
            if player_id and athlete.get("name"):
                names.setdefault(player_id, athlete["name"])
                if side in ("home", "away"):
                    teams.setdefault(player_id, box_info[side]["team_name"])
            if side in ("home", "away") and player_id:
                pid = maybe_placeholder(side, player_id)
                if pid == NON_D1_PLACEHOLDER:
                    pass
                elif "subbing in" in p.get("text", ""):
                    lineup[side].add(pid)
                elif "subbing out" in p.get("text", ""):
                    lineup[side].discard(pid)

        tagged.append({
            **p,
            "home_lineup": set(lineup["home"]),
            "away_lineup": set(lineup["away"]),
            "home_team_id": box_info["home"]["team_id"],
            "away_team_id": box_info["away"]["team_id"],
            "home_is_d1": is_d1["home"],
            "away_is_d1": is_d1["away"],
        })

    return tagged, names, teams


def expected_size(side_is_d1):
    return 5 if side_is_d1 else 1


def patch_lineups(tagged):
    last_good = {"home": None, "away": None}
    n_bad = 0
    for row in tagged:
        for side in ("home", "away"):
            exp = expected_size(row[f"{side}_is_d1"])
            if len(row[f"{side}_lineup"]) == exp:
                last_good[side] = row[f"{side}_lineup"]
            else:
                n_bad += 1
                if last_good[side] is not None:
                    row[f"{side}_lineup"] = last_good[side]
    start_idx = 0
    for i, row in enumerate(tagged):
        h_ok = len(row["home_lineup"]) == expected_size(row["home_is_d1"])
        a_ok = len(row["away_lineup"]) == expected_size(row["away_is_d1"])
        if h_ok and a_ok:
            start_idx = i
            break
    return tagged[start_idx:], n_bad


POSSESSION_END_TYPES = {
    "JumpShot", "LayUpShot", "DunkShot", "MadeFreeThrow",
    "Lost Ball Turnover", "Bad Pass Turnover", "Traveling Turnover",
    "Offensive Foul Turnover", "Defensive Rebound",
}


def build_stints(tagged, game_id):
    stints = []
    if not tagged:
        return stints

    def lineup_key(row):
        return (tuple(sorted(row["home_lineup"])), tuple(sorted(row["away_lineup"])))

    current_key = lineup_key(tagged[0])
    start_i = 0
    home_start_score = tagged[0].get("hmScr", 0) or 0
    away_start_score = tagged[0].get("awScr", 0) or 0
    n_poss_events = 0

    def flush(end_i):
        row0 = tagged[start_i]
        home_pts = (tagged[end_i].get("hmScr", 0) or 0) - home_start_score
        away_pts = (tagged[end_i].get("awScr", 0) or 0) - away_start_score
        if n_poss_events > 0:
            poss_est = max(n_poss_events / 2, 0.5)
            stints.append({
                "game_id": game_id,
                "home_lineup": frozenset(row0["home_lineup"]),
                "away_lineup": frozenset(row0["away_lineup"]),
                "home_pts": home_pts,
                "away_pts": away_pts,
                "poss_est": poss_est,
                "margin_per100": 100 * (home_pts - away_pts) / poss_est,
            })

    for i, row in enumerate(tagged):
        key = lineup_key(row)
        if key != current_key:
            flush(i - 1)
            start_i = i
            current_key = key
            home_start_score = row.get("hmScr", 0) or 0
            away_start_score = row.get("awScr", 0) or 0
            n_poss_events = 0
        if row.get("type", {}).get("txt") in POSSESSION_END_TYPES:
            n_poss_events += 1

    flush(len(tagged) - 1)
    return stints


def process_game(game_id, d1_team_ids):
    try:
        tagged, names, teams = build_lineups(game_id, d1_team_ids)
        if tagged is None:
            return game_id, "no_subs_or_no_starters", [], names, teams, []
        patched, n_bad = patch_lineups(tagged)
        if not patched:
            return game_id, "unrecoverable", [], names, teams, []
        stints = build_stints(patched, game_id)

        non_d1_teams_seen = []
        if tagged:
            row0 = tagged[0]
            if not row0["home_is_d1"]:
                non_d1_teams_seen.append(row0["home_team_id"])
            if not row0["away_is_d1"]:
                non_d1_teams_seen.append(row0["away_team_id"])

        return game_id, f"ok(n_bad={n_bad})", stints, names, teams, non_d1_teams_seen
    except Exception as e:
        return game_id, f"error: {e}", [], {}, {}, []


def process_season(game_ids, max_workers=5, non_d1_warn_threshold=2):
    d1_team_ids = get_d1_team_ids()

    all_stints = []
    log = {}
    player_names = {}
    player_teams = {}
    non_d1_team_counts = Counter()
    if os.path.exists(GAME_LOG_CACHE):
        with open(GAME_LOG_CACHE, "r") as f:
            log = json.load(f)
    if os.path.exists(STINTS_CACHE):
        with open(STINTS_CACHE, "rb") as f:
            all_stints = pickle.load(f)
    if os.path.exists(NAMES_CACHE):
        with open(NAMES_CACHE, "r") as f:
            player_names = json.load(f)
    if os.path.exists(TEAMS_CACHE):
        with open(TEAMS_CACHE, "r") as f:
            player_teams = json.load(f)

    remaining = [gid for gid in game_ids if gid not in log]
    print(f"{len(log)} games already processed, {len(remaining)} remaining.")

    processed_since_save = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_game, gid, d1_team_ids): gid for gid in remaining}
        for future in as_completed(futures):
            gid = futures[future]
            _, status, stints, names, teams, non_d1_seen = future.result()
            log[gid] = status
            all_stints.extend(stints)
            player_names.update(names)
            player_teams.update(teams)
            non_d1_team_counts.update(non_d1_seen)
            processed_since_save += 1

            if processed_since_save % 50 == 0:
                with open(GAME_LOG_CACHE, "w") as f:
                    json.dump(log, f)
                with open(STINTS_CACHE, "wb") as f:
                    pickle.dump(all_stints, f)
                with open(NAMES_CACHE, "w") as f:
                    json.dump(player_names, f)
                with open(TEAMS_CACHE, "w") as f:
                    json.dump(player_teams, f)
                print(f"  checkpointed at {processed_since_save} new games "
                      f"({len(log)} total, {len(all_stints)} stints so far)")

    with open(GAME_LOG_CACHE, "w") as f:
        json.dump(log, f)
    with open(STINTS_CACHE, "wb") as f:
        pickle.dump(all_stints, f)
    with open(NAMES_CACHE, "w") as f:
        json.dump(player_names, f)
    with open(TEAMS_CACHE, "w") as f:
        json.dump(player_teams, f)

    status_counts = Counter(s.split("(")[0] for s in log.values())
    print("\n=== GAME PROCESSING SUMMARY ===")
    for status, n in status_counts.items():
        print(f"{status}: {n}")
    print(f"total stints collected: {len(all_stints)}")

    suspects = [(tid, n) for tid, n in non_d1_team_counts.items() if n > non_d1_warn_threshold]
    if suspects:
        suspects.sort(key=lambda x: -x[1])
        print(f"\n=== WARNING: possible misclassified D1 teams ===")
        for tid, n in suspects:
            print(f"  team_id {tid}: appeared {n} times")
    else:
        print(f"\nNo teams appeared as 'non-D1' more than {non_d1_warn_threshold} times.")

    return all_stints, log, player_names, player_teams


def fit_rapm(all_stints, player_names=None, player_teams=None, min_stints_played=10):
    player_names = player_names or {}
    player_teams = player_teams or {}
    all_players = sorted({p for s in all_stints for p in list(s["home_lineup"]) + list(s["away_lineup"])})
    col_idx = {p: i for i, p in enumerate(all_players)}
    n_stints = len(all_stints)
    n_players = len(all_players)

    print(f"Building sparse design matrix: {n_stints} stints x {n_players} players...")

    rows, cols, vals = [], [], []
    y = np.zeros(n_stints)
    w = np.zeros(n_stints)

    for i, s in enumerate(all_stints):
        for p in s["home_lineup"]:
            rows.append(i); cols.append(col_idx[p]); vals.append(1.0)
        for p in s["away_lineup"]:
            rows.append(i); cols.append(col_idx[p]); vals.append(-1.0)
        y[i] = s["margin_per100"]
        w[i] = s["poss_est"]

    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n_stints, n_players))

    stint_counts = np.asarray((X != 0).sum(axis=0)).flatten()
    keep_mask = stint_counts >= min_stints_played
    X = X[:, keep_mask]
    kept_players = [p for p, keep in zip(all_players, keep_mask) if keep]

    print(f"Fitting ridge regression on {X.shape[1]} players "
          f"(dropped {n_players - X.shape[1]} with <{min_stints_played} stints)...")

    model = RidgeCV(alphas=np.logspace(-2, 4, 20))
    model.fit(X, y, sample_weight=w)

    ratings = sorted(
        [(pid, player_names.get(pid, pid), player_teams.get(pid, ""), coef, n)
         for pid, coef, n in zip(kept_players, model.coef_, stint_counts[keep_mask])],
        key=lambda x: -x[3]
    )
    return ratings, model.alpha_
```

Lastly we just need to run this for the 2025-26 season to get an output
for our players. First we wanna start by getting a value for each player
and getting their team names.

``` python
# ============================================================
# RUN EVERYTHING
# ============================================================
if os.path.exists(GAME_IDS_FILE):
    print(f"Found existing {GAME_IDS_FILE}, loading instead of re-fetching.")
    with open(GAME_IDS_FILE, "r") as f:
        game_ids = [row[0] for row in csv.reader(f)][1:]
else:
    all_ids = set()
    n_days = (SEASON_END - SEASON_START).days
    print(f"Scanning {n_days} days of schedule data to build game ID list...")
    for i in range(n_days + 1):
        d = SEASON_START + timedelta(days=i)
        date_str = d.strftime("%Y%m%d")
        ids = get_game_ids_for_date(date_str)
        all_ids.update(ids)
        if i % 20 == 0:
            print(f"  ...{d} ({i}/{n_days} days), {len(all_ids)} unique games so far")
        time.sleep(0.2)

    game_ids = sorted(all_ids)
    with open(GAME_IDS_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["game_id"])
        for gid in game_ids:
            writer.writerow([gid])
    print(f"Done. {len(game_ids)} unique games found, saved to {GAME_IDS_FILE}")

print(f"{len(game_ids)} games loaded")

for fname in [GAME_LOG_CACHE, STINTS_CACHE, NAMES_CACHE, TEAMS_CACHE]:
    if os.path.exists(fname):
        os.remove(fname)
        print(f"removed {fname}")

all_stints, log, player_names, player_teams = process_season(game_ids)

if not all_stints:
    raise RuntimeError("No usable stints produced - check log for why.")

ratings, best_alpha = fit_rapm(all_stints, player_names, player_teams)
print(f"\nBest ridge alpha: {best_alpha}")
```

    Scanning 155 days of schedule data to build game ID list...
      ...2025-11-03 (0/155 days), 169 unique games so far
      ...2025-11-23 (20/155 days), 1181 unique games so far
      ...2025-12-13 (40/155 days), 2132 unique games so far
      ...2026-01-02 (60/155 days), 2823 unique games so far
      ...2026-01-22 (80/155 days), 3833 unique games so far
      ...2026-02-11 (100/155 days), 4787 unique games so far
      ...2026-03-03 (120/155 days), 5786 unique games so far
      ...2026-03-23 (140/155 days), 6289 unique games so far
    Done. 6318 unique games found, saved to game_ids_2025_26.csv
    6318 games loaded
    Found 365 D1 teams from standings, +3 manual overrides = 365 total.
    0 games already processed, 6318 remaining.
      checkpointed at 50 new games (50 total, 1927 stints so far)
      checkpointed at 100 new games (100 total, 3680 stints so far)
      checkpointed at 150 new games (150 total, 5503 stints so far)
      checkpointed at 200 new games (200 total, 7459 stints so far)
      checkpointed at 250 new games (250 total, 9022 stints so far)
      checkpointed at 300 new games (300 total, 10586 stints so far)
      checkpointed at 350 new games (350 total, 12334 stints so far)
      checkpointed at 400 new games (400 total, 14129 stints so far)
      checkpointed at 450 new games (450 total, 16107 stints so far)
      checkpointed at 500 new games (500 total, 18031 stints so far)
      checkpointed at 550 new games (550 total, 19974 stints so far)
      checkpointed at 600 new games (600 total, 22001 stints so far)
      checkpointed at 650 new games (650 total, 23706 stints so far)
      checkpointed at 700 new games (700 total, 25411 stints so far)
      checkpointed at 750 new games (750 total, 26982 stints so far)
      checkpointed at 800 new games (800 total, 28681 stints so far)
      checkpointed at 850 new games (850 total, 30627 stints so far)
      checkpointed at 900 new games (900 total, 32438 stints so far)
      checkpointed at 950 new games (950 total, 34350 stints so far)
      checkpointed at 1000 new games (1000 total, 36430 stints so far)
      checkpointed at 1050 new games (1050 total, 38216 stints so far)
      checkpointed at 1100 new games (1100 total, 40005 stints so far)
      checkpointed at 1150 new games (1150 total, 42009 stints so far)
      checkpointed at 1200 new games (1200 total, 43730 stints so far)
      checkpointed at 1250 new games (1250 total, 45400 stints so far)
      checkpointed at 1300 new games (1300 total, 46930 stints so far)
      checkpointed at 1350 new games (1350 total, 48616 stints so far)
      checkpointed at 1400 new games (1400 total, 50428 stints so far)
      checkpointed at 1450 new games (1450 total, 51970 stints so far)
      checkpointed at 1500 new games (1500 total, 53718 stints so far)
      checkpointed at 1550 new games (1550 total, 55343 stints so far)
      checkpointed at 1600 new games (1600 total, 57135 stints so far)
      checkpointed at 1650 new games (1650 total, 58920 stints so far)
      checkpointed at 1700 new games (1700 total, 60556 stints so far)
      checkpointed at 1750 new games (1750 total, 62207 stints so far)
      checkpointed at 1800 new games (1800 total, 64067 stints so far)
      checkpointed at 1850 new games (1850 total, 65887 stints so far)
      checkpointed at 1900 new games (1900 total, 67776 stints so far)
      checkpointed at 1950 new games (1950 total, 69718 stints so far)
      checkpointed at 2000 new games (2000 total, 71490 stints so far)
      checkpointed at 2050 new games (2050 total, 73248 stints so far)
      checkpointed at 2100 new games (2100 total, 75148 stints so far)
      checkpointed at 2150 new games (2150 total, 76986 stints so far)
      checkpointed at 2200 new games (2200 total, 78683 stints so far)
      checkpointed at 2250 new games (2250 total, 80387 stints so far)
      checkpointed at 2300 new games (2300 total, 82174 stints so far)
      checkpointed at 2350 new games (2350 total, 84026 stints so far)
      checkpointed at 2400 new games (2400 total, 85907 stints so far)
      checkpointed at 2450 new games (2450 total, 87753 stints so far)
      checkpointed at 2500 new games (2500 total, 89618 stints so far)
      checkpointed at 2550 new games (2550 total, 91512 stints so far)
      checkpointed at 2600 new games (2600 total, 93158 stints so far)
      checkpointed at 2650 new games (2650 total, 94745 stints so far)
      checkpointed at 2700 new games (2700 total, 96525 stints so far)
      checkpointed at 2750 new games (2750 total, 98205 stints so far)
      checkpointed at 2800 new games (2800 total, 99785 stints so far)
      checkpointed at 2850 new games (2850 total, 101577 stints so far)
      checkpointed at 2900 new games (2900 total, 103390 stints so far)
      checkpointed at 2950 new games (2950 total, 105029 stints so far)
      checkpointed at 3000 new games (3000 total, 106831 stints so far)
      checkpointed at 3050 new games (3050 total, 108660 stints so far)
      checkpointed at 3100 new games (3100 total, 110462 stints so far)
      checkpointed at 3150 new games (3150 total, 112293 stints so far)
      checkpointed at 3200 new games (3200 total, 114079 stints so far)
      checkpointed at 3250 new games (3250 total, 115840 stints so far)
      checkpointed at 3300 new games (3300 total, 117714 stints so far)
      checkpointed at 3350 new games (3350 total, 119407 stints so far)
      checkpointed at 3400 new games (3400 total, 121097 stints so far)
      checkpointed at 3450 new games (3450 total, 122818 stints so far)
      checkpointed at 3500 new games (3500 total, 124507 stints so far)
      checkpointed at 3550 new games (3550 total, 126348 stints so far)
      checkpointed at 3600 new games (3600 total, 128123 stints so far)
      checkpointed at 3650 new games (3650 total, 129983 stints so far)
      checkpointed at 3700 new games (3700 total, 132012 stints so far)
      checkpointed at 3750 new games (3750 total, 133674 stints so far)
      checkpointed at 3800 new games (3800 total, 135481 stints so far)
      checkpointed at 3850 new games (3850 total, 137174 stints so far)
      checkpointed at 3900 new games (3900 total, 138816 stints so far)
      checkpointed at 3950 new games (3950 total, 140502 stints so far)
      checkpointed at 4000 new games (4000 total, 142135 stints so far)
      checkpointed at 4050 new games (4050 total, 143790 stints so far)
      checkpointed at 4100 new games (4100 total, 145414 stints so far)
      checkpointed at 4150 new games (4150 total, 147053 stints so far)
      checkpointed at 4200 new games (4200 total, 148825 stints so far)
      checkpointed at 4250 new games (4250 total, 150555 stints so far)
      checkpointed at 4300 new games (4300 total, 152263 stints so far)
      checkpointed at 4350 new games (4350 total, 153927 stints so far)
      checkpointed at 4400 new games (4400 total, 155452 stints so far)
      checkpointed at 4450 new games (4450 total, 157066 stints so far)
      checkpointed at 4500 new games (4500 total, 158814 stints so far)
      checkpointed at 4550 new games (4550 total, 160330 stints so far)
      checkpointed at 4600 new games (4600 total, 161973 stints so far)
      checkpointed at 4650 new games (4650 total, 163721 stints so far)
      checkpointed at 4700 new games (4700 total, 165329 stints so far)
      checkpointed at 4750 new games (4750 total, 167130 stints so far)
      checkpointed at 4800 new games (4800 total, 168846 stints so far)
      checkpointed at 4850 new games (4850 total, 170557 stints so far)
      checkpointed at 4900 new games (4900 total, 172406 stints so far)
      checkpointed at 4950 new games (4950 total, 174142 stints so far)
      checkpointed at 5000 new games (5000 total, 175629 stints so far)
      checkpointed at 5050 new games (5050 total, 177417 stints so far)
      checkpointed at 5100 new games (5100 total, 179165 stints so far)
      checkpointed at 5150 new games (5150 total, 180891 stints so far)
      checkpointed at 5200 new games (5200 total, 182362 stints so far)
      checkpointed at 5250 new games (5250 total, 183890 stints so far)
      checkpointed at 5300 new games (5300 total, 185461 stints so far)
      checkpointed at 5350 new games (5350 total, 187170 stints so far)
      checkpointed at 5400 new games (5400 total, 188828 stints so far)
      checkpointed at 5450 new games (5450 total, 190610 stints so far)
      checkpointed at 5500 new games (5500 total, 192177 stints so far)
      checkpointed at 5550 new games (5550 total, 193438 stints so far)
      checkpointed at 5600 new games (5600 total, 194930 stints so far)
      checkpointed at 5650 new games (5650 total, 196871 stints so far)
      checkpointed at 5700 new games (5700 total, 198448 stints so far)
      checkpointed at 5750 new games (5750 total, 199966 stints so far)
      checkpointed at 5800 new games (5800 total, 201655 stints so far)
      checkpointed at 5850 new games (5850 total, 203417 stints so far)
      checkpointed at 5900 new games (5900 total, 204743 stints so far)
      checkpointed at 5950 new games (5950 total, 206429 stints so far)
      checkpointed at 6000 new games (6000 total, 208198 stints so far)
      checkpointed at 6050 new games (6050 total, 209854 stints so far)
      checkpointed at 6100 new games (6100 total, 211531 stints so far)
      checkpointed at 6150 new games (6150 total, 213373 stints so far)
      checkpointed at 6200 new games (6200 total, 215051 stints so far)
      checkpointed at 6250 new games (6250 total, 216733 stints so far)
      checkpointed at 6300 new games (6300 total, 218429 stints so far)

    === GAME PROCESSING SUMMARY ===
    ok: 6266
    no_subs_or_no_starters: 52
    total stints collected: 219066

    === WARNING: possible misclassified D1 teams ===
      team_id 3229: appeared 10 times
      team_id 128256: appeared 9 times
      team_id 3246: appeared 7 times
      team_id 130201: appeared 7 times
      team_id 124946: appeared 5 times
      team_id 3134: appeared 5 times
      team_id 3120: appeared 5 times
      team_id 108806: appeared 5 times
      team_id 2648: appeared 4 times
      team_id 111166: appeared 4 times
      team_id 2081: appeared 4 times
      team_id 3077: appeared 4 times
      team_id 512: appeared 3 times
      team_id 2225: appeared 3 times
      team_id 130195: appeared 3 times
      team_id 126751: appeared 3 times
      team_id 3164: appeared 3 times
      team_id 128438: appeared 3 times
      team_id 3166: appeared 3 times
      team_id 3167: appeared 3 times
      team_id 2937: appeared 3 times
      team_id 2903: appeared 3 times
      team_id 123362: appeared 3 times
      team_id 3174: appeared 3 times
      team_id 130183: appeared 3 times
      team_id 2124: appeared 3 times
      team_id 3243: appeared 3 times
      team_id 2027: appeared 3 times
      team_id 128342: appeared 3 times
      team_id 108942: appeared 3 times
      team_id 3189: appeared 3 times
      team_id 3238: appeared 3 times
      team_id 2576: appeared 3 times
      team_id 2424: appeared 3 times
      team_id 3083: appeared 3 times
    Building sparse design matrix: 219066 stints x 5015 players...
    Fitting ridge regression on 4707 players (dropped 308 with <10 stints)...

    Best ridge alpha: 1128.8378916846884

We need to get a team value for each team. We are gonna do this by
taking the sum of the rapm value for each player to make a team value.
Then we will sum the number of stints for the team across the season by
summing the number of stints for each player on the roster. Next, we
take the total team RAPM and multiply it by the total number of stints
the team had in the season to get their season total of RAPM. Lastly, we
will take their season total and put it over their number of stints to
get a stints weighted RAPM metric. This allows us to better analyze how
each team performs.

``` python
def build_team_weighted_rapm(ratings, non_d1_placeholder=NON_D1_PLACEHOLDER):
    """
    Aggregates player-level RAPM into a team-level weighted average,
    weighted by n_stints -- equivalent to:
        SUMPRODUCT((D=team)*E*F) / SUMIF(D,team,F)
    where E=rapm, F=n_stints, D=team.
    """
    from collections import defaultdict

    numerator = defaultdict(float)   # sum(rapm * n_stints) per team
    denominator = defaultdict(float) # sum(n_stints) per team

    for pid, name, team, rapm, n_stints in ratings:
        if team == non_d1_placeholder or not team:
            continue
        numerator[team] += rapm * n_stints
        denominator[team] += n_stints

    team_rows = []
    for team, denom in denominator.items():
        if denom == 0:
            continue  # avoid the same divide-by-zero issue you'd hit in Excel
        num = numerator[team]
        weighted_rapm = num / denom
        team_rows.append((team, weighted_rapm, num, denom))

    # sort best team RAPM first, matching your ratings sort convention
    team_rows.sort(key=lambda x: -x[1])
    return team_rows


team_ratings = build_team_weighted_rapm(ratings)
```

To finish the data collection process, I then outputted the csv to my
data to my folder. Then I can see where each team lands in the dataset
and how they compare.

``` python
OUTPUT_DIR = r"C:\Users\caleb\OneDrive\Documents\School\Grad School\Summer\Python for Data Analytics"
os.makedirs(OUTPUT_DIR, exist_ok=True)

team_output_path = os.path.join(OUTPUT_DIR, "rapm_team_weighted.csv")
with open(team_output_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["team", "weighted_rapm", "numerator_sumproduct", "denominator_sumif"])
    for team, weighted_rapm, num, denom in team_ratings:
        writer.writerow([team, round(weighted_rapm, 6), round(num, 3), round(denom, 3)])
print(f"Team-level weighted RAPM ({len(team_ratings)} teams) saved to {team_output_path}")

print(f"\nTop 15 teams by weighted RAPM:")
print(f"{'Team':<28}{'Weighted RAPM':>15}{'n_stints_total':>16}")
for team, weighted_rapm, num, denom in team_ratings[:15]:
    print(f"{team:<28}{weighted_rapm:>15.3f}{denom:>16.0f}")

output_path = os.path.join(OUTPUT_DIR, "rapm_results.csv")

with open(output_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["athlete_id", "name", "team", "rapm", "n_stints"])
    for pid, name, team, rapm, n_stints in ratings:
        writer.writerow([pid, name, team, round(float(rapm), 3), int(n_stints)])
print(f"Full ranked list ({len(ratings)} players) saved to {output_path}")

print(f"\nTop 25 players by RAPM:")
print(f"{'Player':<28}{'Team':<24}{'RAPM':>8}{'Stints':>10}")
for pid, name, team, rapm, n_stints in ratings[:25]:
    display = name if name != NON_D1_PLACEHOLDER else "(non-D1 opponents, ignore)"
    print(f"{display:<28}{team:<24}{rapm:>8.2f}{n_stints:>10}")

import subprocess
subprocess.Popen(['start', 'excel', output_path], shell=True)
```

    Team-level weighted RAPM (365 teams) saved to C:\Users\caleb\OneDrive\Documents\School\Grad School\Summer\Python for Data Analytics\rapm_team_weighted.csv

    Top 15 teams by weighted RAPM:
    Team                          Weighted RAPM  n_stints_total
    Michigan Wolverines                   5.043            7700
    Duke Blue Devils                      4.771            6255
    Arizona Wildcats                      4.326            6780
    Illinois Fighting Illini              4.310            5935
    Florida Gators                        4.306            6505
    Iowa State Cyclones                   4.245            6910
    Houston Cougars                       4.035            6276
    Purdue Boilermakers                   3.907            6165
    Gonzaga Bulldogs                      3.801            6050
    UConn Huskies                         3.778            7501
    Michigan State Spartans               3.623            6815
    St. John's Red Storm                  3.502            7206
    Vanderbilt Commodores                 3.475            7105
    Nebraska Cornhuskers                  3.468            5290
    Tennessee Volunteers                  3.390            7127
    Full ranked list (4707 players) saved to C:\Users\caleb\OneDrive\Documents\School\Grad School\Summer\Python for Data Analytics\rapm_results.csv

    Top 25 players by RAPM:
    Player                      Team                        RAPM    Stints
    Yaxel Lendeborg             Michigan Wolverines        12.73      1134
    Flory Bidunga               Kansas Jayhawks             9.84       846
    MJ Collins Jr.              Utah State Aggies           9.05       956
    Ja'Kobi Gillespie           Tennessee Volunteers        9.04      1198
    Cameron Boozer              Duke Blue Devils            9.03      1005
    Henri Veesaar               North Carolina Tar Heels    8.63       774
    Joshua Jefferson            Iowa State Cyclones         8.53       980
    Fletcher Loyer              Purdue Boilermakers         8.09       840
    Jaxon Kohler                Michigan State Spartans     7.80       879
    Robbie Avila                Saint Louis Billikens       7.68       745
    Motiejus Krivas             Arizona Wildcats            7.66       789
    Tucker DeVries              Indiana Hoosiers            7.57       846
    Bruce Thornton              Ohio State Buckeyes         7.46      1112
    Milan Momcilovic            Iowa State Cyclones         7.38      1002
    Pryce Sandfort              Nebraska Cornhuskers        7.37       855
    Keaton Wagler               Illinois Fighting Illini    7.34       980
    Joseph Tugler               Houston Cougars             7.32       678
    Jake Ensminger              Santa Clara Broncos         7.32       820
    Cameron Carr                Baylor Bears                7.29       910
    Trevian Carson              North Dakota State Bison    7.26      1001
    AJ Dybantsa                 BYU Cougars                 7.26      1060
    Quadir Copeland             NC State Wolfpack           7.02       727
    Jeremy Fears Jr.            Michigan State Spartans     6.98      1064
    Bennett Stirtz              Iowa Hawkeyes               6.92      1146
    Duke Brennan                Villanova Wildcats          6.87       830

    <Popen: returncode: None args: ['start', 'excel', 'C:\\Users\\caleb\\OneDriv...>
