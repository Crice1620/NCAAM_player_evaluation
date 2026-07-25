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

    Found existing game_ids_2025_26.csv, loading instead of re-fetching.
    6318 games loaded
    removed game_processing_log.json
    removed season_stints.pkl
    removed player_names.json
    removed player_teams.json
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
      checkpointed at 450 new games (450 total, 16105 stints so far)
      checkpointed at 500 new games (500 total, 18023 stints so far)
      checkpointed at 550 new games (550 total, 19974 stints so far)
      checkpointed at 600 new games (600 total, 22001 stints so far)
      checkpointed at 650 new games (650 total, 23703 stints so far)
      checkpointed at 700 new games (700 total, 25416 stints so far)
      checkpointed at 750 new games (750 total, 26991 stints so far)
      checkpointed at 800 new games (800 total, 28675 stints so far)
      checkpointed at 850 new games (850 total, 30621 stints so far)
      checkpointed at 900 new games (900 total, 32447 stints so far)
      checkpointed at 950 new games (950 total, 34350 stints so far)
      checkpointed at 1000 new games (1000 total, 36420 stints so far)
      checkpointed at 1050 new games (1050 total, 38222 stints so far)
      checkpointed at 1100 new games (1100 total, 40011 stints so far)
      checkpointed at 1150 new games (1150 total, 41994 stints so far)
      checkpointed at 1200 new games (1200 total, 43716 stints so far)
      checkpointed at 1250 new games (1250 total, 45400 stints so far)
      checkpointed at 1300 new games (1300 total, 46930 stints so far)
      checkpointed at 1350 new games (1350 total, 48617 stints so far)
      checkpointed at 1400 new games (1400 total, 50423 stints so far)
      checkpointed at 1450 new games (1450 total, 51970 stints so far)
      checkpointed at 1500 new games (1500 total, 53716 stints so far)
      checkpointed at 1550 new games (1550 total, 55331 stints so far)
      checkpointed at 1600 new games (1600 total, 57150 stints so far)
      checkpointed at 1650 new games (1650 total, 58920 stints so far)
      checkpointed at 1700 new games (1700 total, 60556 stints so far)
      checkpointed at 1750 new games (1750 total, 62183 stints so far)
      checkpointed at 1800 new games (1800 total, 64067 stints so far)
      checkpointed at 1850 new games (1850 total, 65888 stints so far)
      checkpointed at 1900 new games (1900 total, 67776 stints so far)
      checkpointed at 1950 new games (1950 total, 69730 stints so far)
      checkpointed at 2000 new games (2000 total, 71451 stints so far)
      checkpointed at 2050 new games (2050 total, 73221 stints so far)
      checkpointed at 2100 new games (2100 total, 75145 stints so far)
      checkpointed at 2150 new games (2150 total, 76987 stints so far)
      checkpointed at 2200 new games (2200 total, 78683 stints so far)
      checkpointed at 2250 new games (2250 total, 80387 stints so far)
      checkpointed at 2300 new games (2300 total, 82174 stints so far)
      checkpointed at 2350 new games (2350 total, 84026 stints so far)
      checkpointed at 2400 new games (2400 total, 85913 stints so far)
      checkpointed at 2450 new games (2450 total, 87760 stints so far)
      checkpointed at 2500 new games (2500 total, 89640 stints so far)
      checkpointed at 2550 new games (2550 total, 91513 stints so far)
      checkpointed at 2600 new games (2600 total, 93156 stints so far)
      checkpointed at 2650 new games (2650 total, 94745 stints so far)
      checkpointed at 2700 new games (2700 total, 96514 stints so far)
      checkpointed at 2750 new games (2750 total, 98205 stints so far)
      checkpointed at 2800 new games (2800 total, 99793 stints so far)
      checkpointed at 2850 new games (2850 total, 101577 stints so far)
      checkpointed at 2900 new games (2900 total, 103390 stints so far)
      checkpointed at 2950 new games (2950 total, 105028 stints so far)
      checkpointed at 3000 new games (3000 total, 106826 stints so far)
      checkpointed at 3050 new games (3050 total, 108660 stints so far)
      checkpointed at 3100 new games (3100 total, 110439 stints so far)
      checkpointed at 3150 new games (3150 total, 112310 stints so far)
      checkpointed at 3200 new games (3200 total, 114079 stints so far)
      checkpointed at 3250 new games (3250 total, 115851 stints so far)
      checkpointed at 3300 new games (3300 total, 117701 stints so far)
      checkpointed at 3350 new games (3350 total, 119407 stints so far)
      checkpointed at 3400 new games (3400 total, 121098 stints so far)
      checkpointed at 3450 new games (3450 total, 122823 stints so far)
      checkpointed at 3500 new games (3500 total, 124521 stints so far)
      checkpointed at 3550 new games (3550 total, 126348 stints so far)
      checkpointed at 3600 new games (3600 total, 128123 stints so far)
      checkpointed at 3650 new games (3650 total, 129960 stints so far)
      checkpointed at 3700 new games (3700 total, 132025 stints so far)
      checkpointed at 3750 new games (3750 total, 133674 stints so far)
      checkpointed at 3800 new games (3800 total, 135479 stints so far)
      checkpointed at 3850 new games (3850 total, 137174 stints so far)
      checkpointed at 3900 new games (3900 total, 138816 stints so far)
      checkpointed at 3950 new games (3950 total, 140495 stints so far)
      checkpointed at 4000 new games (4000 total, 142136 stints so far)
      checkpointed at 4050 new games (4050 total, 143790 stints so far)
      checkpointed at 4100 new games (4100 total, 145414 stints so far)
      checkpointed at 4150 new games (4150 total, 147063 stints so far)
      checkpointed at 4200 new games (4200 total, 148825 stints so far)
      checkpointed at 4250 new games (4250 total, 150558 stints so far)
      checkpointed at 4300 new games (4300 total, 152263 stints so far)
      checkpointed at 4350 new games (4350 total, 153927 stints so far)
      checkpointed at 4400 new games (4400 total, 155462 stints so far)
      checkpointed at 4450 new games (4450 total, 157070 stints so far)
      checkpointed at 4500 new games (4500 total, 158814 stints so far)
      checkpointed at 4550 new games (4550 total, 160332 stints so far)
      checkpointed at 4600 new games (4600 total, 161978 stints so far)
      checkpointed at 4650 new games (4650 total, 163721 stints so far)
      checkpointed at 4700 new games (4700 total, 165338 stints so far)
      checkpointed at 4750 new games (4750 total, 167130 stints so far)
      checkpointed at 4800 new games (4800 total, 168856 stints so far)
      checkpointed at 4850 new games (4850 total, 170552 stints so far)
      checkpointed at 4900 new games (4900 total, 172406 stints so far)
      checkpointed at 4950 new games (4950 total, 174142 stints so far)
      checkpointed at 5000 new games (5000 total, 175636 stints so far)
      checkpointed at 5050 new games (5050 total, 177417 stints so far)
      checkpointed at 5100 new games (5100 total, 179158 stints so far)
      checkpointed at 5150 new games (5150 total, 180892 stints so far)
      checkpointed at 5200 new games (5200 total, 182362 stints so far)
      checkpointed at 5250 new games (5250 total, 183881 stints so far)
      checkpointed at 5300 new games (5300 total, 185464 stints so far)
      checkpointed at 5350 new games (5350 total, 187170 stints so far)
      checkpointed at 5400 new games (5400 total, 188803 stints so far)
      checkpointed at 5450 new games (5450 total, 190589 stints so far)
      checkpointed at 5500 new games (5500 total, 192133 stints so far)
      checkpointed at 5550 new games (5550 total, 193426 stints so far)
      checkpointed at 5600 new games (5600 total, 194930 stints so far)
      checkpointed at 5650 new games (5650 total, 196871 stints so far)
      checkpointed at 5700 new games (5700 total, 198448 stints so far)
      checkpointed at 5750 new games (5750 total, 199958 stints so far)
      checkpointed at 5800 new games (5800 total, 201655 stints so far)
      checkpointed at 5850 new games (5850 total, 203389 stints so far)
      checkpointed at 5900 new games (5900 total, 204734 stints so far)
      checkpointed at 5950 new games (5950 total, 206429 stints so far)
      checkpointed at 6000 new games (6000 total, 208198 stints so far)
      checkpointed at 6050 new games (6050 total, 209854 stints so far)
      checkpointed at 6100 new games (6100 total, 211531 stints so far)
      checkpointed at 6150 new games (6150 total, 213376 stints so far)
      checkpointed at 6200 new games (6200 total, 215043 stints so far)
      checkpointed at 6250 new games (6250 total, 216733 stints so far)
      checkpointed at 6300 new games (6300 total, 218443 stints so far)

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

With all of this finished, we can use these team ratings to simulate the
bracket from last season and see how the model would’ve done.

``` python
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INPUT_CSV = "C:/Users/caleb/OneDrive/Documents/School/Grad School/Summer/Python for Data Analytics/rapm_team_weighted.csv"
OUTPUT_PNG = "bracket_image.png"

REGIONS_R64 = {
    "East": [
        (1, "Duke"), (16, "Siena"),
        (8, "Ohio St"), (9, "TCU"),
        (5, "St. John's"), (12, "N. Iowa"),
        (4, "Kansas"), (13, "Cal Baptist"),
        (6, "Louisville"), (11, "S. Florida"),
        (3, "Michigan St"), (14, "N. Dakota St"),
        (7, "UCLA"), (10, "UCF"),
        (2, "UConn"), (15, "Furman"),
    ],
    "South": [
        (1, "Florida"), (16, "Prairie View"),
        (8, "Clemson"), (9, "Iowa"),
        (5, "Vanderbilt"), (12, "Troy"),
        (4, "Nebraska"), (13, "Penn St"),
        (6, "N. Carolina"), (11, "VCU"),
        (3, "Illinois"), (14, "Texas A&M"),
        (7, "Saint Mary's"), (10, "McNeese"),
        (2, "Houston"), (15, "Idaho"),
    ],
    "West": [
        (1, "Arizona"), (16, "LIU"),
        (8, "Villanova"), (9, "Utah St"),
        (5, "Wisconsin"), (12, "High Point"),
        (4, "Arkansas"), (13, "Hawai'i"),
        (6, "BYU"), (11, "Texas"),
        (3, "Gonzaga"), (14, "Kennesaw St"),
        (7, "Miami"), (10, "Missouri"),
        (2, "Purdue"), (15, "Queens"),
    ],
    "Midwest": [
        (1, "Michigan"), (16, "Howard"),
        (8, "Georgia"), (9, "Saint Louis"),
        (5, "Texas Tech"), (12, "Akron"),
        (4, "Alabama"), (13, "Hofstra"),
        (6, "Tennessee"), (11, "Miami (OH)"),
        (3, "Virginia"), (14, "Santa Clara"),
        (7, "Kentucky"), (10, "Wright St"),
        (2, "Iowa St"), (15, "Tennessee St"),
    ],
}

# team-name mapping from short labels above to full names used in the ratings CSV
FULL_NAMES = {
    "Duke": "Duke Blue Devils", "Siena": "Siena Saints", "Ohio St": "Ohio State Buckeyes",
    "TCU": "TCU Horned Frogs", "St. John's": "St. John's Red Storm", "N. Iowa": "Northern Iowa Panthers",
    "Kansas": "Kansas Jayhawks", "Cal Baptist": "California Baptist Lancers",
    "Louisville": "Louisville Cardinals", "S. Florida": "South Florida Bulls",
    "Michigan St": "Michigan State Spartans", "N. Dakota St": "North Dakota State Bison",
    "UCLA": "UCLA Bruins", "UCF": "UCF Knights", "UConn": "UConn Huskies", "Furman": "Furman Paladins",
    "Florida": "Florida Gators", "Prairie View": "Prairie View A&M Panthers", "Clemson": "Clemson Tigers",
    "Iowa": "Iowa Hawkeyes", "Vanderbilt": "Vanderbilt Commodores", "Troy": "Troy Trojans",
    "Nebraska": "Nebraska Cornhuskers", "Penn St": "Penn State Nittany Lions",
    "N. Carolina": "North Carolina Tar Heels", "VCU": "VCU Rams", "Illinois": "Illinois Fighting Illini",
    "Texas A&M": "Texas A&M Aggies", "Saint Mary's": "Saint Mary's Gaels", "McNeese": "McNeese Cowboys",
    "Houston": "Houston Cougars", "Idaho": "Idaho Vandals",
    "Arizona": "Arizona Wildcats", "LIU": "Long Island University Sharks", "Villanova": "Villanova Wildcats",
    "Utah St": "Utah State Aggies", "Wisconsin": "Wisconsin Badgers", "High Point": "High Point Panthers",
    "Arkansas": "Arkansas Razorbacks", "Hawai'i": "Hawai'i Rainbow Warriors", "BYU": "BYU Cougars",
    "Texas": "Texas Longhorns", "Gonzaga": "Gonzaga Bulldogs", "Kennesaw St": "Kennesaw State Owls",
    "Miami": "Miami Hurricanes", "Missouri": "Missouri Tigers", "Purdue": "Purdue Boilermakers",
    "Queens": "Queens University Royals",
    "Michigan": "Michigan Wolverines", "Howard": "Howard Bison", "Georgia": "Georgia Bulldogs",
    "Saint Louis": "Saint Louis Billikens", "Texas Tech": "Texas Tech Red Raiders", "Akron": "Akron Zips",
    "Alabama": "Alabama Crimson Tide", "Hofstra": "Hofstra Pride", "Tennessee": "Tennessee Volunteers",
    "Miami (OH)": "Miami (OH) RedHawks", "Virginia": "Virginia Cavaliers", "Santa Clara": "Santa Clara Broncos",
    "Kentucky": "Kentucky Wildcats", "Wright St": "Wright State Raiders", "Iowa St": "Iowa State Cyclones",
    "Tennessee St": "Tennessee State Tigers",
}

ACTUAL_RESULTS = {
    "East": {
        "R32":     ["Duke", "TCU", "St. John's", "Kansas", "Louisville", "Michigan St", "UCLA", "UConn"],
        "Sweet16": ["Duke", "St. John's", "Michigan St", "UConn"],
        "Elite8":  ["Duke", "UConn"],
        "Champion": "UConn",
    },
    "West": {
        "R32":     ["Arizona", "Utah St", "High Point", "Arkansas", "Texas", "Gonzaga", "Miami", "Purdue"],
        "Sweet16": ["Arizona", "Arkansas", "Texas", "Purdue"],
        "Elite8":  ["Arizona", "Purdue"],
        "Champion": "Arizona",
    },
    "South": {
        "R32":     ["Florida", "Iowa", "Vanderbilt", "Nebraska", "VCU", "Illinois", "McNeese", "Houston"],
        "Sweet16": ["Nebraska", "Iowa", "Illinois", "Houston"],
        "Elite8":  ["Iowa", "Illinois"],
        "Champion": "Illinois",
    },
    "Midwest": {
        "R32":     ["Michigan", "Saint Louis", "Texas Tech", "Alabama", "Tennessee", "Virginia", "Kentucky", "Iowa St"],
        "Sweet16": ["Michigan", "Alabama", "Tennessee", "Iowa St"],
        "Elite8":  ["Michigan", "Tennessee"],
        "Champion": "Michigan",
    },
}
FINAL_FOUR_ACTUAL = {"left": "UConn", "right": "Michigan", "champion": "Michigan"}

ROUND_KEYS = ["R32", "Sweet16", "Elite8"]

# colors (dark court theme)
BG = "#14171c"
LINE_COLOR = "#4a5058"
AMBER = "#cc8b3c"
TEAL = "#3fa796"
CORAL = "#e8574b"
INK = "#ede9df"
INK_DIM = "#9a9a92"


def load_ratings(path):
    ratings = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ratings[row["team"]] = float(row["weighted_rapm"])
    return ratings


def pick_winner(a, b, ratings, missing):
    ra, rb = ratings.get(FULL_NAMES.get(a, a)), ratings.get(FULL_NAMES.get(b, b))
    if ra is None and rb is None:
        missing.update([a, b]); return a
    if ra is None:
        missing.add(a); return b
    if rb is None:
        missing.add(b); return a
    return a if ra >= rb else b


def simulate_region(seed_teams, ratings, missing):
    current = [t for _, t in seed_teams]
    all_rounds = [current]
    for _ in range(4):  # R64->R32, R32->S16, S16->E8, E8->champ
        winners = [pick_winner(current[i], current[i + 1], ratings, missing)
                   for i in range(0, len(current), 2)]
        all_rounds.append(winners)
        current = winners
    return all_rounds  # [16,8,4,2,1] team lists


def compute_ys(n_leaves, y_top, spacing):
    """Return list of y positions for each round: [16 ys, 8 ys, 4 ys, 2 ys, 1 y]"""
    ys0 = [y_top - i * spacing for i in range(n_leaves)]
    rounds_y = [ys0]
    cur = ys0
    for _ in range(4):
        nxt = [(cur[i] + cur[i + 1]) / 2 for i in range(0, len(cur), 2)]
        rounds_y.append(nxt)
        cur = nxt
    return rounds_y


def draw_region(ax, region_name, seed_teams, ratings, missing, x_positions, y_top,
                 spacing, grow_right, actual_results):
    rounds_teams = simulate_region(seed_teams, ratings, missing)
    rounds_y = compute_ys(16, y_top, spacing)
    seeds = {t: s for s, t in seed_teams}

    # draw round-of-64 team labels + first connector
    for rnd in range(5):
        teams = rounds_teams[rnd]
        ys = rounds_y[rnd]
        x = x_positions[rnd]
        for i, (team, y) in enumerate(zip(teams, ys)):
            if rnd == 0:
                color = INK
            else:
                actual_list = actual_results[ROUND_KEYS[rnd - 1]] if rnd <= 3 else [actual_results["Champion"]]
                matched = i < len(actual_list) and actual_list[i] == team
                color = TEAL if matched else CORAL
            seed_lbl = f"{seeds.get(team, '')}" if team in seeds else ""
            label = f"{seed_lbl} {team}".strip()
            ha = "left" if grow_right else "right"
            text_x = x + (0.3 if grow_right else -0.3)
            ax.text(text_x, y + 0.35, label, fontsize=31, color=color, ha=ha, va="bottom",
                    fontweight="bold" if rnd == 4 else "normal", family="monospace")

    # connectors between consecutive rounds
    for rnd in range(4):
        x_prev = x_positions[rnd]
        x_next = x_positions[rnd + 1]
        x_mid = (x_prev + x_next) / 2
        ys_prev = rounds_y[rnd]
        for i in range(0, len(ys_prev), 2):
            yA, yB = ys_prev[i], ys_prev[i + 1]
            y_mid = (yA + yB) / 2
            ax.plot([x_prev, x_mid], [yA, yA], color=LINE_COLOR, linewidth=0.8)
            ax.plot([x_prev, x_mid], [yB, yB], color=LINE_COLOR, linewidth=0.8)
            ax.plot([x_mid, x_mid], [yA, yB], color=LINE_COLOR, linewidth=0.8)
            ax.plot([x_mid, x_next], [y_mid, y_mid], color=LINE_COLOR, linewidth=0.8)

    champ = rounds_teams[4][0]
    champ_y = rounds_y[4][0]
    return champ, champ_y


def main():
    ratings = load_ratings(INPUT_CSV)
    missing = set()

    GAP_X = 16.2
    SPACING = 4.1
    REGION_GAP = 12.8

    x_left = [0, GAP_X, 2 * GAP_X, 3 * GAP_X, 4 * GAP_X]  # r64..region champion (5 cols)
    X_FF_L = 5 * GAP_X       # Final Four finalist position, left half (East/South)
    X_CENTER = 6 * GAP_X     # true center -- championship column
    X_FF_R = 7 * GAP_X       # Final Four finalist position, right half (West/Midwest)
    x_right = [2 * X_CENTER - v for v in x_left]

    y_top_east = 34.0
    y_top_south = y_top_east - 16 * SPACING - REGION_GAP

    fig, ax = plt.subplots(figsize=(82, 54))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    east_champ, east_y = draw_region(ax, "East", REGIONS_R64["East"], ratings, missing,
                                      x_left, y_top_east, SPACING, True, ACTUAL_RESULTS["East"])
    south_champ, south_y = draw_region(ax, "South", REGIONS_R64["South"], ratings, missing,
                                        x_left, y_top_south, SPACING, True, ACTUAL_RESULTS["South"])
    west_champ, west_y = draw_region(ax, "West", REGIONS_R64["West"], ratings, missing,
                                      x_right, y_top_east, SPACING, False, ACTUAL_RESULTS["West"])
    midwest_champ, midwest_y = draw_region(ax, "Midwest", REGIONS_R64["Midwest"], ratings, missing,
                                            x_right, y_top_south, SPACING, False, ACTUAL_RESULTS["Midwest"])

    # region headers
    ax.text(x_left[0], y_top_east + 5.4, "EAST", fontsize=44, color=AMBER, fontweight="bold", family="sans-serif")
    ax.text(x_left[0], y_top_south + 5.4, "SOUTH", fontsize=44, color=AMBER, fontweight="bold", family="sans-serif")
    ax.text(x_right[0], y_top_east + 5.4, "WEST", fontsize=44, color=AMBER, fontweight="bold", family="sans-serif", ha="right")
    ax.text(x_right[0], y_top_south + 5.4, "MIDWEST", fontsize=44, color=AMBER, fontweight="bold", family="sans-serif", ha="right")

    # Final Four: East vs South -> left finalist; West vs Midwest -> right finalist
    x_ff_prev_L, x_ff_next_L = x_left[-1], X_FF_L
    x_mid_L = (x_ff_prev_L + x_ff_next_L) / 2
    left_final_y = (east_y + south_y) / 2
    ax.plot([x_ff_prev_L, x_mid_L], [east_y, east_y], color=LINE_COLOR, linewidth=0.8)
    ax.plot([x_ff_prev_L, x_mid_L], [south_y, south_y], color=LINE_COLOR, linewidth=0.8)
    ax.plot([x_mid_L, x_mid_L], [east_y, south_y], color=LINE_COLOR, linewidth=0.8)
    ax.plot([x_mid_L, x_ff_next_L], [left_final_y, left_final_y], color=LINE_COLOR, linewidth=0.8)
    left_finalist = pick_winner(east_champ, south_champ, ratings, missing)
    left_match = left_finalist == FINAL_FOUR_ACTUAL["left"]
    ax.text(x_ff_next_L + 0.7, left_final_y + 0.35, left_finalist, fontsize=34,
            color=(TEAL if left_match else CORAL), ha="left", va="bottom", fontweight="bold", family="monospace")

    x_ff_prev_R, x_ff_next_R = x_right[-1], X_FF_R
    x_mid_R = (x_ff_prev_R + x_ff_next_R) / 2
    right_final_y = (west_y + midwest_y) / 2
    ax.plot([x_ff_prev_R, x_mid_R], [west_y, west_y], color=LINE_COLOR, linewidth=0.8)
    ax.plot([x_ff_prev_R, x_mid_R], [midwest_y, midwest_y], color=LINE_COLOR, linewidth=0.8)
    ax.plot([x_mid_R, x_mid_R], [west_y, midwest_y], color=LINE_COLOR, linewidth=0.8)
    ax.plot([x_mid_R, x_ff_next_R], [right_final_y, right_final_y], color=LINE_COLOR, linewidth=0.8)
    right_finalist = pick_winner(west_champ, midwest_champ, ratings, missing)
    right_match = right_finalist == FINAL_FOUR_ACTUAL["right"]
    ax.text(x_ff_next_R - 0.7, right_final_y + 0.35, right_finalist, fontsize=34,
            color=(TEAL if right_match else CORAL), ha="right", va="bottom", fontweight="bold", family="monospace")

    # Championship
    champ_y = (left_final_y + right_final_y) / 2
    ax.plot([x_ff_next_L, X_CENTER], [left_final_y, left_final_y], color=LINE_COLOR, linewidth=0.8)
    ax.plot([x_ff_next_R, X_CENTER], [right_final_y, right_final_y], color=LINE_COLOR, linewidth=0.8)
    ax.plot([X_CENTER, X_CENTER], [left_final_y, right_final_y], color=LINE_COLOR, linewidth=0.8)
    champion = pick_winner(left_finalist, right_finalist, ratings, missing)
    champ_match = champion == FINAL_FOUR_ACTUAL["champion"]
    ax.text(X_CENTER, champ_y - 4.4, f"CHAMPION: {champion}", fontsize=54, fontweight="bold",
            color=(TEAL if champ_match else CORAL), ha="center", va="top", family="sans-serif")
    ax.text(X_CENTER, y_top_east + 5.4, "2026 BRACKET -- MODEL'S BLIND PREDICTION", fontsize=48,
            fontweight="bold", color=INK, ha="center", family="sans-serif")

    # legend
    true_bottom = y_top_south - 15 * SPACING - 3.5
    ax.text(X_CENTER, true_bottom + 1.0, "teal = matches actual result     coral = diverges from actual result",
            fontsize=24, color=INK_DIM, ha="center", family="sans-serif")

    ax.set_xlim(-3, 2 * X_CENTER + 3)
    ax.set_ylim(true_bottom, y_top_east + 3)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, facecolor=BG, dpi=160)
    print(f"Wrote {OUTPUT_PNG}")
    if missing:
        print("Missing-rating teams (auto-advanced opponent):", sorted(missing))


main()
```

    Wrote bracket_image.png

The model would’ve gotten the national champion correct. It also
would’ve gotten 3 of the 4 final four teams with the only miss being
Duke who lost on a buzzer beater to UConn. The model does seem to pick
mostly favorites, but we see a couple big upsets it got correct. In the
west region it would’ve correctly picked \#11 Texas over \#6 BYU.
Furthermore, with all 4 \#9 seeds winning in the first round, this model
would’ve selected 3 of those 4 to win. Lastly, in the Midwest region,
the model correctly would’ve picked \#6 Tennessee over \#3 Virginia in
the round of 32.

Overall if we use the scoring method of the ESPN bracket challenge, the
model would score 1500 points. This would put the bracket in the 99.6
percentile or in the top 100,000 brackets.
