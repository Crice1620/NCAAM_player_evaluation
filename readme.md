# College Basketball Player Valuation Model


## Overview

This project builds a **Regularized Adjusted Plus-Minus (RAPM)** model
for NCAA Division I men’s basketball. It scrapes play-by-play and box
score data directly from ESPN, reconstructs the five-man lineup on the
floor for both teams at every moment of every game, breaks each game
into lineup “stints,” and then uses ridge regression to isolate each
player’s individual contribution to their team’s scoring margin —
separate from the quality of their teammates and opponents.

The end product is a full season of player ratings and team ratings,
which is then used to simulate the entire NCAA Tournament bracket and
check the model’s predictions against what actually happened.

See [`model.qmd`](model.qmd) for the full, executable analysis.

## How it works

**1. Game discovery.** The pipeline scans the ESPN scoreboard API for
every day of the 2025–26 season (Nov 3, 2025 – Apr 7, 2026) and collects
a master list of game IDs, caching them to `game_ids_2025_26.csv` so the
season only needs to be scanned once.

**2. D1 team identification.** Team IDs are pulled from ESPN’s D1
standings page, with a small manual override list for teams that don’t
show up cleanly in the standings feed. Non-D1 opponents are tagged with
a placeholder so they don’t pollute the ratings.

**3. Lineup reconstruction.** For each game, the box score provides
starters and the play-by-play feed provides every substitution. The
model replays the game event-by-event, tracking exactly which five
players are on the floor for each team at all times.

**4. Stint construction.** Whenever the ten players on the floor change,
the current “stint” is closed out. Each stint records the score change,
an estimated number of possessions (based on shot attempts, turnovers,
and defensive rebounds), and a per-100-possession scoring margin.

**5. Ridge regression (RAPM).** Every stint becomes a row in a sparse
design matrix — one column per player, +1 if they were on the floor for
the home team, −1 for the away team. `RidgeCV` regresses the
possession-weighted scoring margin on this matrix, with the
regularization strength selected automatically via cross-validation. The
resulting coefficients are the players’ RAPM ratings. Players with fewer
than 10 stints are dropped as unreliable.

**6. Team ratings.** Team strength is computed as a stint-weighted
average of its players’ RAPM values — equivalent to a
`SUMPRODUCT`/`SUMIF` weighted average in spreadsheet terms — so that
heavily-used players count more than end-of-bench minutes.

**7. Bracket simulation.** Using only the team ratings (no knowledge of
what actually happened), the model plays out the entire tournament
bracket round by round, picking the higher-rated team in each matchup,
and the result is rendered as a bracket graphic that’s color-coded
against the real outcome.

## Results

Simulating the 2026 NCAA Tournament blind, using nothing but the
season’s RAPM-based team ratings, the model:

- **Correctly predicted the national champion.**
- Got **3 of the 4 Final Four teams** right — its only miss was Duke,
  who lost to eventual champion UConn on a last-second shot.
- Called several notable upsets correctly, including **\#3 Illinois over
  \#2 Houston** and **\#6 Tennessee over \#3 Virginia**.
- Picked **3 of the 4 \#9 seeds** to win their first-round games, in a
  year where all four \#9 seeds actually won.

Scored using the standard ESPN Bracket Challenge point system, the
model’s bracket would have earned **1,500 points**, placing it in the
**99.6th percentile** — a top-100,000 bracket nationally.

## Data sources

All data is pulled live from ESPN’s public site and API endpoints:

- Scoreboard API (game IDs by date)
- D1 standings page (team classification)
- Box score pages (starters, rosters, team names)
- Play-by-play pages (substitutions, shots, turnovers, rebounds)

## Repo contents

| File | Description |
|----|----|
| `model.qmd` | Full pipeline: scraping, lineup reconstruction, RAPM fitting, team aggregation, and bracket simulation |
| `rapm_results.csv` | Full ranked list of player RAPM ratings for the season |
| `rapm_team_weighted.csv` | Stint-weighted team RAPM ratings |
| `bracket_image.png` | Rendered bracket comparing the model’s picks to actual results |

## Running it yourself

The pipeline is written in Python and designed to be re-run
incrementally — it caches game logs, stints, player names, and teams to
disk so a partially-completed scrape can resume where it left off.

``` bash
pip install requests numpy scipy scikit-learn matplotlib
```

Then render or step through `model.qmd`. A full season scrape takes a
while due to per-game HTTP requests, so cached intermediate files
(`season_stints.pkl`, `game_processing_log.json`, etc.) are kept between
runs.

## Notes and caveats

- Possession counts are estimated from play-by-play events, not pulled
  from an authoritative possessions field, so RAPM values carry some
  estimation noise.
- Non-D1 opponents are collapsed into a single placeholder “player” so
  they don’t get individual ratings but still absorb their stints’
  scoring impact.
- The bracket simulation is a simple higher-rating-wins model with no
  adjustment for injuries, matchup effects, or home court/neutral site —
  its strong showing is a testament to the underlying rating quality,
  not a claim that upsets are unpredictable.
