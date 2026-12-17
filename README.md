# AI Player Scout

A transfer scout for the Big 5 European leagues, built on the 2025-26 season.
Two things it does:

1. **Similarity search** - describe the player you want (position group, age
   band, and which per-90 numbers matter) and it returns the closest players in
   Europe.
2. **Value model** - an XGBoost model trained on players who played 900+ minutes
   predicts what a player should be worth from his output, and flags the ones
   whose actual market value sits well below that.

Everything below is from a real run on real data. No numbers are placeholders.

## What it says about Chelsea

The squad below is the current one, verified on 17 December 2026 against two
authoritative sources that agree name for name: the Premier League's official
Chelsea 2026/27 squad page and Chelsea's own men's profiles page. It is not taken
from the value dump's club column and not from any player database's "current
club" field - both lag, and both still had Enzo Fernandez at Chelsea.

Of the players who were at Chelsea in 2025-26, four are still there with 900+
minutes. At their 6 July 2026 values:

| Player | Market value | Model value |
| --- | --- | --- |
| Moises Caicedo | EUR 100m | EUR 61.4m |
| Cole Palmer | EUR 100m | EUR 71.6m |
| Pedro Neto | EUR 60m | EUR 45.4m |
| Joao Pedro | EUR 80m | EUR 79.3m |
| **Total** | **EUR 340m** | **EUR 257.8m** |

So the attacking core that stayed is priced about 32% above what the model says
that output is worth, and the gap is almost all Caicedo and Palmer. Joao Pedro is
priced exactly at model value, which is what "fairly valued" looks like.

**Five players from the 2025-26 squad have left since the values were taken**, and
each one is why this line keeps shrinking:

| Player | Now at | Confirmed on |
| --- | --- | --- |
| Liam Delap | Nottingham Forest | Forest's 2026-27 squad page |
| Enzo Fernandez | Manchester City | Manchester City's official Premier League squad list |
| Alejandro Garnacho | Aston Villa | his own player page |
| Andrey Santos | Manchester United | his own player page |
| Tyrique George | Everton | his own player page |

(Tyrique George played 145 minutes, so he was never inside the 900+ line, but he
was in the dataset as a Chelsea player.)

Widened to every current squad member the dataset covers - nine players with 900+
minutes last season, including five signed in the window - the totals are EUR
509m actual against EUR 415m predicted. Treat that as context, not a valuation:
the arrivals carry their pre-transfer values from their old clubs.

So the model's answer is not "buy a midfielder". The value it finds is in
forwards who score at a similar rate for a fraction of the price - Gift Orban
(Hellas Verona, EUR 7m actual, EUR 12.5m predicted) is the clearest.

## What the squad is missing

These are press and analyst observations from August to December 2026, not model
output. Nothing in this section comes from a run of anything in this repo; the
scout cannot rank defenders at all (see the coverage note under the defender
module) and it has no injury or contract data.

- **Defence, the clean-sheet problem.** 21 Premier League matches without a clean
  sheet ([Sky Sports, 7 Oct 2026](https://www.skysports.com/football/news/13596075/chelsea-xabi-alonso-must-solve-long-standing-defensive-issues-and-needs-moises-caicedo-fit-for-key-run-of-games)).
  No clean sheet in the final eight league games of 2025-26, and 3+ goals
  conceded in six fixtures. This season 12 goals conceded, the most in the league
  ([BBC, 18 Sep 2026](https://www.bbc.com/sport/football/articles/cm0qx3yv8z42o)).
  Colwill's physical-duel question against Brobbey, Calvert-Lewin and Delap.
- **Striker depth.** Goals dried up once Joao Pedro's knee injury landed
  ([BBC, 18 Sep 2026](https://www.bbc.com/sport/football/articles/cm0qx3yv8z42o)).
  Emegha is also injured
  ([Chelsea Chronicle, 13 Dec 2026](https://www.thechelseachronicle.com/match-coverage/seven-points-from-three-games-show-chelseas-progress-but-familiar-problems-for-alonso-to-solve/)).
  Welbeck did not make an impact as the replacement. The attack ran on Palmer's
  and Rogers' individual brilliance rather than structure.
- **Midfield, especially cover for Caicedo.** Central midfield called the area of
  greatest uncertainty
  ([Sports Mole, 2026-27 preview](https://www.sportsmole.co.uk/football/chelsea/title-race/feature/chelsea-2026-27-premier-league-preview-prediction-fixtures-squad-depth-chart_603205.html)).
  No similar profile behind Caicedo, Lavia's injury record, Henderson turning 37.
  Caicedo's fitness called critical for the current run
  ([Sky Sports, 7 Oct 2026](https://www.skysports.com/football/news/13596075/chelsea-xabi-alonso-must-solve-long-standing-defensive-issues-and-needs-moises-caicedo-fit-for-key-run-of-games)).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/fetch_fbref.py --out data/raw        # see "Data" below
python src/fetch_market_values.py --out data/raw
python src/build_dataset.py                     # merge, per-90 rates, market values
python src/value_model.py                       # train, metrics, predictions
python src/shortlist.py                         # shortlist + figures

python src/similarity.py --position Forward --age 21-25 \
    --weight goals90=2 --weight shots90=1 --weight goals_per_shot=1 --top 12

# squad sums, from a squad list you read today rather than the dump's club column
python src/squad_line.py --team Chelsea --squad-file chelsea-2026-27.txt \
    --source "FBref Chelsea 2026-27 squad page, read 17 Dec 2026"
```

## Data: what worked and what did not

| Source | What it gave | Status |
| --- | --- | --- |
| FBref, Big 5 league pages, `standard` + `shooting` tables, 2025-26 | 2,773 player-seasons: minutes, games, starts, age, position, goals, assists, shots, shots on target, conversion | **Worked.** Behind Cloudflare, so it was read through a browser session; the script takes `--cookie` or `--html-dir` for pages saved from your own browser |
| FBref `passing`, `defense`, `possession` tables | Page loads, but every player-level stat cell comes back empty | **Failed.** The cells ship with class `iz` and no value. Not used anywhere in the pipeline |
| Understat | - | **Failed.** Site returns "We will come back soon"; no player data |
| FotMob API | - | **Failed.** 401, needs the app's own auth token |
| Transfermarkt website | - | **Not scraped.** Their terms do not allow it |
| `dcaribou/transfermarkt-datasets` open dump (CC0), current to 6 July 2026 | Market value, position, date of birth for every player | **Worked.** 2,467 of 2,773 players matched |

### What that costs

There is **no xG and no xA** in this build, and no tackles, interceptions,
passes or carries. FBref gates those columns and the other sources were down.
The model is therefore an *attacking output* model: goals, assists, shot volume,
shot accuracy and conversion, plus age, minutes and league. That is why
**defenders are out of scope** in v1 - ranking centre-backs on goals and assists
would be nonsense. Forwards and midfielders are modelled; goalkeepers are not.

### Market value join

FBref and Transfermarkt share no id, so players are matched on normalised name
plus year of birth, and the club name breaks ties. That last step matters: there
is a Vitinha at Genoa and a Vitinha at PSG, both born in 2000, and a name-only
join hands Genoa's player PSG's EUR 140m. 2,467 of 2,773 rows matched (89%); the
unmatched ones are left without a value rather than given a wrong one.

## The minutes filter

The whole point, and it is a hard filter, not a preference:

- **900+ minutes (ten full matches)** for anything that trains or scores the
  value model. Below that, a per-90 rate is one good afternoon.
- **300+ minutes** for the similarity search, because you do want to see
  promising rotation players - but everything under 900 comes back with
  `low_minutes = True` so nobody mistakes a 400-minute hot streak for a bargain.

## The model

- **Target:** `log1p(market value in EUR)`.
- **Features:** goals/90, assists/90, shots/90, shots on target/90, shot accuracy
  %, goals per shot, goals per shot on target, share of games started, age,
  log(nineties), position group, league.
- **Training set:** midfielders and forwards with 900+ minutes and a market
  value - **856 rows** across the five leagues (Serie A 196, La Liga 184, Premier
  League 176, Bundesliga 159, Ligue 1 141).
- **Model:** XGBoost, 500 trees, depth 4, learning rate 0.05.
- **Validation:** 5-fold cross-validation on the filtered set.

### Results (from this run)

| Metric | Value |
| --- | --- |
| R2 on log value (5-fold CV) | **0.580** (fold mean 0.576, sd 0.026) |
| Median baseline R2 | -0.009 |
| MAE, log space | 0.607 |
| Median absolute error | **EUR 4.75m** |
| Median absolute percentage error | **46.3%** |
| Rows trained on | 856 |

The baseline row is the honest comparison: predicting the median value for
everyone scores R2 = -0.009, so the model is explaining real signal, not
dressing up a mean. It is also nowhere near precise enough to be a price.

Age is the strongest feature by a distance (importance 0.24), then the league
dummies (Ligue 1 0.12, Serie A 0.09, La Liga 0.08, Bundesliga 0.07), then
minutes and the per-90 rates. That is expected: market value is mostly a function
of age and where you play, and performance moves it at the margin.

### The shortlist

`outputs/shortlist_by_position.csv`, top of each group (900+ minutes):

| Group | Player | Club | League | Age | Actual | Predicted |
| --- | --- | --- | --- | --- | --- | --- |
| Forward | Gift Orban | Hellas Verona | Serie A | 23 | EUR 7.0m | EUR 12.5m |
| Forward | Federico Bonazzoli | Cremonese | Serie A | 28 | EUR 2.5m | EUR 4.3m |
| Forward | Zian Flemming | Burnley | Premier League | 26 | EUR 12.0m | EUR 20.5m |
| Midfielder | Oliver Jensen | Parma | Serie A | 23 | EUR 0.1m | EUR 0.3m |
| Midfielder | Lameck Banda | Lecce | Serie A | 24 | EUR 3.5m | EUR 6.8m |
| Midfielder | Jacob Bruun Larsen | Burnley | Premier League | 26 | EUR 4.0m | EUR 7.4m |

Figures: `outputs/figures/value_scatter.png` (predicted vs actual) and
`outputs/figures/undervalued.png` (biggest gaps).

### Similarity example

A forward, 21-25, who shoots a lot and converts well:

```bash
python src/similarity.py --position Forward --age 21-25 \
    --weight goals90=2 --weight shots90=1 --weight goals_per_shot=1 \
    --weight assists90=0.5 --top 12
```

```
        player            team     league position  age  minutes  distance  low_minutes  goals90  shots90  goals_per_shot  assists90  mv_m
  Ferran Torres       Barcelona     LaLiga       FW   25     1965      0.33        False     0.73     3.16            0.23       0.09  50.0
    Bamba Dieng         Lorient     Ligue1       FW   25     1212      0.33        False     0.74     3.34            0.22       0.07  15.0
Nicolas Jackson   Bayern Munich Bundesliga       FW   24     1007      0.34        False     0.71     3.40            0.21       0.09  40.0
  Erling Haaland Manchester City        EPL       FW   25     2953      0.37        False     0.82     3.84            0.21       0.24 200.0
 Igor Matanovic        Freiburg Bundesliga       FW   22     1571      0.55        False     0.63     2.92            0.22       0.11  22.0
           Raul         Osasuna     LaLiga       FW   24     1041      0.64        False     0.61     3.37            0.18       0.09   NaN
```

Widen `--top` and the flagged rows appear: Abdoulie Ceesay (St Pauli) and Emanuel
Emegha (Strasbourg) match the profile on rate but played 336 and 443 minutes, so
they come back with `low_minutes = True`. That is the trap the filter is there to
mark.

## Defender ranking (v2)

The attacking model above cannot rank defenders: it has no defensive features.
This module does, and it is deliberately built as two models.

**Centre-backs and full-backs are modelled separately.** A centre-back's output
is aerial work, blocks and clearances in his own box; a full-back's is tackles
wide, recovery runs and progression up the line. Pooling them averages those into
noise, so the module trains one model per group.

**Rates are per 1000 opponent touches, not per 90.** A centre-back at a
possession-heavy club defends far fewer actions than one at a side that sits
deep, so per-90 punishes him for his team's style. The denominator is the
opposing team's ball receipts while the player was on the pitch, which is the
defending he actually had to do.

**League label:** taken from each match's competition, not guessed from the club
name. An earlier version of this module guessed and filed Chievo under the
Premier League, which is exactly the kind of silent error that makes a model look
fine and be wrong.

**Features:** tackles, tackles won, interceptions, blocks, clearances, headed
clearances, dribbled past, lost aerials, ball recoveries and pressures per 1000
opponent touches, plus ball-playing (progressive passes, passes into the final
third, progressive carries per 1000), age, minutes and a league dummy. The league
dummy is the league-strength adjustment: it lets the model learn that Serie A and
Premier League values differ for the same output. It is crude, and it is the
weakest part of the model.

**Filter:** 900+ minutes, same as the attacking model.

### Coverage, and why this is 2015/16

There is no free current defensive event data. In order:

| Source | What happened |
| --- | --- |
| FBref 2025-26 defensive tables | Gated. The defense page loads, but only `tackles_won` and `interceptions` carry values for player rows; tackles, blocks, clearances, aerials and dribbled-past all come back empty. Two columns cannot support a defender model |
| Kaggle / HuggingFace FBref dumps | The public dumps found carry standard and attacking stats only (xG, xAG, progressive passes, carries) with no defensive columns |
| StatsBomb open data | **Used.** Real event data: tackles, interceptions, blocks, clearances, dribbled past, lost aerials, recoveries, pressures |

StatsBomb's open data has complete Big 5 seasons only for the **Premier League
2015/16** and **Serie A 2015/16** (380 matches each, 758 match files parsed
here). Every more recent Big 5 league season in it is a sample: Bundesliga
2023/24 is 34 matches, Ligue 1 2022/23 is 32, La Liga 2020/21 is 35. That is not
enough minutes for season-level defender rates, so the module is trained on
2015/16 and says so.

Event data is (c) StatsBomb, used under their open-data terms. Nothing from it is
committed here; `src/fetch_statsbomb.py` downloads it.

### Results (this run)

| Model | Rows | R2 on log value (5-fold CV) | MAE log | Median abs error | Median abs % error | Median baseline R2 |
| --- | --- | --- | --- | --- | --- | --- |
| Centre-back | 85 | **0.490** | 0.698 | EUR 1.79m | 55.7% | -0.003 |
| Full-back | 88 | **0.394** | 0.724 | EUR 2.20m | 51.6% | -0.024 |

761 of 1,099 defender-seasons matched to a market value from the same period
(the value used is each player's Transfermarkt value closest to 30 June 2016).
Predictions on the shortlist are out-of-fold: an in-sample prediction sits on top
of the actual value and makes everyone look fairly priced.

Shortlist, ranked by predicted-over-actual value among players worth EUR 5m or
more (below that the gaps are rounding noise):

| Group | Player | Club | Actual | Predicted |
| --- | --- | --- | --- | --- |
| Centre-back | Davide Astori | Fiorentina | EUR 8.0m | EUR 23.9m |
| Centre-back | Francesco Acerbi | Sassuolo | EUR 8.5m | EUR 24.4m |
| Centre-back | Nenad Tomovic | Fiorentina | EUR 5.0m | EUR 11.6m |
| Full-back | Joel Ward | Crystal Palace | EUR 5.0m | EUR 9.4m |
| Full-back | Erik Pieters | Stoke City | EUR 7.0m | EUR 10.1m |
| Full-back | Craig Dawson | West Brom | EUR 6.0m | EUR 8.4m |

Figures: `outputs/figures/defender_value_scatter.png` and
`outputs/figures/defender_undervalued.png`. Full list:
`outputs/defender_shortlist.csv`.

### What it says about Chelsea's centre-back need

Nothing about 2026, and it should not be asked to. The data ends in 2016, so this
module is a working method, not a current shortlist. What it does say is about the
kind of centre-back the market misprices: in the seasons it can see, the
undervalued group was mid-table Serie A centre-backs with heavy clearance and
block volume at modest market values - Astori at Fiorentina, Acerbi at Sassuolo -
while Premier League defenders were priced closer to their output. Ranking
Chelsea's current centre-back need would need the same features from 2025-26
event data, which is not free.

### Defender limits

- **The data is a decade old.** Treat the ranking as a demonstration of the
  method on the only complete defensive event data available, not as advice.
- **No aerial win rate.** This dataset records only the losing side of an aerial
  duel, so headed clearances stand in as the proxy for aerial defensive work.
- **Small samples.** 85 and 88 players per model. Cross-validated R2 around 0.4
  to 0.5 is real signal but the error bars are wide, and the median error is over
  half the player's value.
- **League adjustment is a dummy variable.** It captures "Serie A values are
  lower for the same output" and nothing subtler.
- **Market value is still a crowd estimate**, as in the attacking model.

## Honest limits

- **Market value is noisy, and it is not a price.** It is Transfermarkt's crowd
  estimate. A 46% median percentage error means the model is a screening tool,
  not a valuation. Nobody should bid off it.
- **One season, no history.** A player's value depends on more than one season of
  output; this model only sees 2025-26.
- **Attacking output only.** No defensive or possession data was reachable, so
  defensive contribution is invisible. A defensive midfielder who wins the ball
  and does nothing else looks worthless here.
- **Age and league do the heavy lifting.** That is a real property of market
  values, but it means the model partly learns "young players in big leagues are
  expensive" rather than "this player is good".
- **What it cannot tell you:** injuries and availability, contract length,
  attitude, tactical fit, whether the player wants to move, or whether the club
  would sell. All of that decides a transfer.
- **Minutes filter has a cost.** Plenty of good young players sit under 900
  minutes and are therefore excluded from the model entirely. They are still
  visible in the similarity search, flagged.
- **The name join is approximate.** 89% matched; the rest have no value and are
  dropped from the value model.
- **Market values are as of 6 July 2026.** The Transfermarkt dump was last
  updated then, so nothing from the summer 2026 window is in it: a player's value
  and his club are both pre-window. Any squad-level sum built from the dump will
  include players who have since been sold.
- **Club membership must come from a current squad list.** A player database's
  "current club" field is not a squad list: it lags transfers, and during this
  build it still showed Enzo Fernandez at Chelsea weeks after he had moved to
  Manchester City. Squad membership here is read from the Premier League's
  official squad page and the club's own page, and the two are compared.

## Layout

```
src/fetch_fbref.py          FBref tables -> data/raw/*.tsv
src/fetch_market_values.py  Transfermarkt dump -> data/raw/players.csv
src/build_dataset.py        merge, per-90 rates, market value join
src/value_model.py          XGBoost, CV metrics, predictions
src/similarity.py           profile -> closest players
src/shortlist.py            shortlist CSV + figures
src/squad_line.py           squad sums from a current squad list
src/fetch_statsbomb.py      StatsBomb open event data -> data/raw/statsbomb
src/build_defender_dataset.py  events -> per-player defensive rates
src/defender_model.py       CB and FB value models, shortlist, figures
src/common.py               league ids, filters, helpers
outputs/                    shortlist and figures
reports/                    model metrics and build report from the last run
```

No third-party data is committed. FBref's terms do not allow redistribution, so
the repo ships the fetch scripts and the README instead; the market-value dump is
CC0 but is downloaded rather than vendored.
