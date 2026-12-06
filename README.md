# NBA Pregame Win Prediction

Can pregame information improve on always picking the home team? This project predicts the winner and the probability of a home win in NBA regular-season games, using a cutoff **30 minutes before scheduled tip-off**. On the 237-game test window, the random forest picked 156 winners (65.82%), compared with 122 (51.48%) for the home-team baseline.

## Project workflow

**[Open the workflow player](https://lhc060105louis-source.github.io/nba-pregame-win-prediction/)**. Press **Play**, pause at any step, or drag the timeline. The **Speed** menu offers 1×, 1.5×, 2× (default), and 3×.

![Animated walkthrough of the NBA backtest from locking the roster to scoring the predictions](docs/pregame-playback.svg)

The last two completed starting lineups and injury reports available 30 minutes before tip-off feed the pregame features. Each model family is selected on 1,230 validation games. All three then save predictions for the same 237 test games before the scoring step reads the outcomes.

<sub>The preview loops every 38 seconds. For offline playback, <a href="docs/pregame-workflow.html">download the interactive HTML file</a>, open it in a browser and switch <strong>Live / Still</strong> to <strong>Story</strong>. <a href="docs/pregame-workflow.svg">View the static overview</a>.</sub>

## Results

| Method | Train accuracy | Train log loss | Validation accuracy | Validation log loss | Test correct / accuracy | Test log loss |
|---|---:|---:|---:|---:|---:|---:|
| Always pick home | 55.28% | 0.6876 | 55.45% | 0.6872 | 122/237 (51.48%) | 0.6956 |
| Logistic regression | 64.94% | 0.6238 | **68.62%** | **0.5986** | 149/237 (62.87%) | 0.6430 |
| Random forest | 89.21% | 0.4382 | 68.29% | 0.6022 | **156/237 (65.82%)** | **0.6226** |

Log loss measures the quality of the predicted probabilities, with lower values indicating better predictions. Validation log loss selected logistic regression as the preferred model before final scoring. The random forest achieved the best observed test scores. These results describe an early-season window of a single season. [Full metrics](results/comparison.csv) · [Per-game predictions](results/test_predictions.csv)

On November 16, 2026, Boston entered its home game against Orlando with five wins in its last five games, compared with three for Orlando. Boston had one confirmed core-player absence and Orlando had zero. Logistic regression assigned Boston a 79.4% chance of winning, and the forest assigned 67.1%. Orlando won 115–105. [Box score](https://www.basketball-reference.com/boxscores/202611160BOS.html)

## Dataset

| Split | NBA regular seasons or dates | Games |
|---|---|---:|
| Training | 2021–22 through 2024–25 | 4,920 |
| Fixed validation | 2025–26 | 1,230 |
| Pregame history | October 2026 | 88 |
| Test | November 1 through December 3, 2026, inclusive | 237 |

Each of the 6,475 rows represents one game. The 88 October games supply historical context for November predictions. The test set contains every completed regular-season game in its date window, ordered by scheduled start and Basketball-Reference game ID. This is a retrospective backtest. The score-free roster was frozen before this experiment's training and model selection. [Game records and sources](data/games.csv) · [Locked roster](data/test_manifest.csv) · [SHA-256 receipt](data/test_manifest.lock.json)

### Features and timing

Each row has 12 predictors per team. The columns have a `home_` or `away_` prefix. Outcomes are stored separately in the game table.

| Fields | Definition |
|---|---|
| `prior_games`, `season_win_rate`, `season_pts_for`, `season_pts_against` | Games played, win rate, and mean points scored and allowed in earlier regular-season games that season |
| `last5_games`, `last5_win_rate`, `last5_mean_margin` | Number of available games up to five, win rate and mean point differential over those games |
| `rest_days` | Full Eastern calendar days between the previous game and this game; zero for a back-to-back |
| `starter_changes_last2` | Five minus the number of shared starters in the team's two most recent completed games; missing before two prior games exist |
| `core_out`, `core_questionable`, `core_doubtful` | Separate counts of core players listed under each status in the eligible official NBA injury report |

Core players are the five players with the most prior starts for that team that season. Ties use the most recent start, then player ID. A missing report or an opening game with no prior starts yields a missing value. A confirmed absence requires an official **Out** entry. The timestamp printed on the report and the NBA server's last-modified time must both be at or before the cutoff. Core membership can lag trades and long-term injuries; a player with no starts that season cannot qualify. Scheduled start times come from the source's Eastern-time schedule.

The pipeline checks season standings for all 150 team-seasons and cross-checks all 237 test games plus 16 historical games against individual box scores. It also compares both teams' starting fives in these 253 games. [Features](data/pregame_features.csv) · [Lineup audit](data/pregame_feature_audit.csv) · [Official report links and timestamps](data/pregame_injury_evidence.csv) · [Box-score checks](data/boxscore_checks.csv) · [Standings checks](data/standings_checks.csv)

## Reproduce locally

The published run used Python 3.13.7, one CPU thread and random seed 441. From the repository root, install the dependencies in a virtual environment and run:

```sh
python -m pip install -r requirements.txt
python verify_features.py
python run_backtest.py fit
python run_backtest.py test
```

The included data supports these commands offline after dependencies are installed. A fresh run writes to `runs/local/`. The published models and outputs are in [results](results/). The fit command creates the configuration, exact training/validation membership, and a local metrics CSV before fitting. It evaluates the full training and validation sets for each of 23 configurations or tree-count checkpoints, freezes the lowest-validation-loss model in each family, and saves its preprocessing with the model. The test command saves probabilities before scoring. Accuracy uses a 0.5 home-win threshold for the learned models. The baseline always picks home and uses the training home-win rate (55.28%) as its probability.

Logistic regression uses median imputation with missingness indicators and standardization fitted on training data. The forest uses the same imputation. The selected logistic regularization parameter was `C=1`; the selected forest used 150 trees, a minimum leaf size of 5 and unrestricted tree depth. [Run configuration](results/config.json) · [All trial metrics](results/metrics.csv) · [Model selection](results/selection.json) · [Saved models](results/models/)

### Recollect from source (optional)

The repository includes the processed data, evidence tables and source links. Raw HTML and PDF downloads are cached locally. Recollection requires internet access, curl, and the collection dependencies. Source sites may update historical pages; the published manifest and processed tables provide the snapshot used for the reported results. Run recollection in a separate checkout to preserve that snapshot.

```sh
python -m pip install -r requirements-collection.txt
python collect_games.py lock
python collect_games.py build
python collect_games.py verify
python fetch_pregame.py lineups
python fetch_pregame.py injuries
python read_injuries.py
python build_features.py
python verify_features.py
```

Game records, team starting lineups and player identifiers come from Basketball-Reference. Injury statuses come from the NBA's official game-day reports. Per-game and per-report URLs are retained in the data tables. [Basketball-Reference schedules](https://www.basketball-reference.com/leagues/NBA_2027_games.html) · [NBA injury reports](https://www.nba.com/players/injury-report)
