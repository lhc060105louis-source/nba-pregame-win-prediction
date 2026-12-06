"""NBA pregame backtest. Run fit, then test. All artifacts stay local."""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
import hashlib
import itertools
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from settings import DATA, TEST_SIZE, TRAIN_YEARS

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "local"
MODELS = RUN / "models"
SEED = 441
LR_C = [0.01, 0.1, 1.0, 10.0]
DEPTHS = [4, 8, None]
LEAVES = [5, 20]
TREES = [50, 150, 300]
FEATURES = [f"{side}_{field}" for side in ("home", "away") for field in
            ("prior_games", "season_win_rate", "season_pts_for", "season_pts_against",
             "last5_games", "last5_win_rate", "last5_mean_margin", "rest_days",
             "starter_changes_last2", "core_out", "core_questionable", "core_doubtful")]
INPUTS = ["pregame_features.csv", "games.csv", "test_manifest.csv", "test_manifest.lock.json"]
METRIC_COLS = ["utc", "trial", "model", "step", "params", "seed", "split", "n",
               "correct", "accuracy", "log_loss"]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scores(y, p, model):
    pred = np.ones(len(p), dtype=int) if model == "home" else (p >= 0.5).astype(int)
    return dict(n=len(y), correct=int(np.count_nonzero(pred == y)), accuracy=float(accuracy_score(y,pred)),
                log_loss=float(log_loss(y,p,labels=[0,1])))


def frames(features):
    # Training and validation are the only splits with labels during fitting.
    with (DATA/"games.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in ("train","validation")]
    games = pd.DataFrame(rows).set_index("game_id",verify_integrity=True)
    result = {}
    members = []
    train_seasons = {f"{y-1}-{str(y)[-2:]}" for y in TRAIN_YEARS}
    for split, seasons, count in [("train",train_seasons,1230*len(train_seasons)),
                                  ("validation",{"2025-26"},1230)]:
        sub = features.loc[features.split.eq(split)]
        target = games.loc[games.split.eq(split)].reindex(sub.index)
        if (len(sub)!=count or set(sub.season)!=seasons or len(games[games.split.eq(split)])!=count
            or not target[["season","home_team","away_team","start_et"]].equals(
                sub[["season","home_team","away_team","start_et"]])):
            raise ValueError(f"Sample mismatch: {split}")
        labels = (target.home_pts.astype(int)>target.away_pts.astype(int)).astype(int)
        result[split] = sub[FEATURES],labels
        members.append(sub[["season","split","start_et"]])
    return result,pd.concat(members)


def fit(features):
    dev,members = frames(features)
    RUN.mkdir(parents=True,exist_ok=False)
    MODELS.mkdir()
    members.to_csv(RUN/"development_samples.csv")
    ranges = {s:dict(n=len(g),first_et=g.start_et.iloc[0],last_et=g.start_et.iloc[-1],
                     seasons=g.season.unique().tolist()) for s,g in members.groupby("split")}
    config = dict(created_utc=now(),seed=SEED,native_threads=1,forest_jobs=1,
                  versions=dict(python=platform.python_version(),sklearn=sklearn.__version__,
                                pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,
                                joblib=joblib.__version__),
                  dataset_sha256={name:sha(DATA/name) for name in INPUTS}, samples=ranges,
                  predictors=FEATURES,imputation="train median + missing indicators; standardize for logistic only",
                  grids=dict(logistic_C=LR_C, forest_max_depth=DEPTHS,forest_min_samples_leaf=LEAVES,
                             forest_n_estimators=TREES),
                  metric_schedule="Full fixed train and validation after each fitted candidate / forest tree checkpoint",
                  decision="Always home for baseline, otherwise home when p(home) >= 0.5",
                  selection="Minimize validation binary natural-log loss; keep first candidate on exact tie",
                  error_example="First chronological error by validation-selected family",
                  refit="Keep fitted training-only model and preprocessing")
    write_json(RUN/"config.json",config)
    log = RUN/"metrics.csv"
    with log.open("x",encoding="utf-8",newline="") as f:
        csv.DictWriter(f,fieldnames=METRIC_COLS).writeheader()
    best = {}
    trial = 0
    x,y = dev["train"]

    def record(family,pipe,params,step):
        nonlocal trial
        trial += 1
        metrics = {}
        for split,(xs,ys) in dev.items():
            p = pipe.predict_proba(xs)[:,1]
            metrics[split] = scores(ys,p,family)
            with log.open("a",encoding="utf-8",newline="") as f:
                csv.DictWriter(f,fieldnames=METRIC_COLS).writerow(dict(utc=now(),trial=trial,model=family,
                    step=step,params=json.dumps(params,sort_keys=True),seed=SEED,split=split,**metrics[split]))
        if family not in best or metrics["validation"]["log_loss"] < best[family]["validation"]["log_loss"]:
            path = MODELS/(family+".joblib")
            tmp = path.with_suffix(".tmp")
            joblib.dump(pipe,tmp,compress=3)
            tmp.replace(path)
            best[family] = dict(trial=trial,params=params,step=step,sha256=sha(path),**metrics)

    baseline = DummyClassifier(strategy="prior",random_state=SEED).fit(x,y)
    if baseline.classes_[np.argmax(baseline.class_prior_)] != 1:
        raise ValueError("Saved prior classifier must also predict home for this dataset")
    record("home",baseline,dict(strategy="prior",p_home=float(baseline.class_prior_[1])),1)
    for c in LR_C:
        estimator = LogisticRegression(C=c,solver="lbfgs",max_iter=1000,tol=1e-6,random_state=SEED)
        pipe = make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),estimator)
        pipe.fit(x,y)
        if max(estimator.n_iter_)>=estimator.max_iter:
            raise ValueError("Logistic fit did not converge")
        record("logistic",pipe,estimator.get_params(),int(max(estimator.n_iter_)))
    for depth,leaf in itertools.product(DEPTHS,LEAVES):
        forest = RandomForestClassifier(n_estimators=TREES[0],max_depth=depth,min_samples_leaf=leaf,
                                        warm_start=True,random_state=SEED,n_jobs=1,max_features="sqrt")
        pipe = make_pipeline(SimpleImputer(strategy="median",add_indicator=True),forest)
        pipe.fit(x,y)
        transformed = pipe[0].transform(x)
        for n in TREES:
            if n!=TREES[0]:
                forest.set_params(n_estimators=n)
                forest.fit(transformed,y)
            record("forest",pipe,forest.get_params(),n)
    winner = min(best,key=lambda k:best[k]["validation"]["log_loss"])
    write_json(RUN/"selection.json",dict(frozen_utc=now(),winner=winner,models=best))
    print("Frozen:",winner,"; candidates:",trial)


def test(features):
    config = read_json(RUN/"config.json")
    selected = read_json(RUN/"selection.json")["models"]
    for name,expected in config["dataset_sha256"].items():
        if sha(DATA/name)!=expected:
            raise ValueError(f"Input drift: {name}")
    lock = read_json(DATA/"test_manifest.lock.json")
    manifest = pd.read_csv(DATA/"test_manifest.csv").set_index("game_id",verify_integrity=True)
    subset = features.loc[features.split.eq("test")]
    ids = manifest.index
    if (sha(DATA/"test_manifest.csv")!=lock["sha256"] or len(ids)!=TEST_SIZE or not ids.equals(subset.index)
        or not manifest[["start_et","home_team","away_team"]].equals(subset[["start_et","home_team","away_team"]])):
        raise ValueError("Locked test roster mismatch")
    predictions = manifest[["start_et","away_team","home_team"]].copy()
    # Persist probabilities before reading test outcomes. Reuse them on a resumed scoring run.
    output = RUN/"test_probabilities.csv"
    if (RUN/"comparison.csv").exists():
        raise FileExistsError("The final comparison already exists")
    if not output.exists():
        for family,summary in selected.items():
            path = MODELS/(family+".joblib")
            if sha(path)!=summary["sha256"]:
                raise ValueError(f"Changed model: {family}")
            model = joblib.load(path)
            predictions[family+"_p_home"] = model.predict_proba(subset[FEATURES])[:,1]
        temp = output.with_suffix(".tmp")
        predictions.to_csv(temp)
        temp.replace(output)
    predictions = pd.read_csv(output,float_precision="round_trip").set_index("game_id",verify_integrity=True)
    if not predictions.index.equals(ids):
        raise ValueError("Predictions not in locked order")
    games = pd.read_csv(DATA/"games.csv").set_index("game_id",verify_integrity=True).loc[ids]
    predictions[["away_pts","home_pts"]] = games[["away_pts","home_pts"]]
    y = (games.home_pts>games.away_pts).astype(int)
    rows = []
    for family,summary in selected.items():
        p = predictions[family+"_p_home"]
        predictions[family+"_pick"] = np.where((p>=0.5) | (family=="home"),games.home_team,games.away_team)
        for split in ("train","validation"):
            rows.append(dict(model=family,split=split,**summary[split]))
        rows.append(dict(model=family,split="test",**scores(y,p,family)))
    predictions.to_csv(RUN/"test_predictions.csv")
    pd.DataFrame(rows).to_csv(RUN/"comparison.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fit","test"])
    args=parser.parse_args()
    frame=pd.read_csv(DATA/"pregame_features.csv").set_index("game_id",verify_integrity=True)
    with threadpool_limits(limits=1):
        (fit if args.stage=="fit" else test)(frame)
