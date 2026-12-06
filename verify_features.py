"""Cross-check the exported features against pregame histories and source times."""
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from math import isclose

from collect_games import DATA, load_csv, locked_rows, require


def check():
    games = {g["game_id"]:g for g in load_csv(DATA/"games.csv")}
    features = load_csv(DATA/"pregame_features.csv")
    audit = {(r["game_id"],r["team"]):r for r in load_csv(DATA/"pregame_feature_audit.csv")}
    sources = {(r["game_id"],r["team"]):r for r in load_csv(DATA/"pregame_injury_evidence.csv")}
    require([f["game_id"] for f in features]==list(games), "Game membership or order changed")
    require([f["game_id"] for f in features if f["split"]=="test"]==[r["game_id"] for r in locked_rows()],
            "Test set changed")
    require({"home_pts","away_pts","winner","home_win"}.isdisjoint(features[0]), "Current outcome in table")
    prior = defaultdict(list)
    gaps = []
    states = Counter()
    for f in features:
        g = games[f["game_id"]]
        cut = datetime.fromisoformat(f["cutoff_et"])
        require(cut==datetime.fromisoformat(g["start_et"])-timedelta(minutes=30),"Cutoff")
        for side in ("home","away"):
            team = g[side+"_team"]
            prev = prior[g["season"],team]
            k = g["game_id"],team
            trace,injury = audit[k],sources[k]
            pf,pa = [],[]
            for h in prev:
                pair = int(h["home_pts"]),int(h["away_pts"])
                a,b = pair if h["home_team"]==team else pair[::-1]
                pf.append(a)
                pa.append(b)
            wins = [int(x>y) for x,y in zip(pf,pa)]
            n = len(pf)
            last = min(n,5)
            vals = {"prior_games":n,"last5_games":last,
                    "season_win_rate":sum(wins)/n if n else None,
                    "season_pts_for":sum(pf)/n if n else None,
                    "season_pts_against":sum(pa)/n if n else None,
                    "last5_win_rate":sum(wins[-5:])/last if last else None,
                    "last5_mean_margin":(sum(pf[-5:])-sum(pa[-5:]))/last if last else None,
                    "rest_days":(cut.date()-datetime.fromisoformat(prev[-1]["start_et"]).date()).days-1 if n else None}
            if n:
                gaps.append((cut-datetime.fromisoformat(prev[-1]["start_et"])).total_seconds()/3600)
            require(trace["prior_game_ids"]=="|".join(h["game_id"] for h in prev[-2:]),"Prior lineup IDs")
            groups = [set(s.split(",")) for s in trace["prior_starters"].split("|") if s]
            require(len(groups)==min(n,2) and all(len(s)==5 for s in groups),"Invalid prior five")
            vals["starter_changes_last2"] = len(groups[1]-groups[0]) if n>=2 else None
            for col,expected in vals.items():
                value = f[side+"_"+col]
                require(value=="" if expected is None else value!="" and isclose(float(value),expected,abs_tol=1e-7),
                        f"Feature mismatch: {k} {col}")
            if injury["report_et"]:
                require(all(datetime.fromisoformat(injury[s])<=cut for s in ("report_et","uploaded_utc")),
                        "Late source")
            states[g["split"],trace["coverage"]]+=1
            for status in ("out","questionable","doubtful"):
                field = f[side+"_core_"+status]
                named = [x for x in trace["core_"+status+"_names"].split("|") if x]
                require(set(named)<=set(trace["core_names"].split("|")), "Non-core player counted")
                require(field==str(len(named)) if trace["coverage"]=="reported" else field=="",
                        f"Injury zero or missing value mismatch: {k}")
            prior[g["season"],team].append(g)
    require(len(audit)==len(sources)==len(features)*2,"Evidence coverage")
    print(json.dumps({"games":len(features),"teams_with_previous_game":len(gaps),
                      "min_hours_prior_start_to_cutoff":min(gaps),"statuses_by_split":
                       {a+"/"+b:n for (a,b),n in sorted(states.items())}},indent=2))


if __name__=="__main__":
    check()
