"""Build point-in-time features from archived team schedules and NBA bulletins."""
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean

from bs4 import BeautifulSoup, SoupStrainer
from collect_games import DATA, RAW, encode_csv, load_csv, locked_rows, require
from fetch_pregame import BREF, LINEUPS


def key(name):
    folded = unicodedata.normalize("NFKD",name.casefold()).replace("đ","d").replace("ø","o")
    return re.sub("[^a-z]","",folded)


def report_keys(name):
    last, first = name.split(",",1)
    plain = re.sub(r"\s+(Jr\.?|Sr\.?|II|III|IV)$","",last,flags=re.I)
    return {key(first+" "+last), key(first+" "+plain)}


def inputs(games):
    expected = { (g["game_id"],g[s]) for g in games for s in ("away_team","home_team") }
    rotations, names = {}, {}
    years = {str(int(g["season"][:4])+1) for g in games}
    for path in sorted(LINEUPS.glob("*.html")):
        team,year = path.stem.split("_")
        if year not in years:
            continue
        table_id = "per_game_stats" if team=="players" else "starting_lineups_po0"
        soup = BeautifulSoup(path.read_bytes(),"html.parser",parse_only=SoupStrainer("table",id=table_id))
        if team=="players":
            for a in soup.select("#per_game_stats [data-stat=name_display] a"):
                names[Path(a["href"]).stem] = a.get_text(strip=True)
            soup.decompose()
            continue
        for row in soup.select("#starting_lineups_po0 tbody tr"):
            box = row.select_one('[data-stat=box_score_text] a')
            if not box:
                continue
            k = Path(box["href"]).stem,team
            if k not in expected:
                continue
            players = [Path(a["href"]).stem for a in row.select('[data-stat=game_starters] a')]
            require(k not in rotations and len(set(players))==len(players)==5, f"Invalid lineup {k}")
            rotations[k] = tuple(players)
        soup.decompose()
    require(rotations.keys()==expected, f"Missing team-game lineups: {sorted(expected-rotations.keys())[:12]}")
    require(all(p in names for five in rotations.values() for p in five),"Unidentified starter")
    return rotations,names


def check_boxes(games,rotations):
    verified = {r["game_id"] for r in load_csv(DATA/"boxscore_checks.csv")}
    for g in games:
        if g["game_id"] not in verified:
            continue
        page = BeautifulSoup((RAW/(g["game_id"]+".html")).read_bytes(),"html.parser",
                             parse_only=SoupStrainer("table",id=re.compile(r"^box-\w+-game-basic$")))
        for team in (g["home_team"],g["away_team"]):
            starters = []
            for row in page.select(f"#box-{team}-game-basic tbody tr"):
                cell = row.select_one("th")
                if cell.get_text(strip=True)=="Reserves":
                    break
                starters.append(cell["data-append-csv"])
            require(set(starters)==set(rotations[g["game_id"],team]),f"Box lineup mismatch: {g['game_id']} {team}")
        page.decompose()
    return len(verified)


def team_features(g,team,cut,hist,names,injury,distinct_names):
    n = len(hist)
    last5 = hist[-5:]
    prev = hist[-1] if n else None
    last2 = hist[-2:]
    # A team never plays twice in the same ET day in this dataset. Guard against
    # treating a concurrently played or just-started fixture as a completed game.
    if prev:
        require(prev["day"] < g["date_et"] and cut-prev["start"]>=timedelta(hours=12),
                f"Manually verify prior game's final time for {g['game_id']} {team}")
    counts = Counter(p for h in hist for p in h["starters"])
    last_seen = {p:i for i,h in enumerate(hist) for p in h["starters"]}
    core = sorted(counts,key=lambda p:(-counts[p],-last_seen[p],p))[:5]
    change = 5-len(set(last2[0]["starters"]) & set(last2[1]["starters"])) if n>=2 else None
    values = dict(prior_games=n, season_win_rate=mean(h["won"] for h in hist) if n else None,
                  season_pts_for=mean(h["for"] for h in hist) if n else None,
                  season_pts_against=mean(h["against"] for h in hist) if n else None,
                  last5_games=len(last5),last5_win_rate=mean(h["won"] for h in last5) if n else None,
                  last5_mean_margin=mean(h["for"]-h["against"] for h in last5) if n else None,
                  rest_days=(cut.date()-datetime.fromisoformat(prev["day"]).date()).days-1 if n else None,
                  starter_changes_last2=change)
    evidence = dict(prior_game_ids="|".join(h["id"] for h in last2),
                    prior_starters="|".join(",".join(h["starters"]) for h in last2),
                    core_player_ids="|".join(core),core_names="|".join(names[p] for p in core),
                    team_lineups_url=f"{BREF}/teams/{team}/{int(g['season'][:4])+1}_start.html",
                    report_url=injury["report_url"],report_et=injury["report_et"],uploaded_utc=injury["uploaded_utc"])
    if injury["report_et"]:
        require(max(datetime.fromisoformat(injury[k]) for k in ("report_et","uploaded_utc"))<=cut,
                "Post-cutoff report")
    require(datetime.fromisoformat(injury["cutoff_et"])==cut, "Injury cutoff differs")
    statuses = json.loads(injury["player_status_json"])
    matched = defaultdict(list)
    ambiguous = []
    for listing,status in statuses.items():
        if status not in ("Out","Questionable","Doubtful"):
            continue
        identity = report_keys(listing)
        eligible = [p for p in core if identity & nba_names(names[p])]
        if len(eligible)==1:
            matched[status].append(names[eligible[0]])
        elif eligible or any(possible_surname(listing,names[p]) for p in core):
            # Same last name is not sufficient evidence to attribute an injury.
            # A known distinct player can safely be excluded.
            if not identity & distinct_names or eligible:
                ambiguous.append(listing)
    state = injury["report_state"]
    if not core:
        state = "no_prior_starters"
    elif state=="reported" and ambiguous:
        state = "unresolved_identity"
    for status in ("Out","Questionable","Doubtful"):
        values["core_"+status.lower()] = len(matched[status]) if state=="reported" else None
        evidence["core_"+status.lower()+"_names"] = "|".join(matched[status])
    evidence.update(coverage=state,unresolved_names="|".join(ambiguous))
    return values,evidence


# Equivalences below only concern player identity. No retrospective statistics are used.
ALIASES = {"KJ Martin": ("Kenyon Martin",), "Bub Carrington": ("Carlton Carrington",),
           "Alex Sarr": ("Alexandre Sarr",), "Yang Hansen": ("Hansen Yang",)}


def nba_names(name):
    suffixless = re.sub(r"\s+(Jr\.?|Sr\.?|II|III|IV)$","",name)
    return {key(n) for n in (name,suffixless,*ALIASES.get(name,()))}


def possible_surname(listing,name):
    surname = re.sub(r"\s+(Jr\.?|Sr\.?|II|III|IV)$","",listing.split(",")[0],flags=re.I)
    return key(surname) in key(name)


def build():
    games = load_csv(DATA/"games.csv")
    require({g["game_id"] for g in games if g["split"]=="test"}=={r["game_id"] for r in locked_rows()},
            "Test membership differs")
    rotations,names = inputs(games)
    distinct_names = {k for name in names.values() for k in nba_names(name)}
    verified = check_boxes(games,rotations)
    injuries = {(r["game_id"],r["team"]):r for r in load_csv(DATA/"pregame_injury_evidence.csv")}
    history = defaultdict(list)
    features, audit = [],[]
    for g in sorted(games,key=lambda r:(r["start_utc"],r["game_id"])):
        start = datetime.fromisoformat(g["start_et"])
        cut = start - timedelta(minutes=30)
        row = {k:g[k] for k in ("game_id","season","split","start_et","away_team","home_team")}
        row["cutoff_et"] = cut.isoformat()
        for side in ("home","away"):
            team = g[side+"_team"]
            vals,trace = team_features(g,team,cut,history[g["season"],team],
                                       names,injuries[g["game_id"],team],distinct_names)
            row.update({side+"_"+k:round(v,8) if isinstance(v,float) else v for k,v in vals.items()})
            audit.append(dict(game_id=g["game_id"],team=team,**trace))
        features.append(row)
        # Only after emitting both sides may the current game's result/lineup enter history.
        for side,opp in (("home","away"),("away","home")):
            team = g[side+"_team"]
            pf,pa = int(g[side+"_pts"]),int(g[opp+"_pts"])
            history[g["season"],team].append({"id":g["game_id"],"day":g["date_et"],"start":start,
                    "for":pf,"against":pa,"won":int(pf>pa),"starters":rotations[g["game_id"],team]})
    for name,rows in [("pregame_features",features),("pregame_feature_audit",audit)]:
        tmp = DATA/(name+".tmp")
        tmp.write_bytes(encode_csv(rows))
        tmp.replace(DATA/(name+".csv"))
    print("Feature rows:",len(features),"Historical box scores cross-checked:",verified)
    print("Team-game coverage:",dict(Counter(r["coverage"] for r in audit)))


if __name__=="__main__":
    build()
