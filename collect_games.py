"""Basketball-Reference schedule collection. Run lock, build, then verify."""
import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup, SoupStrainer


from settings import DATA, TEST_SIZE, TRAIN_YEARS

RAW = DATA / "raw"
SITE = "https://www.basketball-reference.com"
ET = ZoneInfo("America/New_York")
MONTHS = "october november december january february march april".split()
LAST_DAY = {2022: "2022-04-10", 2023: "2023-04-09", 2024: "2024-04-14", 2025: "2025-04-13", 2026: "2026-04-12",
            2027: "2026-12-03"}
CUP_FINALS = {"2023-12-09", "2024-12-17", "2025-12-16"}
LOCK = DATA / "test_manifest.csv"
RECEIPT = DATA / "test_manifest.lock.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def source(path):
    return SITE + ("/leagues/" if path.name.startswith("NBA_") else "/boxscores/") + path.name


def page(name, *, parse_only=None):
    path = RAW / name
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        time.sleep(3.5)
        part = path.with_suffix(".part")
        subprocess.run([shutil.which("curl.exe") or "curl", "-L", "-fsS",
                        "--max-time", "45", source(path), "-o", str(part)], check=True)
        require(b"</html>" in part.read_bytes().lower(), f"Incomplete HTML: {name}")
        part.replace(path)
    return BeautifulSoup(path.read_bytes(), "html.parser", parse_only=parse_only)


def encode_csv(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def schedule(year, month, *, scores=False):
    name = f"NBA_{year}_games-{month}.html"
    soup = page(name)
    table = soup.select_one("table#schedule")
    require(table and table.select_one('thead [data-stat="game_start_time"]').get_text(strip=True)
            == "Start (ET)", f"Missing Eastern schedule: {name}")
    for tr in table.select("tbody tr"):
        cells = {cell.get("data-stat"): cell for cell in tr.find_all(["td", "th"], recursive=False)}
        if "visitor_team_name" not in cells:
            continue
        calendar_day = datetime.strptime(cells["date_game"].get_text(strip=True), "%a, %b %d, %Y").date()
        day = calendar_day.isoformat()
        if day > LAST_DAY[year] or day in CUP_FINALS:
            continue
        box = cells["box_score_text"].find("a")
        if not box:
            # Rescheduled fixtures may have a separate, unplayed placeholder.
            remark = cells["game_remarks"].get_text(strip=True).lower()
            require("postpon" in remark or "cancel" in remark, f"Missing final box: {name} {day} {remark}")
            continue
        box_url = SITE + box["href"]
        game_id = Path(box["href"]).stem
        home, away = [cells[side + "_team_name"].a["href"].split("/")[2]
                      for side in ("home", "visitor")]
        require(re.fullmatch(r"\d{9}[A-Z]{3}", game_id) and game_id.endswith(home)
                and game_id[:8] == calendar_day.strftime("%Y%m%d") and home != away,
                f"Invalid matchup: {game_id}")
        clock = cells["game_start_time"].get_text(strip=True)
        tip = datetime.strptime(day + " " + clock + "m", "%Y-%m-%d %I:%M%p").replace(tzinfo=ET)
        row = dict(game_id=game_id, season=f"{year-1}-{str(year)[-2:]}", date_et=day,
                   start_et=tip.isoformat(), start_utc=tip.astimezone(timezone.utc).isoformat(),
                   away_team=away, home_team=home, box_url=box_url, schedule_url=source(RAW/name))
        if scores:
            away_pts, home_pts = [int(cells[key].get_text(strip=True)) for key in ("visitor_pts","home_pts")]
            require(min(away_pts, home_pts) > 0 and home_pts != away_pts, f"Invalid score: {game_id}")
            row.update(away_pts=away_pts, home_pts=home_pts)
        yield row


def by_time(game):
    return game["start_utc"], game["game_id"]


def lock():
    candidates = sorted((g for month in ("november","december") for g in schedule(2027, month)
                         if "2026-11-01" <= g["date_et"] <= "2026-12-03"), key=by_time)
    require(len({g["game_id"] for g in candidates}) == len(candidates), "Duplicate test candidate")
    require(len(candidates)==TEST_SIZE, "Schedule no longer matches the recorded test window")
    DATA.mkdir(exist_ok=True)
    payload = encode_csv(candidates[:TEST_SIZE])
    if LOCK.exists() or RECEIPT.exists():
        require(LOCK.read_bytes() == payload and json.loads(RECEIPT.read_text())["sha256"]
                == digest(payload), "Existing lock or its source differs; inspect manually")
        return
    with LOCK.open("xb") as file:
        file.write(payload)
    metadata = dict(locked_utc=datetime.now(timezone.utc).isoformat(), candidates=len(candidates),
                    selected=min(len(candidates),TEST_SIZE), sha256=digest(payload),
                    order=["start_utc","game_id"], id_system="Basketball-Reference box score ID",
                    status_rule="Box Score link present", window_et=["2026-11-01","2026-12-03"],
                    source_sha256={p.name:digest(p.read_bytes()) for p in
                        [RAW/f"NBA_2027_games-{m}.html" for m in ("november","december")]})
    RECEIPT.write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    print(f"Locked {metadata['selected']} of {len(candidates)} games. Last: {candidates[:TEST_SIZE][-1]['game_id']}")


def locked_rows():
    meta = json.loads(RECEIPT.read_text(encoding="utf-8"))
    require(digest(LOCK.read_bytes()) == meta["sha256"], "Manifest digest mismatch")
    return load_csv(LOCK)


def build():
    selected = {g["game_id"]:g for g in locked_rows()}
    games = []
    for year in LAST_DAY:
        for month in MONTHS[:3] if year == 2027 else MONTHS:
            for g in schedule(year, month, scores=True):
                if g["game_id"] in selected:
                    require(all(g[k] == v for k,v in selected[g["game_id"]].items()), "Manifest divergence")
                    split = "test"
                elif year == 2027:
                    require(g["date_et"] < "2026-11-01", "Unexpected game outside the test manifest")
                    split = "history"
                else:
                    split = "validation" if year == 2026 else "train"
                games.append(dict(**g, split=split))
    require(len({g["game_id"] for g in games}) == len(games), "Duplicate game")
    require({g["game_id"] for g in games if g["split"] == "test"} == set(selected), "Missing test games")
    for year in (*TRAIN_YEARS, 2026):
        season = [g for g in games if g["season"].startswith(str(year-1))]
        appearances = Counter(g[k] for g in season for k in ("away_team","home_team"))
        require(len(season) == 1230 and len(appearances)==30 and set(appearances.values())=={82},
                f"Incomplete regular season: {year}, {len(season)}, {appearances}")
    games.sort(key=by_time)
    (DATA/"games.csv").write_bytes(encode_csv(games))
    print(dict(Counter(g["split"] for g in games)))


def verify_standings(games):
    checked = []
    for year in (*TRAIN_YEARS, 2026):
        name = f"NBA_{year}_standings.html"
        season = [g for g in games if g["season"].startswith(str(year - 1))]
        rows = page(name).select("#confs_standings_E tbody tr, #confs_standings_W tbody tr")
        require(len(rows) == 30, f"Missing conference standings: {year}")
        for row in rows:
            team = row.select_one('[data-stat=team_name] a')["href"].split("/")[2]
            scores = []
            for g in season:
                if team in (g["away_team"], g["home_team"]):
                    points = int(g["home_pts"]), int(g["away_pts"])
                    scores.append(points if team == g["home_team"] else points[::-1])
            wins = sum(a > b for a,b in scores)
            losses = len(scores) - wins
            expected = {stat:row.select_one(f"[data-stat={stat}]").get_text(strip=True)
                        for stat in ("wins","losses","pts_per_g","opp_pts_per_g")}
            require((wins, losses) == (int(expected["wins"]), int(expected["losses"])),
                    f"Record differs: {year} {team}")
            for idx, key in enumerate(("pts_per_g","opp_pts_per_g")):
                average = sum(pair[idx] for pair in scores)/len(scores)
                require(abs(average-float(expected[key])) <= 0.050001, f"PPG differs: {year} {team} {key}")
            checked.append(dict(season=season[0]["season"], team=team, season_games=len(scores),
                                **expected, standings_url=source(RAW/name), result="match"))
    require(len({(r["season"],r["team"]) for r in checked}) == 30*(len(TRAIN_YEARS)+1), "Duplicate standings rows")
    (DATA/"standings_checks.csv").write_bytes(encode_csv(checked))


def verify():
    games = load_csv(DATA/"games.csv")
    selected = {r["game_id"] for r in locked_rows()}
    verify_standings(games)
    # Check the entire test set, and the opening, middle and closing games of each full season.
    for year in (*TRAIN_YEARS,2026):
        season = [g for g in games if g["season"].startswith(str(year-1))]
        selected.update(season[i]["game_id"] for i in (0,len(season)//2,-1))
    selected.add("202310240GSW")
    audited = []
    for g in games:
        if g["game_id"] not in selected:
            continue
        soup = page(g["game_id"] + ".html", parse_only=SoupStrainer("div", class_="scorebox"))
        box = soup.select_one(".scorebox")
        teams = [a["href"].split("/")[2] for a in box.select("strong a") if a["href"].startswith("/teams/")]
        points = [s.get_text(strip=True) for s in box.select(".score")]
        metadata = [d.get_text(strip=True) for d in box.select(".scorebox_meta div")]
        clocks = [s for s in metadata if re.match(r"^\d{1,2}:\d{2} [AP]M,", s)]
        require(len(clocks) == 1, f"Missing or ambiguous game time: {g['game_id']}")
        tip = datetime.strptime(clocks[0], "%I:%M %p, %B %d, %Y").replace(tzinfo=ET)
        require(teams == [g["away_team"],g["home_team"]] and points == [g["away_pts"],g["home_pts"]]
                and tip.isoformat() == g["start_et"], f"Mismatch in box score {g['game_id']}: {teams} {points} {tip}")
        audited.append(dict(game_id=g["game_id"], split=g["split"], box_start_et=tip.isoformat(),
                            box_away=teams[0],box_home=teams[1],box_away_pts=points[0],
                            box_home_pts=points[1],box_url=g["box_url"], result="match"))
        soup.decompose()
    require(len(audited)==len(selected), "Audit missing games")
    (DATA/"boxscore_checks.csv").write_bytes(encode_csv(audited))
    print(f"{len(audited)} box scores match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock","build","verify"])
    stage = parser.parse_args().stage
    {"lock":lock, "build":build, "verify":verify}[stage]()
