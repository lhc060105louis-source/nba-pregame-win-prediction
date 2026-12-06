"""Extract the official NBA bulletin available at each scheduled tip minus 30 minutes."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import pymupdf
from fetch_pregame import CDN, REPORTS, ROOT, filename, games, slot_for

ET = ZoneInfo("America/New_York")
TEAMS = dict(line.split("|",1) for line in """ATL|Atlanta Hawks
BOS|Boston Celtics
BRK|Brooklyn Nets
CHO|Charlotte Hornets
CHI|Chicago Bulls
CLE|Cleveland Cavaliers
DAL|Dallas Mavericks
DEN|Denver Nuggets
DET|Detroit Pistons
GSW|Golden State Warriors
HOU|Houston Rockets
IND|Indiana Pacers
LAC|LA Clippers
LAL|Los Angeles Lakers
MEM|Memphis Grizzlies
MIA|Miami Heat
MIL|Milwaukee Bucks
MIN|Minnesota Timberwolves
NOP|New Orleans Pelicans
NYK|New York Knicks
OKC|Oklahoma City Thunder
ORL|Orlando Magic
PHI|Philadelphia 76ers
PHO|Phoenix Suns
POR|Portland Trail Blazers
SAC|Sacramento Kings
SAS|San Antonio Spurs
TOR|Toronto Raptors
UTA|Utah Jazz
WAS|Washington Wizards""".splitlines())
ABBR = {"BRK":"BKN","CHO":"CHA","PHO":"PHX"}
STATUSES = {"Out","Available","Questionable","Doubtful","Probable"}


@lru_cache(maxsize=32)
def parse(name, sha):
    raw = (REPORTS/name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Source checksum changed: {name}")
    date = matchup = team = None
    result = {}
    status_lines = 0
    header_names = {"Game Date":"date", "Matchup":"match", "Team":"team",
                    "Player Name":"name", "Current Status":"status"}
    columns = {}
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        for page in doc:
            lines = [line for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]
                     for line in block.get("lines", [])]
            grouped = defaultdict(dict)
            for line in lines:
                s = " ".join("".join(span["text"] for span in line["spans"]).split())
                if s in STATUSES:
                    status_lines += 1
                x,y = (pymupdf.Rect(line["bbox"])*page.rotation_matrix)[:2]
                if s.startswith("Injury Report:"):
                    stamp = datetime.strptime(s.split(": ",1)[1],"%m/%d/%y %I:%M %p").replace(tzinfo=ET)
                    continue
                if s in header_names:
                    columns[header_names[s]] = x
                    continue
                if s in ("Game Time","Reason"):
                    continue
                for col,left in columns.items():
                    if abs(x-left) <= 3:
                        group = grouped[round(y,1)]
                        group[col] = (group.get(col,"")+" "+s).strip()
                        break
            for _,row in sorted(grouped.items()):
                if "date" in row:
                    date = datetime.strptime(row["date"],"%m/%d/%Y").date().isoformat()
                if "match" in row:
                    matchup = row["match"]
                    team = None
                if "team" in row:
                    team = row["team"].replace("Los Angeles Clippers","LA Clippers")
                if not team or not date or not matchup:
                    continue
                record = result.setdefault((date,matchup,team), {"complete":True,"players":{}})
                player, status = row.get("name",""), row.get("status","")
                if not player and not status:
                    continue
                if status in STATUSES and "," in player:
                    record["players"][player] = status
                elif "no injuries" not in (player+" "+status).lower():
                    record["complete"] = False
    parsed_count = sum(len(r["players"]) for r in result.values())
    if parsed_count != status_lines or filename(stamp)!=name:
        raise ValueError(f"PDF completeness or date mismatch: {name} ({parsed_count}/{status_lines})")
    return stamp,result


def main():
    result = []
    for g in games():
        cut = datetime.fromisoformat(g["start_et"]) - timedelta(minutes=30)
        day = g["date_et"]
        meta = json.loads((REPORTS/(day+".json")).read_text())
        slot,step = slot_for(cut)
        team_rows = {}
        while slot.date()==cut.date():
            name = filename(slot)
            m = meta.get(name,{})
            if m.get("modified") and datetime.fromisoformat(m["modified"]) <= cut:
                stamp,teams = parse(name,m["sha256"])
                if stamp <= cut:
                    match = "@".join(ABBR.get(g[side],g[side]) for side in ("away_team","home_team"))
                    for side in ("away_team","home_team"):
                        team = g[side]
                        block = teams.get((day,match,TEAMS[team]))
                        state = "absent_from_report" if block is None else (
                            "reported" if block["complete"] and block["players"] else "unconfirmed")
                        team_rows[team] = dict(report_et=stamp.isoformat(),uploaded_utc=m["modified"],
                            report_url=CDN+name, report_state=state,
                            player_status_json=json.dumps(block["players"] if block else {},ensure_ascii=False))
                    break
            slot -= timedelta(minutes=step)
        for side in ("home_team","away_team"):
            team = g[side]
            r = team_rows.get(team,dict(report_et="",uploaded_utc="",report_url="",
                                        report_state="no_verified_report",player_status_json="{}"))
            result.append(dict(game_id=g["game_id"],team=team,cutoff_et=cut.isoformat(),**r))
    out = ROOT/"pregame_injury_evidence.csv"
    with out.with_suffix(".tmp").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    out.with_suffix(".tmp").replace(out)


if __name__=="__main__":
    main()
