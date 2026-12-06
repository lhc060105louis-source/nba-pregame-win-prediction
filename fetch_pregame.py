"""Download raw Basketball-Reference lineups and timestamped NBA injury bulletins."""
import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from settings import DATA as ROOT

LINEUPS = ROOT / "lineups"
REPORTS = ROOT / "injury_reports"
CDN = "https://ak-static.cms.nba.com/referee/injury/"
BREF = "https://www.basketball-reference.com"


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent":"Mozilla/5.0"}), timeout=35) as r:
                return r.read(), r.headers.get("Last-Modified")
        except (HTTPError, URLError, TimeoutError) as exc:
            if isinstance(exc, HTTPError) and exc.code in (403,404):
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt+1))


def games():
    with (ROOT/"games.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def lineup_sources():
    LINEUPS.mkdir(exist_ok=True)
    teams = sorted({(int(g["season"][:4])+1,g[side]) for g in games() for side in ("home_team","away_team")})
    sources = [(f"{team}_{year}.html", f"{BREF}/teams/{team}/{year}_start.html") for year,team in teams]
    sources += [(f"players_{year}.html", f"{BREF}/leagues/NBA_{year}_per_game.html") for year in sorted({y for y,_ in teams})]
    for name,url in sources:
        path = LINEUPS/name
        if not path.exists():
            time.sleep(3.5)
            body,_ = fetch(url)
            if b"</html>" not in body.lower():
                raise ValueError(url)
            path.write_bytes(body)
    print(f"Lineup and name sources: {len(sources)}")


def slot_for(cut):
    if cut.date().isoformat() < "2025-12-22":
        return (cut - timedelta(minutes=30)).replace(minute=30,second=0,microsecond=0), 60
    return cut.replace(minute=15*(cut.minute//15),second=0,microsecond=0), 15


def filename(slot):
    fmt = "%Y-%m-%d_%I%p" if slot.date().isoformat() < "2025-12-22" else "%Y-%m-%d_%I_%M%p"
    return "Injury-Report_" + slot.strftime(fmt) + ".pdf"


def download_day(item):
    day,cutoffs = item
    day_index = REPORTS/(day+".json")
    metadata = json.loads(day_index.read_text()) if day_index.exists() else {}
    for cut in sorted(cutoffs):
        slot,step = slot_for(cut)
        while slot.date() == cut.date() and slot.hour >= 0:
            name = filename(slot)
            path = REPORTS/name
            if name not in metadata or (metadata[name].get("modified") and not path.exists()):
                try:
                    body, modified = fetch(CDN+name)
                except HTTPError as e:
                    if e.code not in (403,404):
                        raise
                    metadata[name] = {"http":e.code}
                else:
                    if not body.startswith(b"%PDF") or not modified:
                        raise ValueError(f"Invalid PDF or missing Last-Modified: {name}")
                    metadata[name] = dict(modified=parsedate_to_datetime(modified).isoformat(),
                                          sha256=hashlib.sha256(body).hexdigest())
                    path.write_bytes(body)
            record = metadata[name]
            if record.get("modified") and datetime.fromisoformat(record["modified"]) <= cut:
                break
            slot -= timedelta(minutes=step)
    serialized = json.dumps(metadata,indent=1)
    if day_index.exists() and day_index.read_text(encoding="utf-8")==serialized:
        return
    temp = day_index.with_suffix(".tmp")
    temp.write_text(serialized, encoding="utf-8")
    temp.replace(day_index)


def injury_sources():
    REPORTS.mkdir(exist_ok=True)
    days = {}
    for g in games():
        cut = datetime.fromisoformat(g["start_et"])-timedelta(minutes=30)
        days.setdefault(cut.date().isoformat(),set()).add(cut)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,_ in enumerate(pool.map(download_day,sorted(days.items())),1):
            if i%100==0:
                print(f"{i}/{len(days)} report dates",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["lineups","injuries"])
    (lineup_sources if p.parse_args().stage=="lineups" else injury_sources)()
