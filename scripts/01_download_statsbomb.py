"""Download StatsBomb open data (events, lineups, 360 frames) for the competitions we use.

Usage:  python scripts/01_download_statsbomb.py
Output: data/raw/statsbomb/{matches,events,lineups,three-sixty}/...
Re-running skips files that already exist.
"""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "statsbomb"

# (competition_id, season_id, label) -- all men's competitions with 360 freeze frames
# (women's competitions excluded: different tactical/physical profile would mix two populations)
COMPETITIONS = [
    (43, 106, "FIFA World Cup 2022"),
    (55, 43, "UEFA Euro 2020"),
    (55, 282, "UEFA Euro 2024"),
    (1267, 107, "African Cup of Nations 2023"),
    (9, 281, "Bundesliga 2023/24"),
    (11, 90, "La Liga 2020/21"),
    (7, 108, "Ligue 1 2021/22"),
    (7, 235, "Ligue 1 2022/23"),
    (44, 107, "MLS 2023"),
]


def fetch(url: str, dest: Path, retries: int = 3) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                dest.write_bytes(r.read())
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            time.sleep(2 ** attempt)
        except Exception:
            time.sleep(2 ** attempt)
    print(f"FAILED: {url}")
    return False


def main():
    all_ids = []
    for comp, season, label in COMPETITIONS:
        dest = ROOT / "matches" / str(comp) / f"{season}.json"
        fetch(f"{BASE}/matches/{comp}/{season}.json", dest)
        matches = json.loads(dest.read_text(encoding="utf-8"))
        print(f"{label}: {len(matches)} matches")
        all_ids += [m["match_id"] for m in matches]

    jobs = []
    for mid in all_ids:
        for kind in ("events", "lineups", "three-sixty"):
            jobs.append((f"{BASE}/{kind}/{mid}.json", ROOT / kind / f"{mid}.json"))

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda j: fetch(*j), jobs))
    print(f"Downloaded/available: {sum(results)}/{len(jobs)} files for {len(all_ids)} matches")


if __name__ == "__main__":
    main()
