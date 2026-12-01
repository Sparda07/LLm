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

def load_competitions() -> list[tuple[int, int, str, bool]]:
    """ALL men's competitions in StatsBomb open data (with or without 360 frames).
    Women's competitions are excluded: a different tactical/physical profile would mix two populations.
    The list is also saved to data/raw/statsbomb/competitions.json for the case-base builder."""
    dest = ROOT / "competitions.json"
    fetch(f"{BASE}/competitions.json", dest)
    comps = json.loads(dest.read_text(encoding="utf-8"))
    return [(c["competition_id"], c["season_id"], f"{c['competition_name']} {c['season_name']}",
             bool(c.get("match_available_360"))) for c in comps if c["competition_gender"] == "male"]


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
    comps = load_competitions()
    for comp, season, label, has360 in comps:
        dest = ROOT / "matches" / str(comp) / f"{season}.json"
        fetch(f"{BASE}/matches/{comp}/{season}.json", dest)
        matches = json.loads(dest.read_text(encoding="utf-8"))
        all_ids += [(m["match_id"], has360) for m in matches]
    print(f"{len(comps)} men's competition-seasons, {len(all_ids)} matches "
          f"({sum(h for _, h in all_ids)} with 360 data)")

    jobs = []
    for mid, has360 in all_ids:
        kinds = ("events", "lineups", "three-sixty") if has360 else ("events", "lineups")
        for kind in kinds:
            jobs.append((f"{BASE}/{kind}/{mid}.json", ROOT / kind / f"{mid}.json"))

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda j: fetch(*j), jobs))
    print(f"Downloaded/available: {sum(results)}/{len(jobs)} files for {len(all_ids)} matches", flush=True)


if __name__ == "__main__":
    main()
