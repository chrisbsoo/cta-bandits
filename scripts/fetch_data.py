#!/usr/bin/env python3
"""Download and build the SQLite datasets for the CTA-bandits applications section.

Sources
-------
kuairand   : KuaiRand-Pure (Kuaishou short-video recommender) interaction logs,
             video metadata/stats, and user features.
             https://zenodo.org/records/10439422  (CC-BY-SA-4.0)
netflix    : Netflix Tudum public Top 10 weekly TSVs.
             https://top10.netflix.com/data/    (Netflix public data)
unsplash   : Unsplash official photo statistics API (last 30 days, daily).
             https://unsplash.com/documentation#get-a-photos-statistics
             Requires a free access key in UNSPLASH_ACCESS_KEY.
unsplash-lite : Unsplash Lite Dataset (25k photos, lifetime stats, keywords,
                collections, colors, and up to 1 year of search conversions).
                https://unsplash.com/data/lite/latest  (free, no key)

Outputs (default: <repo>/data/)
-------------------------------
kuairand.sqlite, netflix.sqlite, unsplash.sqlite, unsplash_lite.sqlite

Usage
-----
    python scripts/fetch_data.py all
    python scripts/fetch_data.py kuairand
    python scripts/fetch_data.py netflix
    python scripts/fetch_data.py unsplash-lite
    UNSPLASH_ACCESS_KEY=... python scripts/fetch_data.py unsplash --max-photos 40
    python scripts/fetch_data.py unsplash-refresh   # backfill lifetime totals

The script is stdlib-only on purpose: the repo environment does not ship pandas.
Downloads are cached under data/raw/, so re-running the build does not re-download.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sqlite3
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
RAW = DATA / "raw"

KUAIRAND = {
    "url": "https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz",
    "tar": RAW / "kuairand_pure.tar.gz",
    "dir": RAW / "KuaiRand-Pure" / "data",
    "md5": "0820331067a3784d9691136f772b35a7",
}

NETFLIX = {
    "global": (
        "https://top10.netflix.com/data/all-weeks-global.tsv",
        RAW / "netflix_all_weeks_global.tsv",
    ),
    "countries": (
        "https://top10.netflix.com/data/all-weeks-countries.tsv",
        RAW / "netflix_all_weeks_countries.tsv",
    ),
    "popular": (
        "https://top10.netflix.com/data/most-popular.tsv",
        RAW / "netflix_most_popular.tsv",
    ),
}

UA = "cta-bandits-research/0.1 (academic use)"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def load_dotenv(path: Path = REPO / ".env") -> None:
    """Load simple KEY=VALUE pairs from <repo>/.env without overriding the env."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def download(url: str, dest: Path, min_bytes: int = 1) -> Path:
    """Download url -> dest unless a plausible file already exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        log(f"cached {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total and done % (50 << 20) < (1 << 20):
                log(f"  {done / 1e6:.0f}/{total / 1e6:.0f} MB")
    if tmp.stat().st_size < min_bytes:
        raise RuntimeError(f"download too small: {tmp} ({tmp.stat().st_size} bytes)")
    tmp.replace(dest)
    log(f"saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def open_tsv(path: Path):
    """Yield dict rows from a plain or gzipped TSV."""
    if path.suffix == ".gz":
        fh = gzip.open(path, "rt", encoding="utf-8", newline="")
    else:
        fh = open(path, "r", encoding="utf-8", newline="")
    with fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            yield row


def to_int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fresh_db(path: Path) -> sqlite3.Connection:
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;
        PRAGMA cache_size = -200000;
        """
    )
    return conn


def finish(conn: sqlite3.Connection, path: Path) -> None:
    conn.commit()
    conn.execute("PRAGMA optimize")
    conn.commit()
    conn.close()
    log(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


# --------------------------------------------------------------------------- #
# KuaiRand-Pure (Kuaishou short-video recommender logs)
# --------------------------------------------------------------------------- #
def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_kuairand_extracted() -> Path:
    data_dir = KUAIRAND["dir"]
    if (data_dir / "video_features_basic_pure.csv").exists():
        return data_dir
    tar_path = download(KUAIRAND["url"], KUAIRAND["tar"], min_bytes=40_000_000)
    digest = _md5(tar_path)
    if digest != KUAIRAND["md5"]:
        raise RuntimeError(
            f"KuaiRand-Pure md5 mismatch: {digest} != {KUAIRAND['md5']}"
        )
    log(f"extracting {tar_path.name}")
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(RAW)
    if not (data_dir / "video_features_basic_pure.csv").exists():
        raise RuntimeError("KuaiRand-Pure extraction failed")
    return data_dir


def build_kuairand(db_path: Path = DATA / "kuairand.sqlite") -> Path:
    data_dir = _ensure_kuairand_extracted()
    conn = fresh_db(db_path)
    conn.executescript(
        """
        CREATE TABLE videos (
            video_id        INTEGER PRIMARY KEY,
            author_id       INTEGER NOT NULL,
            video_type      TEXT,
            upload_dt       TEXT,
            upload_type     TEXT,
            visible_status  REAL,
            video_duration  REAL,
            server_width    REAL,
            server_height   REAL,
            music_id        INTEGER,
            music_type      REAL,
            tag             TEXT
        );
        CREATE TABLE users (
            user_id                     INTEGER PRIMARY KEY,
            user_active_degree          TEXT,
            is_lowactive_period         INTEGER,
            is_live_streamer            INTEGER,
            is_video_author             INTEGER,
            follow_user_num             INTEGER,
            follow_user_num_range       TEXT,
            fans_user_num               INTEGER,
            fans_user_num_range         TEXT,
            friend_user_num             INTEGER,
            friend_user_num_range       TEXT,
            register_days               INTEGER,
            register_days_range         TEXT,
            onehot_feat0 REAL, onehot_feat1 REAL, onehot_feat2 REAL,
            onehot_feat3 REAL, onehot_feat4 REAL, onehot_feat5 REAL,
            onehot_feat6 REAL, onehot_feat7 REAL, onehot_feat8 REAL,
            onehot_feat9 REAL, onehot_feat10 REAL, onehot_feat11 REAL,
            onehot_feat12 REAL, onehot_feat13 REAL, onehot_feat14 REAL,
            onehot_feat15 REAL, onehot_feat16 REAL, onehot_feat17 REAL
        );
        CREATE TABLE interactions (
            user_id             INTEGER NOT NULL,
            video_id            INTEGER NOT NULL,
            date                INTEGER NOT NULL,
            hourmin             INTEGER,
            time_ms             INTEGER,
            is_click            INTEGER,
            is_like             INTEGER,
            is_follow           INTEGER,
            is_comment          INTEGER,
            is_forward          INTEGER,
            is_hate             INTEGER,
            long_view           INTEGER,
            play_time_ms        INTEGER,
            duration_ms         INTEGER,
            profile_stay_time   INTEGER,
            comment_stay_time   INTEGER,
            is_profile_enter    INTEGER,
            is_rand             INTEGER,
            tab                 INTEGER,
            log_group           TEXT NOT NULL,
            log_file            TEXT NOT NULL
        );
        """
    )

    # videos (basic metadata)
    rows = []
    with (data_dir / "video_features_basic_pure.csv").open(
        newline="", encoding="utf-8"
    ) as fh:
        for r in csv.DictReader(fh):
            rows.append(
                (
                    to_int(r["video_id"]),
                    to_int(r["author_id"]),
                    r["video_type"],
                    r["upload_dt"],
                    r["upload_type"],
                    to_float(r["visible_status"]),
                    to_float(r["video_duration"]),
                    to_float(r["server_width"]),
                    to_float(r["server_height"]),
                    to_int(r["music_id"]),
                    to_float(r["music_type"]),
                    r["tag"],
                )
            )
    conn.executemany(
        "INSERT INTO videos VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows
    )
    log(f"kuairand videos: {len(rows):,} rows")

    # users
    user_cols = (
        "user_id,user_active_degree,is_lowactive_period,is_live_streamer,"
        "is_video_author,follow_user_num,follow_user_num_range,fans_user_num,"
        "fans_user_num_range,friend_user_num,friend_user_num_range,"
        "register_days,register_days_range,"
        + ",".join(f"onehot_feat{i}" for i in range(18))
    )
    placeholders = ",".join("?" * (13 + 18))
    rows = []
    with (data_dir / "user_features_pure.csv").open(
        newline="", encoding="utf-8"
    ) as fh:
        for r in csv.DictReader(fh):
            rows.append(
                (
                    to_int(r["user_id"]),
                    r["user_active_degree"],
                    to_int(r["is_lowactive_period"]),
                    to_int(r["is_live_streamer"]),
                    to_int(r["is_video_author"]),
                    to_int(r["follow_user_num"]),
                    r["follow_user_num_range"],
                    to_int(r["fans_user_num"]),
                    r["fans_user_num_range"],
                    to_int(r["friend_user_num"]),
                    r["friend_user_num_range"],
                    to_int(r["register_days"]),
                    r["register_days_range"],
                    *[to_float(r[f"onehot_feat{i}"]) for i in range(18)],
                )
            )
    conn.executemany(
        f"INSERT INTO users ({user_cols}) VALUES ({placeholders})", rows
    )
    log(f"kuairand users: {len(rows):,} rows")

    # video statistical features (full column set)
    with (data_dir / "video_features_statistic_pure.csv").open(
        newline="", encoding="utf-8"
    ) as fh:
        reader = csv.reader(fh)
        stats_header = next(reader)
    stats_cols = stats_header
    stats_sql = ", ".join(
        f'"{c}" {"INTEGER PRIMARY KEY" if c == "video_id" else "REAL"}'
        for c in stats_cols
    )
    conn.execute(f'CREATE TABLE video_stats ({stats_sql})')
    rows = []
    with (data_dir / "video_features_statistic_pure.csv").open(
        newline="", encoding="utf-8"
    ) as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            rows.append(
                tuple(
                    to_int(r[c]) if c == "video_id" else to_float(r[c])
                    for c in stats_cols
                )
            )
    conn.executemany(
        f'INSERT INTO video_stats ({",".join(chr(34) + c + chr(34) for c in stats_cols)}) '
        f'VALUES ({",".join("?" * len(stats_cols))})',
        rows,
    )
    log(f"kuairand video_stats: {len(rows):,} rows")

    # interactions: 3 log files
    log_specs = [
        ("log_standard_4_08_to_4_21_pure.csv", "standard"),
        ("log_standard_4_22_to_5_08_pure.csv", "standard"),
        ("log_random_4_22_to_5_08_pure.csv", "random"),
    ]
    int_cols = (
        "user_id,video_id,date,hourmin,time_ms,is_click,is_like,is_follow,"
        "is_comment,is_forward,is_hate,long_view,play_time_ms,duration_ms,"
        "profile_stay_time,comment_stay_time,is_profile_enter,is_rand,tab,"
        "log_group,log_file"
    )
    int_placeholders = ",".join("?" * 21)
    n_int = 0
    for fn, group in log_specs:
        rows = []
        with (data_dir / fn).open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows.append(
                    (
                        to_int(r["user_id"]),
                        to_int(r["video_id"]),
                        to_int(r["date"]),
                        to_int(r["hourmin"]),
                        to_int(r["time_ms"]),
                        to_int(r["is_click"]),
                        to_int(r["is_like"]),
                        to_int(r["is_follow"]),
                        to_int(r["is_comment"]),
                        to_int(r["is_forward"]),
                        to_int(r["is_hate"]),
                        to_int(r["long_view"]),
                        to_int(r["play_time_ms"]),
                        to_int(r["duration_ms"]),
                        to_int(r["profile_stay_time"]),
                        to_int(r["comment_stay_time"]),
                        to_int(r["is_profile_enter"]),
                        to_int(r["is_rand"]),
                        to_int(r["tab"]),
                        group,
                        fn,
                    )
                )
                if len(rows) >= 50_000:
                    conn.executemany(
                        f"INSERT INTO interactions ({int_cols}) VALUES ({int_placeholders})",
                        rows,
                    )
                    n_int += len(rows)
                    rows.clear()
        if rows:
            conn.executemany(
                f"INSERT INTO interactions ({int_cols}) VALUES ({int_placeholders})",
                rows,
            )
            n_int += len(rows)
        log(f"kuairand interactions: {fn} cumulative={n_int:,}")

    conn.executescript(
        """
        CREATE INDEX idx_kr_videos_author ON videos(author_id);
        CREATE INDEX idx_kr_inter_user ON interactions(user_id);
        CREATE INDEX idx_kr_inter_video ON interactions(video_id);
        CREATE INDEX idx_kr_inter_date ON interactions(date);
        CREATE INDEX idx_kr_inter_group_date ON interactions(log_group, date);
        CREATE INDEX idx_kr_users_author ON users(is_video_author);
        """
    )
    finish(conn, db_path)
    return db_path


# --------------------------------------------------------------------------- #
# Netflix Tudum
# --------------------------------------------------------------------------- #
def build_netflix(db_path: Path = DATA / "netflix.sqlite") -> Path:
    paths = {k: download(*v, min_bytes=1000) for k, v in NETFLIX.items()}

    conn = fresh_db(db_path)
    conn.executescript(
        """
        CREATE TABLE global_weekly (
            week                         TEXT NOT NULL,
            category                     TEXT NOT NULL,
            weekly_rank                  INTEGER,
            show_title                   TEXT NOT NULL,
            season_title                 TEXT,
            weekly_hours_viewed          INTEGER,
            runtime                      REAL,
            weekly_views                 INTEGER,
            cumulative_weeks_in_top_10   INTEGER
        );
        CREATE TABLE countries_weekly (
            country_name                 TEXT,
            country_iso2                 TEXT,
            week                         TEXT NOT NULL,
            category                     TEXT,
            weekly_rank                  INTEGER,
            show_title                   TEXT NOT NULL,
            season_title                 TEXT,
            cumulative_weeks_in_top_10   INTEGER
        );
        CREATE TABLE most_popular (
            category                     TEXT,
            rank                         INTEGER,
            show_title                   TEXT NOT NULL,
            season_title                 TEXT,
            hours_viewed_first_91_days   INTEGER,
            runtime                      REAL,
            views_first_91_days          INTEGER
        );
        """
    )

    n = 0
    rows = []
    for r in open_tsv(paths["global"]):
        rows.append(
            (
                r.get("week"),
                r.get("category"),
                to_int(r.get("weekly_rank")),
                r.get("show_title"),
                r.get("season_title"),
                to_int(r.get("weekly_hours_viewed")),
                to_float(r.get("runtime")),
                to_int(r.get("weekly_views")),
                to_int(r.get("cumulative_weeks_in_top_10")),
            )
        )
    conn.executemany("INSERT INTO global_weekly VALUES (?,?,?,?,?,?,?,?,?)", rows)
    n += len(rows)
    log(f"netflix global_weekly: {n:,} rows")

    n = 0
    rows = []
    for r in open_tsv(paths["countries"]):
        rows.append(
            (
                r.get("country_name"),
                r.get("country_iso2"),
                r.get("week"),
                r.get("category"),
                to_int(r.get("weekly_rank")),
                r.get("show_title"),
                r.get("season_title"),
                to_int(r.get("cumulative_weeks_in_top_10")),
            )
        )
        if len(rows) >= 50_000:
            conn.executemany("INSERT INTO countries_weekly VALUES (?,?,?,?,?,?,?,?)", rows)
            n += len(rows)
            rows.clear()
    if rows:
        conn.executemany("INSERT INTO countries_weekly VALUES (?,?,?,?,?,?,?,?)", rows)
        n += len(rows)
    log(f"netflix countries_weekly: {n:,} rows")

    n = 0
    rows = []
    for r in open_tsv(paths["popular"]):
        rows.append(
            (
                r.get("category"),
                to_int(r.get("rank")),
                r.get("show_title"),
                r.get("season_title"),
                to_int(r.get("hours_viewed_first_91_days")),
                to_float(r.get("runtime")),
                to_int(r.get("views_first_91_days")),
            )
        )
    conn.executemany("INSERT INTO most_popular VALUES (?,?,?,?,?,?,?)", rows)
    n += len(rows)
    log(f"netflix most_popular: {n:,} rows")

    conn.executescript(
        """
        CREATE INDEX idx_gw_week   ON global_weekly(week);
        CREATE INDEX idx_gw_title  ON global_weekly(show_title, season_title);
        CREATE INDEX idx_gw_cat    ON global_weekly(category);
        CREATE INDEX idx_cw_cty_wk ON countries_weekly(country_iso2, week);
        CREATE INDEX idx_cw_title  ON countries_weekly(show_title, season_title);
        """
    )
    finish(conn, db_path)
    return db_path


# --------------------------------------------------------------------------- #
# Unsplash
# --------------------------------------------------------------------------- #
UNSPLASH_QUERIES = [
    "business",
    "nature",
    "technology",
    "people",
    "abstract",
    "architecture",
    "food",
    "travel",
]


def _unsplash_get(path: str, key: str, params: dict | None = None) -> dict:
    url = "https://api.unsplash.com" + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Client-ID {key}", "Accept-Version": "v1"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def build_unsplash(
    db_path: Path = DATA / "unsplash.sqlite",
    key: str | None = None,
    max_photos: int = 40,
    quantity: int = 30,
    sleep_s: float = 0.5,
) -> Path:
    key = key or os.environ.get("UNSPLASH_ACCESS_KEY")
    if not key:
        raise SystemExit(
            "UNSPLASH_ACCESS_KEY is not set. Get a free key at "
            "https://unsplash.com/developers and re-run:\n"
            "  UNSPLASH_ACCESS_KEY=... python scripts/fetch_data.py unsplash"
        )

    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        CREATE TABLE IF NOT EXISTS photos (
            id              TEXT PRIMARY KEY,
            created_at      TEXT,
            width           INTEGER,
            height          INTEGER,
            color           TEXT,
            description     TEXT,
            alt_description TEXT,
            user_username   TEXT,
            user_name       TEXT,
            likes           INTEGER,
            query           TEXT,
            fetched_at      TEXT,
            total_views     INTEGER,
            total_downloads INTEGER
        );
        CREATE TABLE IF NOT EXISTS photo_stats (
            photo_id  TEXT NOT NULL,
            date      TEXT NOT NULL,
            views     INTEGER,
            downloads INTEGER,
            PRIMARY KEY (photo_id, date)
        );
        CREATE TABLE IF NOT EXISTS users (
            username       TEXT PRIMARY KEY,
            name           TEXT,
            total_photos   INTEGER,
            followers      INTEGER,
            following      INTEGER,
            fetched_at     TEXT
        );
        """
    )

    # Migrate databases created before lifetime totals were stored.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(photos)")}
    if "total_views" not in cols:
        conn.execute("ALTER TABLE photos ADD COLUMN total_views INTEGER")
    if "total_downloads" not in cols:
        conn.execute("ALTER TABLE photos ADD COLUMN total_downloads INTEGER")

    fetched = 0
    seen: set[str] = set()
    nq = len(UNSPLASH_QUERIES)
    base, rem = divmod(max_photos, nq)
    for qi, query in enumerate(UNSPLASH_QUERIES):
        if fetched >= max_photos:
            break
        quota = base + (1 if qi < rem else 0)
        if quota <= 0:
            continue
        # Mix relevance (popular) and latest (fresh) so the sample spans ages.
        order_by = "latest" if qi % 2 else "relevant"
        got_query = 0
        page = 1
        while got_query < quota and fetched < max_photos and page <= 5:
            per_page = min(30, max(quota - got_query, 5))
            try:
                res = _unsplash_get(
                    "/search/photos",
                    key,
                    {
                        "query": query,
                        "per_page": per_page,
                        "page": page,
                        "order_by": order_by,
                    },
                )
            except urllib.error.HTTPError as e:
                log(f"search '{query}' p{page} failed: HTTP {e.code} {e.reason}")
                break
            results = res.get("results", [])
            if not results:
                break
            for photo in results:
                if fetched >= max_photos or got_query >= quota:
                    break
                pid = photo["id"]
                if pid in seen:
                    continue
                seen.add(pid)
                if conn.execute(
                    "SELECT 1 FROM photo_stats WHERE photo_id = ? LIMIT 1", (pid,)
                ).fetchone():
                    continue  # already fetched in an earlier run
                user = photo.get("user") or {}
                conn.execute(
                    """INSERT OR REPLACE INTO photos
                       (id, created_at, width, height, color, description,
                        alt_description, user_username, user_name, likes, query, fetched_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        pid,
                        photo.get("created_at"),
                        photo.get("width"),
                        photo.get("height"),
                        photo.get("color"),
                        photo.get("description"),
                        photo.get("alt_description"),
                        user.get("username"),
                        user.get("name"),
                        photo.get("likes"),
                        query,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                conn.execute(
                    """INSERT OR REPLACE INTO users
                       (username, name, total_photos, followers, following, fetched_at)
                       VALUES (?,?,?,?,?,?)""",
                    (
                        user.get("username"),
                        user.get("name"),
                        (user.get("total_photos") if isinstance(user, dict) else None),
                        None,
                        None,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                try:
                    stats = _unsplash_get(
                        f"/photos/{pid}/statistics",
                        key,
                        {"resolution": "days", "quantity": quantity},
                    )
                except urllib.error.HTTPError as e:
                    log(f"stats {pid} failed: HTTP {e.code} {e.reason}")
                    continue
                total_views = (stats.get("views") or {}).get("total")
                total_downloads = (stats.get("downloads") or {}).get("total")
                conn.execute(
                    "UPDATE photos SET total_views=?, total_downloads=? WHERE id=?",
                    (total_views, total_downloads, pid),
                )
                views = (stats.get("views") or {}).get("historical", {}).get("values", [])
                dl = (stats.get("downloads") or {}).get("historical", {}).get("values", [])
                by_date: dict[str, dict[str, int]] = {}
                for v in views:
                    by_date.setdefault(v["date"], {})["views"] = v["value"]
                for v in dl:
                    by_date.setdefault(v["date"], {})["downloads"] = v["value"]
                conn.executemany(
                    "INSERT OR REPLACE INTO photo_stats (photo_id, date, views, downloads) VALUES (?,?,?,?)",
                    [(pid, d, x.get("views"), x.get("downloads")) for d, x in by_date.items()],
                )
                fetched += 1
                got_query += 1
                log(
                    f"  [{fetched}/{max_photos}] {pid} ({query}/{order_by}) "
                    f"{len(by_date)} days, total views={total_views}, downloads={total_downloads}"
                )
                time.sleep(sleep_s)
            if len(results) < per_page:
                break
            page += 1

    conn.commit()
    conn.execute("PRAGMA optimize")
    conn.commit()
    conn.close()
    log(f"wrote {db_path} ({db_path.stat().st_size / 1e6:.1f} MB, {fetched} photos)")
    return db_path


def refresh_unsplash_totals(
    db_path: Path = DATA / "unsplash.sqlite",
    key: str | None = None,
    quantity: int = 30,
    sleep_s: float = 0.5,
) -> Path:
    """Backfill lifetime total_views/total_downloads for existing API photos."""
    key = key or os.environ.get("UNSPLASH_ACCESS_KEY")
    if not key:
        raise SystemExit(
            "UNSPLASH_ACCESS_KEY is not set. Put it in .env and re-run:\n"
            "  python scripts/fetch_data.py unsplash-refresh"
        )
    conn = sqlite3.connect(db_path)
    ids = [
        r[0]
        for r in conn.execute(
            "SELECT id FROM photos WHERE total_views IS NULL OR total_downloads IS NULL ORDER BY id"
        )
    ]
    if not ids:
        log("unsplash: all photos already have lifetime totals")
        conn.close()
        return db_path
    log(f"unsplash: refreshing lifetime totals for {len(ids)} photos")
    ok = 0
    for i, pid in enumerate(ids, 1):
        try:
            stats = _unsplash_get(
                f"/photos/{pid}/statistics",
                key,
                {"resolution": "days", "quantity": quantity},
            )
        except urllib.error.HTTPError as e:
            log(f"stats {pid} failed: HTTP {e.code} {e.reason}")
            if e.code in (403, 429):
                log("rate limit hit; stopping (rerun in the next hourly window)")
                break
            continue
        total_views = (stats.get("views") or {}).get("total")
        total_downloads = (stats.get("downloads") or {}).get("total")
        conn.execute(
            "UPDATE photos SET total_views=?, total_downloads=? WHERE id=?",
            (total_views, total_downloads, pid),
        )
        conn.commit()
        ok += 1
        log(f"  [{i}/{len(ids)}] {pid}: views={total_views}, downloads={total_downloads}")
        time.sleep(sleep_s)
    conn.execute("PRAGMA optimize")
    conn.commit()
    conn.close()
    log(f"unsplash: refreshed {ok}/{len(ids)} photos in {db_path}")
    return db_path


# --------------------------------------------------------------------------- #
# Unsplash Lite dataset (free snapshot, no API key)
# --------------------------------------------------------------------------- #
UNSPLASH_LITE_URL = "https://unsplash.com/data/lite/latest"
UNSPLASH_LITE_ZIP = RAW / "unsplash_lite.zip"


def _bool_tf(x) -> int | None:
    if x is None:
        return None
    x = x.strip().lower()
    if x in ("t", "true", "1"):
        return 1
    if x in ("f", "false", "0"):
        return 0
    return None


def _zip_tsv(zf: zipfile.ZipFile, member: str):
    """Yield (column-index, row) pairs for a TSV member inside a zip."""
    with zf.open(member) as raw:
        text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
        reader = csv.reader(text, delimiter="\t")
        header = next(reader)
        idx = {name: i for i, name in enumerate(header)}
        for row in reader:
            if row:
                yield idx, row


def _cell(row: list[str], idx: dict[str, int], name: str):
    i = idx.get(name)
    if i is None or i >= len(row):
        return None
    return row[i]


def build_unsplash_lite(db_path: Path = DATA / "unsplash_lite.sqlite") -> Path:
    zip_path = download(UNSPLASH_LITE_URL, UNSPLASH_LITE_ZIP, min_bytes=100_000_000)
    conn = fresh_db(db_path)
    conn.executescript(
        """
        CREATE TABLE photos (
            photo_id                     TEXT PRIMARY KEY,
            photo_url                    TEXT,
            photo_image_url              TEXT,
            photo_submitted_at           TEXT,
            photo_featured               INTEGER,
            photo_width                  INTEGER,
            photo_height                 INTEGER,
            photo_aspect_ratio           REAL,
            photo_description            TEXT,
            photographer_username        TEXT,
            photographer_first_name      TEXT,
            photographer_last_name       TEXT,
            exif_camera_make             TEXT,
            exif_camera_model            TEXT,
            exif_iso                     REAL,
            exif_aperture_value          REAL,
            exif_focal_length            REAL,
            exif_exposure_time           TEXT,
            photo_location_name          TEXT,
            photo_location_latitude      REAL,
            photo_location_longitude     REAL,
            photo_location_country       TEXT,
            photo_location_city          TEXT,
            stats_views                  INTEGER,
            stats_downloads              INTEGER,
            ai_description               TEXT,
            ai_primary_landmark_name     TEXT,
            ai_primary_landmark_latitude REAL,
            ai_primary_landmark_longitude REAL,
            ai_primary_landmark_confidence REAL,
            blur_hash                    TEXT
        );
        CREATE TABLE keywords (
            photo_id                 TEXT NOT NULL,
            keyword                  TEXT NOT NULL,
            ai_service_1_confidence  REAL,
            ai_service_2_confidence  REAL,
            suggested_by_user        INTEGER,
            user_suggestion_source   TEXT,
            suggested_by_ai_service_3 INTEGER,
            confirmed_by_ai_service_3 INTEGER,
            PRIMARY KEY (photo_id, keyword)
        );
        CREATE TABLE collections (
            photo_id            TEXT NOT NULL,
            collection_id       TEXT NOT NULL,
            collection_title    TEXT,
            photo_collected_at  TEXT,
            collection_type     TEXT,
            PRIMARY KEY (photo_id, collection_id)
        );
        CREATE TABLE conversions (
            converted_at              TEXT NOT NULL,
            conversion_type           TEXT,
            keyword                   TEXT,
            photo_id                  TEXT NOT NULL,
            anonymous_user_id         TEXT,
            conversion_country        TEXT,
            device_type               TEXT,
            search_orientation_filter TEXT,
            search_ordering           TEXT
        );
        CREATE TABLE colors (
            photo_id  TEXT NOT NULL,
            hex       TEXT NOT NULL,
            red       INTEGER,
            green     INTEGER,
            blue      INTEGER,
            keyword   TEXT,
            coverage  REAL,
            score     REAL,
            PRIMARY KEY (photo_id, hex)
        );
        """
    )

    with zipfile.ZipFile(zip_path) as zf:
        # photos -------------------------------------------------------------
        n = 0
        rows = []
        for idx, row in _zip_tsv(zf, "photos.tsv000"):
            rows.append(
                (
                    _cell(row, idx, "photo_id"),
                    _cell(row, idx, "photo_url"),
                    _cell(row, idx, "photo_image_url"),
                    _cell(row, idx, "photo_submitted_at"),
                    _bool_tf(_cell(row, idx, "photo_featured")),
                    to_int(_cell(row, idx, "photo_width")),
                    to_int(_cell(row, idx, "photo_height")),
                    to_float(_cell(row, idx, "photo_aspect_ratio")),
                    _cell(row, idx, "photo_description"),
                    _cell(row, idx, "photographer_username"),
                    _cell(row, idx, "photographer_first_name"),
                    _cell(row, idx, "photographer_last_name"),
                    _cell(row, idx, "exif_camera_make"),
                    _cell(row, idx, "exif_camera_model"),
                    to_float(_cell(row, idx, "exif_iso")),
                    to_float(_cell(row, idx, "exif_aperture_value")),
                    to_float(_cell(row, idx, "exif_focal_length")),
                    _cell(row, idx, "exif_exposure_time"),
                    _cell(row, idx, "photo_location_name"),
                    to_float(_cell(row, idx, "photo_location_latitude")),
                    to_float(_cell(row, idx, "photo_location_longitude")),
                    _cell(row, idx, "photo_location_country"),
                    _cell(row, idx, "photo_location_city"),
                    to_int(_cell(row, idx, "stats_views")),
                    to_int(_cell(row, idx, "stats_downloads")),
                    _cell(row, idx, "ai_description"),
                    _cell(row, idx, "ai_primary_landmark_name"),
                    to_float(_cell(row, idx, "ai_primary_landmark_latitude")),
                    to_float(_cell(row, idx, "ai_primary_landmark_longitude")),
                    to_float(_cell(row, idx, "ai_primary_landmark_confidence")),
                    _cell(row, idx, "blur_hash"),
                )
            )
            if len(rows) >= 5000:
                conn.executemany(
                    f"INSERT OR REPLACE INTO photos VALUES ({','.join('?' * 31)})", rows
                )
                n += len(rows)
                rows.clear()
        if rows:
            conn.executemany(
                f"INSERT OR REPLACE INTO photos VALUES ({','.join('?' * 31)})", rows
            )
            n += len(rows)
        log(f"unsplash_lite photos: {n:,} rows")

        # keywords -----------------------------------------------------------
        n = 0
        rows = []
        for idx, row in _zip_tsv(zf, "keywords.tsv000"):
            rows.append(
                (
                    _cell(row, idx, "photo_id"),
                    _cell(row, idx, "keyword"),
                    to_float(_cell(row, idx, "ai_service_1_confidence")),
                    to_float(_cell(row, idx, "ai_service_2_confidence")),
                    _bool_tf(_cell(row, idx, "suggested_by_user")),
                    _cell(row, idx, "user_suggestion_source"),
                    _bool_tf(_cell(row, idx, "suggested_by_ai_service_3")),
                    _bool_tf(_cell(row, idx, "confirmed_by_ai_service_3")),
                )
            )
            if len(rows) >= 50_000:
                conn.executemany(
                    "INSERT OR REPLACE INTO keywords VALUES (?,?,?,?,?,?,?,?)", rows
                )
                n += len(rows)
                rows.clear()
        if rows:
            conn.executemany(
                "INSERT OR REPLACE INTO keywords VALUES (?,?,?,?,?,?,?,?)", rows
            )
            n += len(rows)
        log(f"unsplash_lite keywords: {n:,} rows")

        # collections --------------------------------------------------------
        n = 0
        rows = []
        for idx, row in _zip_tsv(zf, "collections.tsv000"):
            rows.append(
                (
                    _cell(row, idx, "photo_id"),
                    _cell(row, idx, "collection_id"),
                    _cell(row, idx, "collection_title"),
                    _cell(row, idx, "photo_collected_at"),
                    _cell(row, idx, "collection_type"),
                )
            )
            if len(rows) >= 50_000:
                conn.executemany(
                    "INSERT OR REPLACE INTO collections VALUES (?,?,?,?,?)", rows
                )
                n += len(rows)
                rows.clear()
        if rows:
            conn.executemany(
                "INSERT OR REPLACE INTO collections VALUES (?,?,?,?,?)", rows
            )
            n += len(rows)
        log(f"unsplash_lite collections: {n:,} rows")

        # conversions --------------------------------------------------------
        n = 0
        rows = []
        for idx, row in _zip_tsv(zf, "conversions.tsv000"):
            rows.append(
                (
                    _cell(row, idx, "converted_at"),
                    _cell(row, idx, "conversion_type"),
                    _cell(row, idx, "keyword"),
                    _cell(row, idx, "photo_id"),
                    _cell(row, idx, "anonymous_user_id"),
                    _cell(row, idx, "conversion_country"),
                    _cell(row, idx, "device_type"),
                    _cell(row, idx, "search_orientation_filter"),
                    _cell(row, idx, "search_ordering"),
                )
            )
            if len(rows) >= 50_000:
                conn.executemany(
                    "INSERT INTO conversions VALUES (?,?,?,?,?,?,?,?,?)", rows
                )
                n += len(rows)
                rows.clear()
                if n % 1_000_000 < 50_000:
                    log(f"  conversions: {n:,} rows")
        if rows:
            conn.executemany(
                "INSERT INTO conversions VALUES (?,?,?,?,?,?,?,?,?)", rows
            )
            n += len(rows)
        log(f"unsplash_lite conversions: {n:,} rows")

        # colors -------------------------------------------------------------
        n = 0
        rows = []
        for idx, row in _zip_tsv(zf, "colors.tsv000"):
            rows.append(
                (
                    _cell(row, idx, "photo_id"),
                    _cell(row, idx, "hex"),
                    to_int(_cell(row, idx, "red")),
                    to_int(_cell(row, idx, "green")),
                    to_int(_cell(row, idx, "blue")),
                    _cell(row, idx, "keyword"),
                    to_float(_cell(row, idx, "coverage")),
                    to_float(_cell(row, idx, "score")),
                )
            )
            if len(rows) >= 50_000:
                conn.executemany(
                    "INSERT OR REPLACE INTO colors VALUES (?,?,?,?,?,?,?,?)", rows
                )
                n += len(rows)
                rows.clear()
        if rows:
            conn.executemany(
                "INSERT OR REPLACE INTO colors VALUES (?,?,?,?,?,?,?,?)", rows
            )
            n += len(rows)
        log(f"unsplash_lite colors: {n:,} rows")

    log("unsplash_lite: building indexes ...")
    conn.executescript(
        """
        CREATE INDEX idx_ul_photos_submitted ON photos(photo_submitted_at);
        CREATE INDEX idx_ul_photos_user      ON photos(photographer_username);
        CREATE INDEX idx_ul_photos_views     ON photos(stats_views);
        CREATE INDEX idx_ul_keywords_keyword ON keywords(keyword);
        CREATE INDEX idx_ul_collections_coll ON collections(collection_id);
        CREATE INDEX idx_ul_conv_photo_dt    ON conversions(photo_id, converted_at);
        CREATE INDEX idx_ul_conv_dt          ON conversions(converted_at);
        CREATE INDEX idx_ul_conv_keyword     ON conversions(keyword);
        CREATE INDEX idx_ul_conv_country     ON conversions(conversion_country);
        """
    )
    finish(conn, db_path)
    return db_path


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "target",
        choices=[
            "all",
            "kuairand",
            "netflix",
            "unsplash",
            "unsplash-refresh",
            "unsplash-lite",
        ],
        nargs="?",
        default="all",
    )
    ap.add_argument("--max-photos", type=int, default=40)
    ap.add_argument("--quantity", type=int, default=30)
    args = ap.parse_args()

    load_dotenv()
    DATA.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

    if args.target in ("all", "kuairand"):
        build_kuairand()
    if args.target in ("all", "netflix"):
        build_netflix()
    if args.target in ("all", "unsplash"):
        build_unsplash(max_photos=args.max_photos, quantity=args.quantity)
    if args.target == "unsplash-refresh":
        refresh_unsplash_totals(quantity=args.quantity)
    if args.target in ("all", "unsplash-lite"):
        build_unsplash_lite()


if __name__ == "__main__":
    main()
