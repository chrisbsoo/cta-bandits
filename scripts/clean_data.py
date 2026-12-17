#!/usr/bin/env python3
"""Clean the four raw CTA-bandits data sources into ``data/ready.sqlite``.

The raw SQLite databases (built by ``scripts/fetch_data.py``) are read-only
inputs.  This pipeline validates / de-duplicates / normalises them and writes
one documented, analysis-ready database plus a quality report.

Ready schema (full documentation in ``data/README.md``)
-------------------------------------------------------
- ``meta``                 schema/build metadata and reward configuration
- ``cleaning_log``         counts of every validation/filter/flag step
- ``instances``            cohort definitions (shared alpha,beta per instance)
- ``arms``                  one row per analysable creator / title / photo
- ``panel``                 unified arm-time panel (reward rate, n, t, age)
- ``validation_checks``    pass/fail validation results
- source-specific clean metadata / support tables

Usage
-----
    python3 scripts/clean_data.py                 # rebuild ready.sqlite
    python3 scripts/clean_data.py --validate-only # re-run checks/report
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cta_data.rewards import (  # noqa: E402
    click_rate,
    completion_rate,
    compute_reward,
    peak_normalized_rate,
)

DATA = REPO / "data"
RAW = {
    "kuairand": DATA / "kuairand.sqlite",
    "netflix": DATA / "netflix.sqlite",
    "unsplash": DATA / "unsplash.sqlite",
    "unsplash_lite": DATA / "unsplash_lite.sqlite",
}
READY = DATA / "ready.sqlite"
REPORT = DATA / "quality_report.md"
SCHEMA_VERSION = "1.0"

KUAIRAND_START = date(2022, 4, 9)
NETFLIX_START = date(2021, 7, 4)
LITE_START = date(2025, 1, 1)
API_SMOOTHING = 10.0


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_date(s) -> date | None:
    if not s:
        return None
    try:
        return date.fromisoformat(str(s)[:10])
    except ValueError:
        return None


def nearest_monday(d: date) -> date:
    wd = d.weekday()  # Mon=0 ... Sun=6
    if wd <= 3:
        return d - timedelta(days=wd)
    return d + timedelta(days=7 - wd)


def slug(s: str) -> str:
    out = []
    prev_dash = False
    for ch in (s or "").strip().lower():
        if ch.isalnum():
            out.append(ch)
            prev_dash = False
        elif not prev_dash:
            out.append("-")
            prev_dash = True
    return "".join(out).strip("-") or "unknown"


def jdump(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False)


def add_log(conn, source, step, metric, value=None, detail=None) -> None:
    conn.execute(
        "INSERT INTO cleaning_log(source, step, metric, value, detail) VALUES (?,?,?,?,?)",
        (source, step, metric, value, detail),
    )


def fresh_ready(path: Path) -> sqlite3.Connection:
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;
        PRAGMA cache_size = -400000;
        """
    )
    conn.executescript(
        """
        CREATE TABLE meta (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE cleaning_log (
            source TEXT NOT NULL,
            step   TEXT NOT NULL,
            metric TEXT NOT NULL,
            value  REAL,
            detail TEXT
        );
        CREATE TABLE instances (
            instance_id     TEXT PRIMARY KEY,
            source          TEXT NOT NULL,
            platform        TEXT NOT NULL,
            level           TEXT NOT NULL,
            region_expected TEXT NOT NULL,
            cohort          TEXT,
            time_unit       TEXT NOT NULL,
            grid_start      TEXT,
            grid_end        TEXT,
            reward_kind     TEXT,
            notes           TEXT
        );
        CREATE TABLE arms (
            arm_key             INTEGER PRIMARY KEY,
            source              TEXT NOT NULL,
            arm_id              TEXT NOT NULL,
            instance_id         TEXT NOT NULL,
            age_offset          REAL,
            age_offset_is_proxy INTEGER NOT NULL DEFAULT 0,
            left_censored       INTEGER NOT NULL DEFAULT 0,
            n_obs               INTEGER NOT NULL DEFAULT 0,
            lifetime_reward     REAL,
            flags               TEXT,
            UNIQUE(source, arm_id)
        );
        CREATE TABLE panel (
            arm_key     INTEGER NOT NULL,
            t           INTEGER NOT NULL,
            t_global    INTEGER NOT NULL,
            date        TEXT NOT NULL,
            age         REAL,
            n_cum       REAL,
            exposure    REAL,
            events      REAL,
            reward      REAL,
            flags       TEXT
        );
        CREATE TABLE validation_checks (
            check_name TEXT PRIMARY KEY,
            status     TEXT NOT NULL,
            detail     TEXT
        );
        """
    )
    return conn


PANEL_INSERT = (
    "INSERT INTO panel(arm_key, t, t_global, date, age, n_cum, exposure, "
    "events, reward, flags) VALUES (?,?,?,?,?,?,?,?,?,?)"
)
ARM_INSERT = (
    "INSERT INTO arms(arm_key, source, arm_id, instance_id, age_offset, "
    "age_offset_is_proxy, left_censored, n_obs, lifetime_reward, flags) "
    "VALUES (?,?,?,?,?,?,?,?,?,?)"
)


def flush_panel(conn, rows) -> None:
    if rows:
        conn.executemany(PANEL_INSERT, rows)
        rows.clear()


# --------------------------------------------------------------------------- #
# KuaiRand-Pure (Kuaishou short-video recommender, author/day)
# --------------------------------------------------------------------------- #
def kuairand_arm_id(author_id: int, group: str) -> str:
    """Stable arm identifier for one author within a KuaiRand log group."""
    return f"{author_id}::{group}"


def copy_table(dst: sqlite3.Connection, src: sqlite3.Connection, src_table: str, dst_table: str) -> int:
    """Copy a full raw table into ready.sqlite as a support table."""
    cols = src.execute(f"PRAGMA table_info({src_table})").fetchall()
    if not cols:
        raise RuntimeError(f"missing raw table {src_table}")
    col_defs = ", ".join(
        f'"{name}" {typ or "TEXT"}' for _cid, name, typ, _notnull, _dflt, _pk in cols
    )
    dst.execute(f'CREATE TABLE "{dst_table}" ({col_defs})')
    placeholders = ",".join("?" * len(cols))
    cur = src.execute(f'SELECT * FROM "{src_table}"')
    n = 0
    while True:
        batch = cur.fetchmany(10_000)
        if not batch:
            break
        dst.executemany(
            f'INSERT INTO "{dst_table}" VALUES ({placeholders})', batch
        )
        n += len(batch)
    return n


def clean_kuairand(dst: sqlite3.Connection, next_key: int) -> int:
    src_path = RAW["kuairand"]
    src = sqlite3.connect(src_path)
    log(f"kuairand: reading {src_path.name}")

    # Full support tables (raw metadata/features retained; raw interaction log
    # remains in data/kuairand.sqlite, aggregated here to author-day panel).
    n_videos = copy_table(dst, src, "videos", "kuairand_videos")
    n_users = copy_table(dst, src, "users", "kuairand_users")
    n_video_stats = copy_table(dst, src, "video_stats", "kuairand_video_stats")
    add_log(dst, "kuairand", "videos", "rows_raw", n_videos)
    add_log(dst, "kuairand", "videos", "rows_clean", n_videos)
    add_log(dst, "kuairand", "users", "rows_raw", n_users)
    add_log(dst, "kuairand", "users", "rows_clean", n_users)
    add_log(dst, "kuairand", "video_stats", "rows_raw", n_video_stats)
    add_log(dst, "kuairand", "video_stats", "rows_clean", n_video_stats)

    # Author metadata and earliest uploaded video date (age-offset proxy).
    author_videos: dict[int, int] = defaultdict(int)
    author_min_upload: dict[int, date] = {}
    for _vid, author_id, upload_dt in src.execute(
        "SELECT video_id, author_id, upload_dt FROM videos"
    ):
        if author_id is None:
            continue
        author_videos[author_id] += 1
        d = parse_date(upload_dt)
        if d is not None:
            prev = author_min_upload.get(author_id)
            if prev is None or d < prev:
                author_min_upload[author_id] = d

    # Aggregated author-day rows.  Standard and random logs are separate
    # policy cohorts; both use click rate (clicks / log impressions) reward.
    cursor = src.execute(
        """
        SELECT i.log_group,
               v.author_id,
               i.date,
               COUNT(*) AS exposure,
               SUM(i.is_click) AS clicks
        FROM interactions i
        JOIN videos v ON v.video_id = i.video_id
        GROUP BY i.log_group, v.author_id, i.date
        ORDER BY i.log_group, v.author_id, i.date
        """
    )

    arms_rows: list[tuple] = []
    panel_buf: list[tuple] = []
    arm_key_by_group_author: dict[tuple[str, int], int] = {}
    author_impressions = defaultdict(int)
    rows_raw_interactions = 0
    rows_standard = rows_random = 0

    # Stream author-day aggregates and finalize one arm per (group, author).
    cur_group = None
    cur_author = None
    arm_key = None
    first_date = None
    age_offset = 0.0
    n_obs = 0
    cum_exposure = 0.0
    total_exposure = 0.0
    total_clicks = 0.0
    group_panel_rows: Counter[str] = Counter()
    group_arms: Counter[str] = Counter()

    def finalize_arm() -> None:
        nonlocal cur_group, cur_author, arm_key, first_date
        nonlocal age_offset, n_obs, cum_exposure, total_exposure, total_clicks
        if cur_author is None:
            return
        arms_rows.append(
            (
                arm_key,
                "kuairand",
                kuairand_arm_id(cur_author, cur_group),
                f"kuairand:{cur_group}",
                age_offset,
                1,  # age_offset_is_proxy: earliest uploaded video date proxy
                1,  # left_censored: observation window starts mid-life
                n_obs,
                (total_clicks / total_exposure) if total_exposure > 0 else None,
                None,
            )
        )
        group_arms[cur_group] += 1
        arm_key_by_group_author[(cur_group, cur_author)] = arm_key

    for group, author_id, date_int, exposure, clicks in cursor:
        rows_raw_interactions += int(exposure)
        if group == "standard":
            rows_standard += int(exposure)
        elif group == "random":
            rows_random += int(exposure)
        if group != cur_group or author_id != cur_author:
            finalize_arm()
            cur_group = group
            cur_author = author_id
            arm_key = next_key
            next_key += 1
            first_date = date.fromisoformat(
                f"{date_int // 10000:04d}-{(date_int // 100) % 100:02d}-{date_int % 100:02d}"
            )
            min_upload = author_min_upload.get(author_id)
            age_offset = (
                float(max(0, (first_date - min_upload).days))
                if min_upload is not None
                else 0.0
            )
            n_obs = 0
            cum_exposure = 0.0
            total_exposure = 0.0
            total_clicks = 0.0

        d = date.fromisoformat(
            f"{date_int // 10000:04d}-{(date_int // 100) % 100:02d}-{date_int % 100:02d}"
        )
        t = (d - first_date).days
        t_global = (d - KUAIRAND_START).days
        age = t + age_offset
        exp = float(exposure)
        ev = float(clicks or 0)
        cum_exposure += exp
        reward = click_rate(exp, ev, smoothing=0.0, cap=1.0)
        panel_buf.append(
            (
                arm_key,
                t,
                t_global,
                d.isoformat(),
                age,
                cum_exposure,
                exp,
                ev,
                reward,
                None,
            )
        )
        n_obs += 1
        total_exposure += exp
        total_clicks += ev
        group_panel_rows[group] += 1
        author_impressions[(group, author_id)] += int(exposure)
        if len(panel_buf) >= 50_000:
            flush_panel(dst, panel_buf)
    finalize_arm()
    flush_panel(dst, panel_buf)
    dst.executemany(ARM_INSERT, arms_rows)

    # Author support table with both policy arm keys.
    dst.execute(
        """
        CREATE TABLE kuairand_authors (
            author_id INTEGER PRIMARY KEY,
            n_videos INTEGER NOT NULL,
            first_upload_dt TEXT,
            standard_impressions INTEGER,
            random_impressions INTEGER,
            arm_key_standard INTEGER,
            arm_key_random INTEGER
        )
        """
    )
    all_authors = sorted(set(author_videos) | {a for (_g, a) in arm_key_by_group_author})
    dst.executemany(
        "INSERT INTO kuairand_authors VALUES (?,?,?,?,?,?,?)",
        [
            (
                a,
                author_videos.get(a, 0),
                author_min_upload[a].isoformat() if a in author_min_upload else None,
                author_impressions.get(("standard", a)),
                author_impressions.get(("random", a)),
                arm_key_by_group_author.get(("standard", a)),
                arm_key_by_group_author.get(("random", a)),
            )
            for a in all_authors
        ],
    )
    add_log(dst, "kuairand", "authors", "rows_clean", len(all_authors))
    add_log(dst, "kuairand", "interactions", "rows_raw", rows_raw_interactions)
    add_log(dst, "kuairand", "interactions", "rows_standard", rows_standard)
    add_log(dst, "kuairand", "interactions", "rows_random", rows_random)
    orphan_rows = src.execute(
        "SELECT COUNT(*) FROM interactions i LEFT JOIN videos v "
        "ON v.video_id=i.video_id WHERE v.video_id IS NULL"
    ).fetchone()[0]
    add_log(dst, "kuairand", "interactions", "orphan_video_rows", orphan_rows)
    add_log(dst, "kuairand", "arms", "n_arms", len(arms_rows))
    add_log(dst, "kuairand", "arms", "standard_arms", group_arms["standard"])
    add_log(dst, "kuairand", "arms", "random_arms", group_arms["random"])
    add_log(dst, "kuairand", "arms", "left_censored_all", len(arms_rows))
    add_log(dst, "kuairand", "arms", "age_offset_proxy_all", len(arms_rows))
    add_log(
        dst, "kuairand", "panel", "rows",
        group_panel_rows["standard"] + group_panel_rows["random"],
    )
    add_log(dst, "kuairand", "panel", "standard_rows", group_panel_rows["standard"])
    add_log(dst, "kuairand", "panel", "random_rows", group_panel_rows["random"])
    add_log(
        dst, "kuairand", "reward", "reward_kind", None,
        "click_rate_per_impression (is_click / log interactions); raw ratio events/exposure",
    )
    dst.commit()
    log(
        f"kuairand done: {len(arms_rows):,} arms, "
        f"{group_panel_rows['standard'] + group_panel_rows['random']:,} panel rows, "
        f"{len(all_authors):,} authors"
    )
    src.close()
    return next_key


# --------------------------------------------------------------------------- #
# Netflix Tudum (Top 10 global weekly + auxiliary tables)
# --------------------------------------------------------------------------- #
def netflix_arm_id(show: str, season: str | None, category: str | None) -> str:
    sn = (season or "N/A").strip() or "N/A"
    cat = (category or "unknown").strip() or "unknown"
    # Category is part of the identity: a handful of different works share a
    # title/season in both the English and Non-English film categories.
    return f"{show} :: {sn} :: {cat}"


def clean_netflix(dst: sqlite3.Connection, next_key: int) -> int:
    src_path = RAW["netflix"]
    src = sqlite3.connect(src_path)
    log(f"netflix: reading {src_path.name}")

    rows = src.execute(
        "SELECT week, category, weekly_rank, show_title, season_title, "
        "weekly_hours_viewed, runtime, weekly_views, cumulative_weeks_in_top_10 "
        "FROM global_weekly"
    ).fetchall()
    min_week = min(parse_date(r[0]) for r in rows if parse_date(r[0]))
    title_cats: dict[tuple[str, str], set[str]] = defaultdict(set)
    arm_parts: dict[str, tuple[str, str, str]] = {}
    first_seen: dict[str, date] = {}
    parsed = []
    missing_metrics = bad_weeks = 0
    for r in rows:
        week = parse_date(r[0])
        if week is None:
            bad_weeks += 1
            continue
        week_s, category, rank, show, season, hours, runtime, views, cum_wks = r
        show = (show or "").strip()
        season_norm = (season or "N/A").strip() or "N/A"
        cat_norm = (category or "unknown").strip() or "unknown"
        aid = netflix_arm_id(show, season_norm, cat_norm)
        title_cats[(show, season_norm)].add(cat_norm)
        arm_parts[aid] = (show, season_norm, cat_norm)
        if aid not in first_seen or week < first_seen[aid]:
            first_seen[aid] = week
        has_metrics = views is not None and views > 0
        if not has_metrics:
            missing_metrics += 1
        parsed.append(
            {
                "week": week,
                "week_s": week.isoformat(),
                "week_idx": (week - min_week).days // 7,
                "category": cat_norm,
                "rank": rank,
                "show": show,
                "season": season_norm,
                "aid": aid,
                "hours": hours,
                "runtime": runtime,
                "views": views,
                "cum_wks": cum_wks,
                "has_metrics": has_metrics,
            }
        )

    arm_info = {}
    for aid, (show, season, cat) in arm_parts.items():
        arm_info[aid] = {
            "show": show,
            "season": season,
            "category": cat,
            "title_collision": 1 if len(title_cats[(show, season)]) > 1 else 0,
        }
    n_collision_arms = sum(v["title_collision"] for v in arm_info.values())
    rows_per_arm = Counter(r["aid"] for r in parsed)

    valid_by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in parsed:
        if r["has_metrics"]:
            valid_by_arm[r["aid"]].append(r)
    for lst in valid_by_arm.values():
        lst.sort(key=lambda x: x["week"])

    active_arms = sorted(
        valid_by_arm.keys(),
        key=lambda aid: (slug(arm_info[aid]["category"]), aid),
    )
    arm_key_by_id: dict[str, int] = {}
    for aid in active_arms:
        arm_key_by_id[aid] = next_key
        next_key += 1

    first_valid = {aid: lst[0]["week"] for aid, lst in valid_by_arm.items()}
    max_views = {
        aid: max(r["views"] for r in lst) for aid, lst in valid_by_arm.items()
    }
    cum_at_first = {
        aid: lst[0]["cum_wks"] if lst[0]["cum_wks"] is not None else 1
        for aid, lst in valid_by_arm.items()
    }

    arms_rows = []
    panel_rows = []
    titles_rows = []
    all_arm_ids = sorted(arm_parts.keys())
    for aid in all_arm_ids:
        lst = valid_by_arm.get(aid)
        info = arm_info[aid]
        show, season, category = info["show"], info["season"], info["category"]
        fs = first_seen[aid]
        collision = info["title_collision"]
        if not lst:
            titles_rows.append(
                (
                    aid, None, show, season, category, collision,
                    rows_per_arm[aid], fs.isoformat(),
                )
            )
            continue
        arm_key = arm_key_by_id[aid]
        fv = first_valid[aid]
        left_cens = 1 if fs < fv else 0
        age_off = max(float(cum_at_first[aid]) - 1.0, 0.0)
        peak_vals = []
        arm_flags = []
        if age_off > 0:
            arm_flags.append("age_offset_proxy_from_top10_weeks")
        if collision:
            arm_flags.append("title_collision")
        if left_cens:
            arm_flags.append("left_censored")
        runtime_zero_weeks = sum(1 for r in lst if not r["runtime"] or r["runtime"] <= 0)
        if runtime_zero_weeks:
            arm_flags.append("runtime_missing_weeks")
        # build panel rows and accumulate mean peak-normalized reward
        cum_views = 0.0
        for r in lst:
            cum_views += float(r["views"])
            t = (r["week"] - fv).days // 7
            age = t + age_off
            peak = peak_normalized_rate(r["views"], max_views[aid], cap=1.0)
            peak_vals.append(peak)
            rt = r["runtime"]
            fl = []
            if rt is None or rt <= 0:
                fl.append("runtime_zero")
            panel_rows.append(
                (
                    arm_key,
                    t,
                    r["week_idx"],
                    r["week_s"],
                    age,
                    cum_views,
                    float(r["views"]),
                    float(r["hours"] or 0),
                    peak,
                    ",".join(fl) if fl else None,
                )
            )
        arms_rows.append(
            (
                arm_key,
                "netflix",
                aid,
                f"netflix:{slug(category)}",
                age_off,
                1,
                left_cens,
                len(lst),
                (sum(peak_vals) / len(peak_vals)) if peak_vals else None,
                ",".join(arm_flags) if arm_flags else None,
            )
        )
        titles_rows.append(
            (
                aid, arm_key, show, season, category, collision,
                rows_per_arm[aid], fs.isoformat(),
            )
        )

    dst.executemany(ARM_INSERT, arms_rows)
    dst.executemany(PANEL_INSERT, panel_rows)

    dst.execute(
        """
        CREATE TABLE netflix_weekly (
            week TEXT NOT NULL,
            week_idx INTEGER NOT NULL,
            category TEXT,
            weekly_rank INTEGER,
            arm_id TEXT NOT NULL,
            arm_key INTEGER,
            weekly_hours_viewed INTEGER,
            runtime REAL,
            weekly_views INTEGER,
            cumulative_weeks_in_top_10 INTEGER,
            completion_rate REAL,
            flags TEXT
        )
        """
    )
    weekly_rows = []
    for r in parsed:
        aid = r["aid"]
        arm_key = arm_key_by_id.get(aid)
        rt = r["runtime"]
        comp = (
            completion_rate(r["views"], r["hours"], rt)
            if r["has_metrics"] and rt is not None and rt > 0
            else None
        )
        fl = []
        if not r["has_metrics"]:
            fl.append("missing_metrics")
        if r["has_metrics"] and (rt is None or rt <= 0):
            fl.append("runtime_zero")
        if arm_info[aid]["title_collision"]:
            fl.append("title_collision")
        weekly_rows.append(
            (
                r["week_s"], r["week_idx"], r["category"], r["rank"],
                aid, arm_key, r["hours"], rt,
                r["views"], r["cum_wks"], comp,
                ",".join(fl) if fl else None,
            )
        )
    dst.executemany(
        "INSERT INTO netflix_weekly VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        weekly_rows,
    )
    dst.execute(
        """
        CREATE TABLE netflix_titles (
            arm_id TEXT PRIMARY KEY,
            arm_key INTEGER,
            show_title TEXT NOT NULL,
            season_title TEXT,
            category TEXT,
            title_collision INTEGER,
            n_rows INTEGER,
            first_seen_week TEXT
        )
        """
    )
    dst.executemany(
        "INSERT INTO netflix_titles VALUES (?,?,?,?,?,?,?,?)",
        titles_rows,
    )

    # most_popular (40 rows)
    pop_rows = src.execute(
        "SELECT category, rank, show_title, season_title, "
        "hours_viewed_first_91_days, runtime, views_first_91_days "
        "FROM most_popular"
    ).fetchall()
    dst.execute(
        """
        CREATE TABLE netflix_most_popular (
            category TEXT, rank INTEGER, show_title TEXT, season_title TEXT,
            hours_viewed_first_91_days INTEGER, runtime REAL,
            views_first_91_days INTEGER, arm_id TEXT,
            completion_rate REAL
        )
        """
    )
    pop_out = []
    for cat, rank, show, season, hours, rt, views in pop_rows:
        show = (show or "").strip()
        season_norm = (season or "N/A").strip() or "N/A"
        aid = netflix_arm_id(show, season_norm, cat)
        comp = (
            completion_rate(views, hours, rt)
            if views and views > 0 and rt is not None and rt > 0
            else None
        )
        pop_out.append((cat, rank, show, season_norm, hours, rt, views, aid, comp))
    dst.executemany(
        "INSERT INTO netflix_most_popular VALUES (?,?,?,?,?,?,?,?,?)", pop_out
    )

    # countries_weekly: cleaned copy (no view metrics in this table)
    dst.commit()
    dst.execute(f"ATTACH DATABASE '{src_path.as_posix()}' AS nraw")
    dst.execute(
        f"""
        CREATE TABLE netflix_countries AS
        SELECT country_iso2, week,
               CAST(round((julianday(week) - julianday('{min_week.isoformat()}')) / 7.0) AS INTEGER) AS week_idx,
               category, weekly_rank, show_title, season_title,
               cumulative_weeks_in_top_10
        FROM nraw.countries_weekly
        """
    )
    dst.execute("DETACH DATABASE nraw")
    dst.commit()

    add_log(dst, "netflix", "global_weekly", "rows_raw", len(rows))
    add_log(dst, "netflix", "global_weekly", "rows_with_metrics", len(panel_rows))
    add_log(dst, "netflix", "global_weekly", "rows_missing_metrics", missing_metrics)
    add_log(dst, "netflix", "global_weekly", "rows_bad_week", bad_weeks)
    add_log(dst, "netflix", "global_weekly", "title_collision_arms", n_collision_arms)
    add_log(dst, "netflix", "arms", "n_arms", len(arms_rows))
    add_log(dst, "netflix", "arms", "titles_total", len(titles_rows))
    add_log(dst, "netflix", "arms", "titles_without_metrics", len(titles_rows) - len(arms_rows))
    add_log(dst, "netflix", "panel", "rows", len(panel_rows))
    add_log(dst, "netflix", "most_popular", "rows", len(pop_out))
    n_countries = dst.execute("SELECT COUNT(*) FROM netflix_countries").fetchone()[0]
    add_log(dst, "netflix", "countries_weekly", "rows_clean", n_countries)
    dst.commit()
    log(
        f"netflix done: {len(arms_rows):,} arms, {len(panel_rows):,} panel rows, "
        f"{n_countries:,} country rows"
    )
    src.close()
    return next_key


# --------------------------------------------------------------------------- #
# Unsplash API sample (daily panel, last 30 days + lifetime totals)
# --------------------------------------------------------------------------- #
def clean_unsplash_api(dst: sqlite3.Connection, next_key: int) -> int:
    src_path = RAW["unsplash"]
    src = sqlite3.connect(src_path)
    log(f"unsplash api: reading {src_path.name}")
    photos = src.execute(
        "SELECT id, created_at, width, height, description, alt_description, "
        "user_username, likes, query, total_views, total_downloads "
        "FROM photos ORDER BY query, id"
    ).fetchall()
    stats = src.execute(
        "SELECT photo_id, date, views, downloads FROM photo_stats "
        "ORDER BY photo_id, date"
    ).fetchall()

    stats_by_photo: dict[str, list[tuple]] = defaultdict(list)
    for pid, d, views, downloads in stats:
        stats_by_photo[pid].append((d, views, downloads))
    global_min_date = min(parse_date(r[1]) for r in stats if parse_date(r[1]))

    arm_key_by_id = {}
    for ph in photos:
        pid = ph[0]
        arm_key_by_id[pid] = next_key
        next_key += 1

    arms_rows = []
    panel_rows = []
    photo_out = []
    bad_rows = 0
    flag_counts = Counter()
    for ph in photos:
        (
            pid, created_at, width, height, description, alt_desc,
            user_username, likes, query, total_views, total_downloads,
        ) = ph
        arm_key = arm_key_by_id[pid]
        created_d = parse_date(created_at)
        lst = stats_by_photo.get(pid, [])
        first_stat = min(parse_date(x[0]) for x in lst) if lst else None
        age_offset = (
            float((first_stat - created_d).days)
            if first_stat and created_d
            else None
        )
        lifetime_rate = (
            total_downloads / total_views
            if total_views and total_views > 0 and total_downloads is not None
            else None
        )
        n_obs = 0
        cum_views = 0.0
        daily_views = 0
        daily_downloads = 0
        for d_s, views, downloads in lst:
            d = parse_date(d_s)
            if d is None or views is None or downloads is None or views < 0 or downloads < 0:
                bad_rows += 1
                continue
            if views == 0:
                flag_counts["zero_views"] += 1
            fl = []
            if views == 0:
                fl.append("zero_views")
            bad_ratio = downloads > views
            if bad_ratio:
                fl.append("downloads_gt_views")
                flag_counts["downloads_gt_views"] += 1
            cum_views += float(views)
            exposure = float(views)
            events = float(downloads)
            if exposure > 0 and not bad_ratio:
                reward = compute_reward(
                    exposure,
                    downloads=events,
                    smoothing=API_SMOOTHING,
                    prior_rate=lifetime_rate or 0.0,
                    cap=1.0,
                )
            else:
                reward = None
            t = (d - first_stat).days if first_stat else 0
            t_global = (d - global_min_date).days
            age = float((d - created_d).days) if created_d else None
            panel_rows.append(
                (
                    arm_key, t, t_global, d.isoformat(), age,
                    cum_views, exposure, events, reward,
                    ",".join(fl) if fl else None,
                )
            )
            n_obs += 1
            daily_views += int(views)
            daily_downloads += int(downloads)
        tv = float(total_views) if total_views is not None else float(daily_views)
        td = float(total_downloads) if total_downloads is not None else float(daily_downloads)
        final_lifetime_rate = td / tv if tv > 0 else None
        arms_rows.append(
            (
                arm_key, "unsplash_api", pid,
                f"unsplash_api:{slug(query or 'unknown')}",
                age_offset, 0, 0, n_obs, final_lifetime_rate, None,
            )
        )
        photo_out.append(
            (
                pid, arm_key, created_at, width, height,
                alt_desc or description, user_username, likes, query, tv, td,
            )
        )

    dst.executemany(ARM_INSERT, arms_rows)
    dst.executemany(PANEL_INSERT, panel_rows)
    dst.execute(
        """
        CREATE TABLE unsplash_photos (
            id TEXT PRIMARY KEY,
            arm_key INTEGER,
            created_at TEXT,
            width INTEGER,
            height INTEGER,
            alt_description TEXT,
            user_username TEXT,
            likes INTEGER,
            query TEXT,
            total_views INTEGER,
            total_downloads INTEGER
        )
        """
    )
    dst.executemany(
        "INSERT INTO unsplash_photos VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        photo_out,
    )
    add_log(dst, "unsplash_api", "photos", "rows_raw", len(photos))
    add_log(dst, "unsplash_api", "photo_stats", "rows_raw", len(stats))
    add_log(dst, "unsplash_api", "photo_stats", "rows_kept", len(panel_rows))
    add_log(dst, "unsplash_api", "photo_stats", "bad_rows", bad_rows)
    add_log(dst, "unsplash_api", "photo_stats", "rows_downloads_gt_views", flag_counts["downloads_gt_views"])
    add_log(dst, "unsplash_api", "photo_stats", "rows_zero_views", flag_counts["zero_views"])
    add_log(dst, "unsplash_api", "arms", "n_arms", len(arms_rows))
    add_log(dst, "unsplash_api", "panel", "rows", len(panel_rows))
    add_log(dst, "unsplash_api", "reward", "smoothing_pseudo_views", API_SMOOTHING)
    dst.commit()
    log(f"unsplash api done: {len(arms_rows)} arms, {len(panel_rows)} panel rows")
    src.close()
    return next_key


# --------------------------------------------------------------------------- #
# Unsplash Lite (25k photos, lifetime totals, 2025 search-conversion events)
# --------------------------------------------------------------------------- #
def clean_unsplash_lite(dst: sqlite3.Connection, next_key: int) -> int:
    src_path = RAW["unsplash_lite"]
    src = sqlite3.connect(src_path)
    log(f"unsplash lite: reading {src_path.name}")

    photo_info: dict[str, tuple] = {}
    raw_photos = 0
    bad_photos = 0
    for row in src.execute(
        "SELECT photo_id, photo_submitted_at, stats_views, stats_downloads "
        "FROM photos"
    ):
        raw_photos += 1
        pid, submitted_at, views, downloads = row
        sub_d = parse_date(submitted_at)
        if not pid or sub_d is None or views is None or views <= 0 or downloads is None or downloads < 0:
            bad_photos += 1
            continue
        photo_info[pid] = (sub_d, int(views), int(downloads))
    photo_ids = sorted(photo_info.keys())
    arm_key_by_id: dict[str, int] = {}

    conv_stats = src.execute(
        "SELECT COUNT(*), COUNT(DISTINCT photo_id), "
        "MIN(substr(converted_at,1,10)), MAX(substr(converted_at,1,10)) "
        "FROM conversions"
    ).fetchone()
    log(
        f"unsplash lite: {len(photo_info):,} photos, "
        f"{conv_stats[0]:,} conversion events"
    )

    panel_buf = []
    conv_summary: dict[str, tuple] = {}
    cur_pid = None
    first_day = None
    cum = 0
    n_days = n_conv = 0
    last_day = None
    rows_kept = 0
    panel_rows = 0

    def finalize_conv_photo() -> None:
        nonlocal conv_summary
        if cur_pid is not None:
            conv_summary[cur_pid] = (n_days, n_conv, first_day, last_day)

    cur = src.execute(
        "SELECT photo_id, substr(converted_at,1,10) AS d, COUNT(*) "
        "FROM conversions GROUP BY photo_id, d ORDER BY photo_id, d"
    )
    for pid, d_s, n_conv_day in cur:
        info = photo_info.get(pid)
        if info is None:
            continue
        day = parse_date(d_s)
        if day is None or n_conv_day <= 0:
            continue
        if pid != cur_pid:
            finalize_conv_photo()
            cur_pid = pid
            arm_key_by_id[pid] = next_key
            next_key += 1
            first_day = day
            last_day = day
            cum = 0
            n_days = 0
            n_conv = 0
            rows_kept += 1  # count photos with >=1 valid conversion-day group
        sub_d, stats_views, _ = info
        arm_key = arm_key_by_id[pid]
        cum += int(n_conv_day)
        t = (day - first_day).days
        t_global = (day - LITE_START).days
        age = float((day - sub_d).days)
        exposure = float(stats_views)
        events = float(n_conv_day)
        reward = (
            compute_reward(
                exposure, conversions=events, smoothing=0.0, prior_rate=0.0, cap=1.0
            )
            if exposure > 0
            else None
        )
        panel_buf.append(
            (
                arm_key, t, t_global, day.isoformat(), age,
                float(cum), exposure, events, reward, None,
            )
        )
        n_days += 1
        n_conv += int(n_conv_day)
        last_day = day
        panel_rows += 1
        if len(panel_buf) >= 50_000:
            flush_panel(dst, panel_buf)
    finalize_conv_photo()
    flush_panel(dst, panel_buf)

    arms_rows = []
    no_conv = len(photo_info) - len(arm_key_by_id)
    left_cens = 0
    for pid in sorted(arm_key_by_id.keys()):
        info = photo_info[pid]
        sub_d, stats_views, stats_downloads = info
        summary = conv_summary.get(pid)
        arm_key = arm_key_by_id[pid]
        if summary:
            n_days, _n_conv, first_day_p, _last_day_p = summary
            age_offset = float((first_day_p - sub_d).days)
            lc = 1 if first_day_p == LITE_START else 0
            if lc:
                left_cens += 1
            flags = "left_censored" if lc else None
        else:
            n_days = 0
            age_offset = None
            lc = 0
            flags = None
        lifetime_rate = stats_downloads / stats_views if stats_views > 0 else None
        arms_rows.append(
            (
                arm_key, "unsplash_lite", pid,
                "unsplash_lite:2025_conversions",
                age_offset, 0, lc, n_days, lifetime_rate, flags,
            )
        )
    dst.executemany(ARM_INSERT, arms_rows)
    dst.commit()

    # ---- copy cleaned support / metadata tables via ATTACH ----------------
    dst.execute(f"ATTACH DATABASE '{src_path.as_posix()}' AS lraw")
    dst.execute(
        """
        CREATE TABLE unsplash_lite_photos AS
        SELECT photo_id,
               NULL AS arm_key,
               photo_submitted_at AS submitted_at,
               photo_width AS width,
               photo_height AS height,
               CASE WHEN photo_width > photo_height THEN 'landscape'
                    WHEN photo_height > photo_width THEN 'portrait'
                    WHEN photo_width = photo_height THEN 'square'
                    ELSE NULL END AS orientation,
               photo_featured AS featured,
               photo_description AS description,
               photographer_username,
               photo_location_country AS location_country,
               stats_views,
               stats_downloads,
               stats_downloads * 1.0 / NULLIF(stats_views, 0) AS lifetime_download_rate
        FROM lraw.photos
        """
    )
    dst.execute("CREATE TEMP TABLE _arm_map(photo_id TEXT, arm_key INTEGER)")
    dst.executemany(
        "INSERT INTO _arm_map VALUES (?,?)", arm_key_by_id.items()
    )  # only arms with at least one 2025 conversion row
    dst.execute(
        "UPDATE unsplash_lite_photos SET arm_key = "
        "(SELECT arm_key FROM _arm_map m WHERE m.photo_id = unsplash_lite_photos.photo_id)"
    )
    dst.execute(
        """
        CREATE TABLE unsplash_lite_keywords AS
        SELECT photo_id, keyword, suggested_by_user
        FROM lraw.keywords
        """
    )
    dst.execute(
        """
        CREATE TABLE unsplash_lite_collections AS
        SELECT photo_id, collection_id, photo_collected_at, collection_type
        FROM lraw.collections
        """
    )
    dst.execute(
        """
        CREATE TABLE unsplash_lite_colors AS
        SELECT photo_id, hex, keyword, coverage, score
        FROM lraw.colors
        """
    )
    dst.execute("DROP TABLE _arm_map")
    dst.commit()
    dst.execute("DETACH DATABASE lraw")
    dst.commit()

    # validation counts of support tables and conversion integrity
    orphan_conv = src.execute(
        "SELECT COUNT(*) FROM conversions c LEFT JOIN photos p "
        "ON p.photo_id = c.photo_id WHERE p.photo_id IS NULL"
    ).fetchone()[0]
    kw_n = dst.execute("SELECT COUNT(*) FROM unsplash_lite_keywords").fetchone()[0]
    col_n = dst.execute("SELECT COUNT(*) FROM unsplash_lite_collections").fetchone()[0]
    color_n = dst.execute("SELECT COUNT(*) FROM unsplash_lite_colors").fetchone()[0]
    add_log(dst, "unsplash_lite", "photos", "rows_raw", raw_photos)
    add_log(dst, "unsplash_lite", "photos", "rows_clean", len(photo_info))
    add_log(dst, "unsplash_lite", "photos", "bad_rows", bad_photos)
    add_log(dst, "unsplash_lite", "conversions", "rows_raw", conv_stats[0])
    add_log(dst, "unsplash_lite", "conversions", "distinct_photos", conv_stats[1])
    add_log(dst, "unsplash_lite", "conversions", "min_date", None, str(conv_stats[2]))
    add_log(dst, "unsplash_lite", "conversions", "max_date", None, str(conv_stats[3]))
    add_log(dst, "unsplash_lite", "conversions", "orphan_rows", orphan_conv)
    add_log(dst, "unsplash_lite", "panel", "photo_day_rows", panel_rows)
    add_log(dst, "unsplash_lite", "arms", "n_arms", len(arms_rows))
    add_log(dst, "unsplash_lite", "arms", "photos_without_conversions", no_conv)
    add_log(dst, "unsplash_lite", "arms", "left_censored_first_day", left_cens)
    add_log(dst, "unsplash_lite", "keywords", "rows_clean", kw_n)
    add_log(dst, "unsplash_lite", "collections", "rows_clean", col_n)
    add_log(dst, "unsplash_lite", "colors", "rows_clean", color_n)
    dst.commit()
    log(
        f"unsplash lite done: {len(arms_rows):,} arms, {panel_rows:,} photo-day "
        f"panel rows, support tables copied"
    )
    src.close()
    return next_key


# --------------------------------------------------------------------------- #
# Instances, indexes, views
# --------------------------------------------------------------------------- #
def populate_instances(conn: sqlite3.Connection) -> None:
    defs: list[tuple] = []
    # Source-wide t_global origins.  For Netflix this intentionally includes
    # the early Top-10 weeks that lack metrics (excluded from the panel), so
    # instances.grid_start = (date - t_global origin) for every cohort.
    source_starts = {
        "kuairand": conn.execute(
            "SELECT MIN(p.date) FROM panel p JOIN arms a USING(arm_key) "
            "WHERE a.source='kuairand'"
        ).fetchone()[0],
        "netflix": conn.execute("SELECT MIN(week) FROM netflix_weekly").fetchone()[0],
        "unsplash_api": conn.execute(
            "SELECT MIN(p.date) FROM panel p JOIN arms a USING(arm_key) "
            "WHERE a.source='unsplash_api'"
        ).fetchone()[0],
        "unsplash_lite": conn.execute(
            "SELECT MIN(p.date) FROM panel p JOIN arms a USING(arm_key) "
            "WHERE a.source='unsplash_lite'"
        ).fetchone()[0],
    }

    # grid_start is the source-wide t_global origin; grid_end is the last
    # observed panel date for the cohort.
    def grid(source: str, inst: str):
        gs = source_starts[source]
        _, ge = conn.execute(
            "SELECT MIN(p.date), MAX(p.date) FROM panel p JOIN arms a USING(arm_key) "
            "WHERE a.source=? AND a.instance_id=?", (source, inst)
        ).fetchone()
        return gs, ge

    # KuaiRand-Pure author-level creator cohorts (attention-dominant expected).
    # Standard feed attention and randomized-exposure intervention are kept as
    # separate instance cohorts with their own arm keys.
    kuairand_notes = {
        "standard": (
            "Author-day panel from standard KuaiRand recommendation logs; "
            "reward = is_click / impressions; n_cum = cumulative log impressions; "
            "exposure = daily log impressions; events = daily clicks; "
            "age_offset is a proxy from earliest uploaded video date (author "
            "account creation date unavailable); all arms left-censored at the "
            "observation-window start."
        ),
        "random": (
            "Author-day panel from randomized-exposure intervention logs "
            "(is_rand=1); separate cohort because exposure assignment is "
            "intervened rather than feed policy; same click-rate reward, "
            "n_cum, and proxy age-offset definitions as standard."
        ),
    }
    for group in ("standard", "random"):
        inst = f"kuairand:{group}"
        gs, ge = grid("kuairand", inst)
        defs.append(
            (
                inst, "kuairand", "kuaishou", "creator", "attention_dominant",
                f"{group}_feed" if group == "standard" else "random_exposure",
                "days", gs, ge, "click_rate_per_impression",
                kuairand_notes[group],
            )
        )

    # Netflix title-level categories (time-dominant expected)
    cats = [
        r[0] for r in conn.execute(
            "SELECT DISTINCT category FROM netflix_titles "
            "WHERE arm_key IS NOT NULL ORDER BY category"
        )
    ]
    for cat in cats:
        inst = f"netflix:{slug(cat)}"
        gs, ge = grid("netflix", inst)
        defs.append(
            (
                inst, "netflix", "netflix", "title", "time_dominant",
                cat, "weeks", gs, ge,
                "peak_normalized_weekly_views_proxy",
                "Top-10 censored weekly panel; release dates absent so "
                "age_offset is a proxy (cumulative top-10 weeks); recommended "
                "reward is peak-normalized weekly views because Netflix views = "
                "hours/runtime makes completion_rate ~1 by construction.",
            )
        )

    # Unsplash API query cohorts (contested expected)
    qs = [
        r[0] for r in conn.execute(
            "SELECT DISTINCT COALESCE(query, 'unknown') FROM unsplash_photos "
            "WHERE arm_key IS NOT NULL ORDER BY 1"
        )
    ]
    for q in qs:
        inst = f"unsplash_api:{slug(q)}"
        gs, ge = grid("unsplash_api", inst)
        defs.append(
            (
                inst, "unsplash_api", "unsplash", "asset", "contested",
                q, "days", gs, ge, "downloads_per_view",
                "Daily views/downloads for the last 30 days plus lifetime "
                "totals; daily download rate smoothed toward lifetime rate; "
                "downloads_gt_views rows flagged and excluded from reward.",
            )
        )

    # Unsplash Lite (contested expected)
    inst = "unsplash_lite:2025_conversions"
    gs, ge = grid("unsplash_lite", inst)
    defs.append(
        (
            inst, "unsplash_lite", "unsplash", "asset", "contested",
            "submitted_year", "days", gs, ge,
            "search_conversion_rate_per_lifetime_view",
            "Sparse photo-day panel of search-driven download conversions "
            "(2025); exposure is snapshot lifetime stats_views (per-arm "
            "constant scaling); zero-conversion days omitted; lifetime "
            "download rate stored in arms.lifetime_reward.",
        )
    )

    conn.executemany(
        "INSERT INTO instances(instance_id, source, platform, level, "
        "region_expected, cohort, time_unit, grid_start, grid_end, "
        "reward_kind, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        defs,
    )
    conn.commit()


def create_indexes_views(conn: sqlite3.Connection) -> None:
    log("ready: creating indexes and views")
    conn.executescript(
        """
        CREATE UNIQUE INDEX idx_panel_arm_t ON panel(arm_key, t);
        CREATE INDEX idx_panel_date ON panel(date);
        CREATE INDEX idx_arms_source_instance ON arms(source, instance_id);
        CREATE INDEX idx_arms_instance ON arms(instance_id);
        CREATE INDEX idx_instances_source ON instances(source);
        CREATE INDEX idx_netflix_weekly_arm ON netflix_weekly(arm_key, week_idx);
        CREATE INDEX idx_netflix_titles_arm ON netflix_titles(arm_key);
        CREATE INDEX idx_netflix_countries_iso_week ON netflix_countries(country_iso2, week_idx);
        CREATE INDEX idx_unsplash_photos_arm ON unsplash_photos(arm_key);
        CREATE INDEX idx_kr_authors_std ON kuairand_authors(arm_key_standard);
        CREATE INDEX idx_kr_authors_rnd ON kuairand_authors(arm_key_random);
        CREATE INDEX idx_ul_photos_arm ON unsplash_lite_photos(arm_key);
        CREATE INDEX idx_ul_keywords_photo ON unsplash_lite_keywords(photo_id);
        CREATE INDEX idx_ul_keywords_kw ON unsplash_lite_keywords(keyword);
        CREATE INDEX idx_ul_collections_photo ON unsplash_lite_collections(photo_id);
        CREATE INDEX idx_ul_collections_coll ON unsplash_lite_collections(collection_id);
        CREATE INDEX idx_ul_colors_photo ON unsplash_lite_colors(photo_id);

        CREATE VIEW panel_kuairand AS
            SELECT p.*, a.arm_id, a.instance_id
            FROM panel p JOIN arms a USING(arm_key)
            WHERE a.source = 'kuairand';
        CREATE VIEW panel_netflix AS
            SELECT p.*, a.arm_id, a.instance_id
            FROM panel p JOIN arms a USING(arm_key)
            WHERE a.source = 'netflix';
        CREATE VIEW panel_unsplash_api AS
            SELECT p.*, a.arm_id, a.instance_id
            FROM panel p JOIN arms a USING(arm_key)
            WHERE a.source = 'unsplash_api';
        CREATE VIEW panel_unsplash_lite AS
            SELECT p.*, a.arm_id, a.instance_id
            FROM panel p JOIN arms a USING(arm_key)
            WHERE a.source = 'unsplash_lite';
        """
    )
    conn.commit()


# --------------------------------------------------------------------------- #
# Validation and quality report
# --------------------------------------------------------------------------- #
def validate_and_report(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    log("validating ready dataset")
    checks: list[tuple[str, str, str]] = []

    def add_check(name: str, ok: bool, detail: str) -> None:
        checks.append((name, "PASS" if ok else "FAIL", detail))

    agg = conn.execute(
        """
        SELECT a.source, COUNT(*) AS n,
               SUM(CASE WHEN p.reward IS NULL THEN 1 ELSE 0 END) AS n_null,
               MIN(p.reward), MAX(p.reward), AVG(p.reward),
               SUM(CASE WHEN p.reward IS NOT NULL AND p.reward < 0 THEN 1 ELSE 0 END),
               SUM(CASE WHEN p.reward IS NOT NULL AND p.reward > 1 THEN 1 ELSE 0 END),
               SUM(CASE WHEN p.exposure IS NULL OR p.exposure < 0 THEN 1 ELSE 0 END),
               SUM(CASE WHEN p.events IS NULL OR p.events < 0 THEN 1 ELSE 0 END),
               MIN(p.date), MAX(p.date), MIN(p.t), MAX(p.t),
               SUM(CASE WHEN p.t < 0 OR p.t_global < 0 THEN 1 ELSE 0 END),
               SUM(CASE WHEN p.n_cum IS NULL OR p.n_cum < 0 THEN 1 ELSE 0 END),
               SUM(CASE WHEN p.arm_key IS NULL OR p.date IS NULL
                             OR p.t IS NULL OR p.t_global IS NULL THEN 1 ELSE 0 END)
        FROM panel p JOIN arms a USING(arm_key)
        GROUP BY a.source ORDER BY a.source
        """
    ).fetchall()
    agg_by_source = {r[0]: r for r in agg}

    arms_by_source = dict(
        conn.execute("SELECT source, COUNT(*) FROM arms GROUP BY 1")
    )
    panel_by_source = dict(
        conn.execute(
            "SELECT a.source, COUNT(*) FROM panel p JOIN arms a USING(arm_key) "
            "GROUP BY a.source"
        )
    )

    srcs = ["kuairand", "netflix", "unsplash_api", "unsplash_lite"]
    for s in srcs:
        add_check(
            f"nonempty_{s}",
            arms_by_source.get(s, 0) > 0 and panel_by_source.get(s, 0) > 0,
            f"arms={arms_by_source.get(s, 0)}, panel={panel_by_source.get(s, 0)}",
        )

    total_bad_reward = sum((r[6] or 0) + (r[7] or 0) for r in agg)
    add_check(
        "reward_bounded_0_1",
        total_bad_reward == 0,
        f"out-of-range rewards={total_bad_reward}",
    )
    total_bad_exp = sum((r[8] or 0) + (r[9] or 0) + (r[15] or 0) for r in agg)
    add_check(
        "nonnegative_exposure_events_n",
        total_bad_exp == 0,
        f"violations={total_bad_exp}",
    )
    total_bad_t = sum((r[14] or 0) for r in agg)
    add_check("nonnegative_time_indices", total_bad_t == 0, f"violations={total_bad_t}")
    total_bad_key = sum((r[16] or 0) for r in agg)
    add_check("panel_required_fields", total_bad_key == 0, f"missing={total_bad_key}")

    bad_arms = conn.execute(
        "SELECT COUNT(*) FROM arms WHERE source IS NULL "
        "OR arm_id IS NULL OR instance_id IS NULL OR n_obs IS NULL "
        "OR age_offset IS NULL"
    ).fetchone()[0]
    add_check("arms_required_fields", bad_arms == 0, f"missing={bad_arms}")

    arms_no_panel = conn.execute(
        "SELECT COUNT(*) FROM arms a WHERE NOT EXISTS "
        "(SELECT 1 FROM panel p WHERE p.arm_key=a.arm_key AND p.t=0)"
    ).fetchone()[0]
    add_check(
        "arms_have_panel_rows_starting_t0",
        arms_no_panel == 0,
        f"arms_without_t0={arms_no_panel}",
    )

    orphan_inst = conn.execute(
        "SELECT COUNT(*) FROM arms a WHERE NOT EXISTS "
        "(SELECT 1 FROM instances i WHERE i.instance_id=a.instance_id)"
    ).fetchone()[0]
    add_check("arms_instances_joined", orphan_inst == 0, f"orphan_arms={orphan_inst}")

    dup_idx = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='index' "
        "AND name='idx_panel_arm_t'"
    ).fetchone()[0]
    add_check(
        "panel_unique_arm_t",
        dup_idx == 1,
        "enforced by UNIQUE INDEX idx_panel_arm_t(arm_key,t)",
    )

    log_counts = dict(
        conn.execute(
            "SELECT source || ':' || step || ':' || metric, value "
            "FROM cleaning_log"
        )
    )
    expected_tables = {
        "kuairand_authors": "kuairand:authors:rows_clean",
        "kuairand_videos": "kuairand:videos:rows_clean",
        "kuairand_users": "kuairand:users:rows_clean",
        "kuairand_video_stats": "kuairand:video_stats:rows_clean",
        "netflix_weekly": "netflix:global_weekly:rows_raw",
        "netflix_titles": "netflix:arms:titles_total",
        "netflix_countries": "netflix:countries_weekly:rows_clean",
        "unsplash_photos": "unsplash_api:photos:rows_raw",
        "unsplash_lite_photos": "unsplash_lite:photos:rows_clean",
        "unsplash_lite_keywords": "unsplash_lite:keywords:rows_clean",
        "unsplash_lite_collections": "unsplash_lite:collections:rows_clean",
        "unsplash_lite_colors": "unsplash_lite:colors:rows_clean",
    }
    mismatches = []
    for tbl, log_key in expected_tables.items():
        actual = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        expected = int(log_counts.get(log_key, -1))
        if actual != expected:
            mismatches.append(f"{tbl}:{actual}!={expected}")
    add_check(
        "clean_table_counts_match_log",
        not mismatches,
        "all match" if not mismatches else "; ".join(mismatches),
    )

    add_check(
        "panel_reward_nulls_documented",
        True,
        "; ".join(f"{r[0]}: {int(r[2] or 0)}/{r[1]} null" for r in agg),
    )

    conn.executemany(
        "INSERT OR REPLACE INTO validation_checks(check_name,status,detail) VALUES (?,?,?)",
        checks,
    )
    conn.commit()

    lines = []
    lines.append("# Ready dataset quality report")
    lines.append("")
    lines.append(
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
    )
    lines.append(f"Database: `data/ready.sqlite` ({READY.stat().st_size / 1e6:.1f} MB)")
    lines.append("")
    lines.append("## Panel summary by source")
    lines.append("")
    lines.append(
        "| source | arms | panel rows | date range | t range | reward min | "
        "reward mean | reward max | null rewards |"
    )
    lines.append("|---|---:|---:|---|---|---:|---:|---:|---:|")
    for r in agg:
        (
            source, n, n_null, rmin, rmax, ravg, _bad_lo, _bad_hi,
            _be, _bn, dmin, dmax, tmin, tmax, _bt, _bn2, _bk,
        ) = r
        lines.append(
            f"| {source} | {arms_by_source.get(source, 0):,} | {n:,} | "
            f"{dmin} → {dmax} | {tmin} → {tmax} | "
            f"{rmin:.6g} | {ravg:.6g} | {rmax:.6g} | {int(n_null or 0):,} |"
        )
    lines.append("")
    lines.append("## Instances")
    lines.append("")
    lines.append("| instance_id | source | level | expected region | time unit | arms | panel rows |")
    lines.append("|---|---|---|---|---|---:|---:|")
    for r in conn.execute(
        "SELECT i.instance_id, i.source, i.level, i.region_expected, i.time_unit, "
        "COUNT(a.arm_key), COALESCE(SUM(a.n_obs), 0) "
        "FROM instances i LEFT JOIN arms a ON a.instance_id = i.instance_id "
        "GROUP BY i.instance_id ORDER BY i.source, i.instance_id"
    ):
        lines.append(
            f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]:,} | {r[6]:,} |"
        )
    lines.append("")
    lines.append("## Validation checks")
    lines.append("")
    lines.append("| check | status | detail |")
    lines.append("|---|---|---|")
    for name, status, detail in checks:
        lines.append(f"| {name} | {status} | {detail} |")
    lines.append("")
    lines.append("## Cleaning log")
    lines.append("")
    lines.append("| source | step | metric | value | detail |")
    lines.append("|---|---|---|---:|---|")
    for r in conn.execute(
        "SELECT source, step, metric, value, detail FROM cleaning_log "
        "ORDER BY source, step, metric"
    ):
        val = f"{r[3]:.6g}" if isinstance(r[3], (int, float)) else ""
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {val} | {r[4] or ''} |")
    lines.append("")
    lines.append("## Reward formulas used")
    lines.append("")
    lines.append(
        "- **KuaiRand-Pure**: `click_rate(impressions, clicks, smoothing=0, "
        "cap=1.0)` → daily author-level click rate per recommendation-log "
        "impression (`events/exposure`). Standard feed and randomized-exposure "
        "intervention logs are separate instances (`kuairand:standard`, "
        "`kuairand:random`); `n_cum` is cumulative author impressions, and "
        "`age_offset` is a proxy from earliest uploaded video date (all arms "
        "left-censored at the observation-window start)."
    )
    lines.append(
        "- **Netflix**: `reward` is `peak_normalized_rate(weekly_views, "
        "arm_max_weekly_views)` (bounded [0,1] time-retention proxy). "
        "Diagnostic `completion_rate` is in `netflix_weekly`; note Netflix "
        "defines views = hours/runtime, so it is ~1 by construction. "
        "`runtime=0` rows flagged."
    )
    lines.append(
        "- **Unsplash API**: `compute_reward(daily_views, downloads=daily_downloads, "
        f"smoothing={API_SMOOTHING:g}, prior_rate=arm_lifetime_rate, cap=1.0)`; "
        "raw ratio is `events / exposure`. Rows with `downloads > views` flagged "
        "and excluded from `reward`."
    )
    lines.append(
        "- **Unsplash Lite**: `reward = daily_search_conversions / lifetime_stats_views` "
        "(`compute_reward(..., conversions=n, smoothing=0, cap=1.0)`); sparse "
        "photo-day panel; lifetime `stats_downloads/stats_views` in "
        "`arms.lifetime_reward`."
    )
    lines.append("")
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    log(f"validation report written: {REPORT}")
    return checks


# --------------------------------------------------------------------------- #
# build entry point
# --------------------------------------------------------------------------- #
def write_meta(conn: sqlite3.Connection, started: float) -> None:
    meta = {
        "schema_version": SCHEMA_VERSION,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "build_seconds": f"{time.time() - started:.1f}",
        "ready_database": str(READY),
        "raw_inputs": jdump({k: str(v) for k, v in RAW.items()}),
        "pipeline": "scripts/clean_data.py",
        "time_convention": jdump(
            {
                "t": "elapsed time units since the arm's first observation (starts at 0)",
                "age_offset": "arm age at first observation (creation date to first obs); use (t + age_offset) in t^beta",
                "t_global": "elapsed time units since the source-wide grid start (same for all cohorts of a source; instances.grid_start)",
                "age": "t + age_offset (or direct date difference where exact creation date is known)",
            }
        ),
        "reward_config": jdump(
            {
                "kuairand": {
                    "reward_kind": "click_rate_per_impression",
                    "exposure": "daily author-level recommendation-log impressions (interaction rows)",
                    "events": "daily is_click=1 count",
                    "reward": "clicks / impressions (click rate; capped at 1.0)",
                    "instances": "kuairand:standard (standard feed logs) and kuairand:random (is_rand=1 intervention logs)",
                    "panel": "author-day creator panel; n_cum = cumulative author impressions",
                    "age": "age_offset proxy from earliest uploaded video date; author account creation date unavailable; all arms left-censored at window start",
                    "raw_interactions": "data/kuairand.sqlite (full 2,622,668-row interaction table with all feedback fields)",
                },
                "netflix": {
                    "reward_kind": "peak_normalized_weekly_views_proxy",
                    "completion_diagnostic": "netflix_weekly.completion_rate = weekly_hours_viewed/(weekly_views*runtime)",
                    "note": "Netflix views = hours/runtime, so completion_rate ~1 by construction; bounded peak-normalized weekly views is the recommended dynamic response proxy.",
                },
                "unsplash_api": {
                    "reward_kind": "downloads_per_view",
                    "exposure": "daily views",
                    "events": "daily downloads",
                    "smoothing_views": API_SMOOTHING,
                    "prior_rate": "arm lifetime total_downloads/total_views",
                    "cap": 1.0,
                    "invalid_rows": "views==0 or downloads>views flagged; reward NULL",
                },
                "unsplash_lite": {
                    "reward_kind": "search_conversion_rate_per_lifetime_view",
                    "exposure": "snapshot lifetime stats_views (per-arm constant)",
                    "events": "daily search-driven conversions",
                    "panel": "sparse photo-day rows (days with >=1 conversion)",
                    "lifetime_reward": "stats_downloads / stats_views",
                },
            }
        ),
    }
    conn.executemany(
        "INSERT OR REPLACE INTO meta(key, value) VALUES (?,?)", meta.items()
    )
    conn.commit()


def build() -> None:
    missing = [str(p) for p in RAW.values() if not p.exists()]
    if missing:
        raise SystemExit(
            "Missing raw SQLite inputs: " + ", ".join(missing)
            + "\nRun `python3 scripts/fetch_data.py all` first."
        )
    started = time.time()
    log(f"building {READY}")
    conn = fresh_ready(READY)
    next_key = 1
    next_key = clean_kuairand(conn, next_key)
    next_key = clean_netflix(conn, next_key)
    next_key = clean_unsplash_api(conn, next_key)
    next_key = clean_unsplash_lite(conn, next_key)
    populate_instances(conn)
    create_indexes_views(conn)
    write_meta(conn, started)
    checks = validate_and_report(conn)
    conn.execute("PRAGMA optimize")
    conn.commit()
    conn.close()
    failed = [c for c in checks if c[1] != "PASS"]
    log(
        f"ready database built in {time.time() - started:.1f}s "
        f"({READY.stat().st_size / 1e6:.1f} MB), "
        f"{len(checks) - len(failed)}/{len(checks)} checks passed"
    )
    if failed:
        for name, status, detail in failed:
            log(f"FAILED CHECK {name}: {detail}")
        raise SystemExit(1)


def validate_only() -> None:
    if not READY.exists():
        raise SystemExit(f"{READY} does not exist; run build first")
    conn = sqlite3.connect(READY)
    checks = validate_and_report(conn)
    conn.close()
    failed = [c for c in checks if c[1] != "PASS"]
    if failed:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--validate-only",
        action="store_true",
        help="re-run validation/report on existing data/ready.sqlite",
    )
    args = ap.parse_args()
    if args.validate_only:
        validate_only()
    else:
        build()


if __name__ == "__main__":
    main()
