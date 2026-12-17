# Ready dataset quality report

Generated: 2026-12-17 03:05:03 UTC
Database: `data/ready.sqlite` (490.9 MB)

## Panel summary by source

| source | arms | panel rows | date range | t range | reward min | reward mean | reward max | null rewards |
|---|---:|---:|---|---|---:|---:|---:|---:|
| kuairand | 12,999 | 214,581 | 2022-04-09 → 2022-05-08 | 0 → 29 | 0 | 0.288099 | 1 | 0 |
| netflix | 2,894 | 7,320 | 2023-06-18 → 2026-12-13 | 0 → 174 | 0.0195599 | 0.699412 | 1 | 0 |
| unsplash_api | 40 | 1,200 | 2026-11-16 → 2026-12-15 | 0 → 29 | 0.000176085 | 0.0133752 | 0.863728 | 47 |
| unsplash_lite | 23,501 | 1,297,243 | 2025-01-01 → 2025-12-31 | 0 → 364 | 3.65993e-10 | 9.70004e-07 | 0.000112614 | 0 |

## Instances

| instance_id | source | level | expected region | time unit | arms | panel rows |
|---|---|---|---|---|---:|---:|
| kuairand:random | kuairand | creator | attention_dominant | days | 6,510 | 107,288 |
| kuairand:standard | kuairand | creator | attention_dominant | days | 6,489 | 107,293 |
| netflix:films-english | netflix | title | time_dominant | weeks | 771 | 1,830 |
| netflix:films-non-english | netflix | title | time_dominant | weeks | 795 | 1,830 |
| netflix:tv-english | netflix | title | time_dominant | weeks | 715 | 1,830 |
| netflix:tv-non-english | netflix | title | time_dominant | weeks | 613 | 1,830 |
| unsplash_api:business | unsplash_api | asset | contested | days | 30 | 900 |
| unsplash_api:nature | unsplash_api | asset | contested | days | 10 | 300 |
| unsplash_lite:2025_conversions | unsplash_lite | asset | contested | days | 23,501 | 1,297,243 |

## Validation checks

| check | status | detail |
|---|---|---|
| nonempty_kuairand | PASS | arms=12999, panel=214581 |
| nonempty_netflix | PASS | arms=2894, panel=7320 |
| nonempty_unsplash_api | PASS | arms=40, panel=1200 |
| nonempty_unsplash_lite | PASS | arms=23501, panel=1297243 |
| reward_bounded_0_1 | PASS | out-of-range rewards=0 |
| nonnegative_exposure_events_n | PASS | violations=0 |
| nonnegative_time_indices | PASS | violations=0 |
| panel_required_fields | PASS | missing=0 |
| arms_required_fields | PASS | missing=0 |
| arms_have_panel_rows_starting_t0 | PASS | arms_without_t0=0 |
| arms_instances_joined | PASS | orphan_arms=0 |
| panel_unique_arm_t | PASS | enforced by UNIQUE INDEX idx_panel_arm_t(arm_key,t) |
| clean_table_counts_match_log | PASS | all match |
| panel_reward_nulls_documented | PASS | kuairand: 0/214581 null; netflix: 0/7320 null; unsplash_api: 47/1200 null; unsplash_lite: 0/1297243 null |

## Cleaning log

| source | step | metric | value | detail |
|---|---|---|---:|---|
| kuairand | arms | age_offset_proxy_all | 12999 |  |
| kuairand | arms | left_censored_all | 12999 |  |
| kuairand | arms | n_arms | 12999 |  |
| kuairand | arms | random_arms | 6510 |  |
| kuairand | arms | standard_arms | 6489 |  |
| kuairand | authors | rows_clean | 6510 |  |
| kuairand | interactions | orphan_video_rows | 0 |  |
| kuairand | interactions | rows_random | 1.18606e+06 |  |
| kuairand | interactions | rows_raw | 2.62267e+06 |  |
| kuairand | interactions | rows_standard | 1.43661e+06 |  |
| kuairand | panel | random_rows | 107288 |  |
| kuairand | panel | rows | 214581 |  |
| kuairand | panel | standard_rows | 107293 |  |
| kuairand | reward | reward_kind |  | click_rate_per_impression (is_click / log interactions); raw ratio events/exposure |
| kuairand | users | rows_clean | 27285 |  |
| kuairand | users | rows_raw | 27285 |  |
| kuairand | video_stats | rows_clean | 7583 |  |
| kuairand | video_stats | rows_raw | 7583 |  |
| kuairand | videos | rows_clean | 7583 |  |
| kuairand | videos | rows_raw | 7583 |  |
| netflix | arms | n_arms | 2894 |  |
| netflix | arms | titles_total | 4159 |  |
| netflix | arms | titles_without_metrics | 1265 |  |
| netflix | countries_weekly | rows_clean | 530800 |  |
| netflix | global_weekly | rows_bad_week | 0 |  |
| netflix | global_weekly | rows_missing_metrics | 4080 |  |
| netflix | global_weekly | rows_raw | 11400 |  |
| netflix | global_weekly | rows_with_metrics | 7320 |  |
| netflix | global_weekly | title_collision_arms | 12 |  |
| netflix | most_popular | rows | 40 |  |
| netflix | panel | rows | 7320 |  |
| unsplash_api | arms | n_arms | 40 |  |
| unsplash_api | panel | rows | 1200 |  |
| unsplash_api | photo_stats | bad_rows | 0 |  |
| unsplash_api | photo_stats | rows_downloads_gt_views | 47 |  |
| unsplash_api | photo_stats | rows_kept | 1200 |  |
| unsplash_api | photo_stats | rows_raw | 1200 |  |
| unsplash_api | photo_stats | rows_zero_views | 14 |  |
| unsplash_api | photos | rows_raw | 40 |  |
| unsplash_api | reward | smoothing_pseudo_views | 10 |  |
| unsplash_lite | arms | left_censored_first_day | 2376 |  |
| unsplash_lite | arms | n_arms | 23501 |  |
| unsplash_lite | arms | photos_without_conversions | 1499 |  |
| unsplash_lite | collections | rows_clean | 2.20517e+06 |  |
| unsplash_lite | colors | rows_clean | 245677 |  |
| unsplash_lite | conversions | distinct_photos | 23501 |  |
| unsplash_lite | conversions | max_date |  | 2025-12-31 |
| unsplash_lite | conversions | min_date |  | 2025-01-01 |
| unsplash_lite | conversions | orphan_rows | 0 |  |
| unsplash_lite | conversions | rows_raw | 6.00212e+06 |  |
| unsplash_lite | keywords | rows_clean | 909055 |  |
| unsplash_lite | panel | photo_day_rows | 1.29724e+06 |  |
| unsplash_lite | photos | bad_rows | 0 |  |
| unsplash_lite | photos | rows_clean | 25000 |  |
| unsplash_lite | photos | rows_raw | 25000 |  |

## Reward formulas used

- **KuaiRand-Pure**: `click_rate(impressions, clicks, smoothing=0, cap=1.0)` → daily author-level click rate per recommendation-log impression (`events/exposure`). Standard feed and randomized-exposure intervention logs are separate instances (`kuairand:standard`, `kuairand:random`); `n_cum` is cumulative author impressions, and `age_offset` is a proxy from earliest uploaded video date (all arms left-censored at the observation-window start).
- **Netflix**: `reward` is `peak_normalized_rate(weekly_views, arm_max_weekly_views)` (bounded [0,1] time-retention proxy). Diagnostic `completion_rate` is in `netflix_weekly`; note Netflix defines views = hours/runtime, so it is ~1 by construction. `runtime=0` rows flagged.
- **Unsplash API**: `compute_reward(daily_views, downloads=daily_downloads, smoothing=10, prior_rate=arm_lifetime_rate, cap=1.0)`; raw ratio is `events / exposure`. Rows with `downloads > views` flagged and excluded from `reward`.
- **Unsplash Lite**: `reward = daily_search_conversions / lifetime_stats_views` (`compute_reward(..., conversions=n, smoothing=0, cap=1.0)`); sparse photo-day panel; lifetime `stats_downloads/stats_views` in `arms.lifetime_reward`.
