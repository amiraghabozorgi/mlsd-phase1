"""DVC stage `stats`: the CTR-stats table, stats/day=YYYYMMDD/part.parquet, for each day in params.stats.days."""

import datetime
import shutil
import sys
from pathlib import Path

import polars as pl

from src.common.io import CLEAN_ROOT, STATS_ROOT, STATS_SCHEMA, day_dir, write_stats
from src.common.params import load_params, publisher_column
from ta_kit import RAW_COLUMNS
from ta_kit.drops import APP_SITE_ID


def compute_stats(clean_root: Path, day: int, key_types: list[str], publisher_col: str) -> pl.DataFrame:
    """The stats used for scoring `day`: one row per (key_type, key), counted over every clean day before `day`."""
    paths = [
        path
        for path in sorted(clean_root.glob("day=*/part.parquet"))
        if int(path.parent.name.removeprefix("day=")) < day
    ]
    if not paths or not key_types:
        return pl.DataFrame(schema=STATS_SCHEMA)

    history = pl.scan_parquet(paths, hive_partitioning=False).filter(pl.col("day") < day)
    counts = [pl.len().cast(pl.Int64).alias("imps"), pl.col("click").sum().alias("clicks")]
    tables = []
    for key_type in dict.fromkeys(key_types):
        if key_type == "global":
            totals = history.select(pl.lit("all").alias("key"), *counts)
        else:
            column = publisher_col if key_type == "publisher" else key_type
            if column != "hour_of_day" and (column not in RAW_COLUMNS or column == "click"):
                raise ValueError(f"unknown CTR stats key type: {key_type!r}")
            totals = history.group_by(pl.col(column).cast(pl.String).alias("key")).agg(*counts)
        tables.append(totals.with_columns(pl.lit(key_type).alias("key_type")))

    return (
        pl.concat(tables)
        .with_columns(pl.lit(day).alias("day"))
        .select(*STATS_SCHEMA)
        .cast(STATS_SCHEMA)
        .sort("key_type", "key")
        .collect(engine="streaming")
    )


def days_before(first: int, end: int) -> list[int]:
    """Every calendar day from `first` up to, not including, `end`, all YYYYMMDD."""
    first_date, end_date = (datetime.datetime.strptime(str(day), "%Y%m%d") for day in (first, end))
    dates = [first_date + datetime.timedelta(days=n) for n in range((end_date - first_date).days)]
    return [int(date.strftime("%Y%m%d")) for date in dates]


def build_stats(clean_root: Path, stats_root: Path, params: dict) -> None:
    """Writes the stats for every day in params.stats.days, replacing stats_root."""
    stats_days = params["stats"]["days"]
    # Each stats day counts every day before it, so the clean days must start before the first stats day and have no
    # gap up to the last one; otherwise the counts come out short.
    clean_days = sorted(int(path.name.removeprefix("day=")) for path in clean_root.glob("day=*"))
    if len(clean_days) == 0 or clean_days[0] >= stats_days[0]:
        sys.exit(f"{clean_root}: no clean day before {stats_days[0]}, the first day in params.stats.days")
    missing = sorted(set(days_before(first=clean_days[0], end=max(stats_days))) - set(clean_days))
    if len(missing) > 0:
        sys.exit(f"{clean_root}: clean days {missing} are missing; is every day of the drop in RAW_DIR?")
    publisher_col = publisher_column(params)
    # Use the same traffic marker as the downloader on the earliest history partition.
    history_day = clean_days[0]
    history_file = day_dir(root=clean_root, day=history_day) / "part.parquet"
    expected_app = params["slice"] == "app"
    is_app = pl.col("site_id").eq(APP_SITE_ID)
    if pl.scan_parquet(history_file, hive_partitioning=False).select(is_app.ne(expected_app).any()).collect().item():
        sys.exit(f"{history_file} contains a different traffic slice: is `slice` in params.yaml correct?")
    shutil.rmtree(stats_root, ignore_errors=True)
    for day in stats_days:
        stats = compute_stats(
            clean_root=clean_root,
            day=day,
            key_types=params["stats"]["key_types"],
            publisher_col=publisher_col,
        )
        write_stats(day=day, stats=stats, root=stats_root)
        print(f"stats for {day}: {stats.height} keys")


if __name__ == "__main__":
    build_stats(clean_root=CLEAN_ROOT, stats_root=STATS_ROOT, params=load_params())
