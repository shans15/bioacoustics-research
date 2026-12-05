"""Stage 2: build the one frozen window table ``data/processed/windows.parquet``.

Thin CLI. Created once and never edited (CLAUDE.md section 2.1). Runs annotation
merge -> event windows -> background sampling -> grouped splits -> schema.validate.
"""

from __future__ import annotations

import argparse

import pandas as pd

from dislib.config import load_config
from dislib.data import annotations, schema, splits, windows
from dislib.paths import get_paths
from dislib.utils.logging import get_logger

log = get_logger("s2_windows")


def main() -> None:
    """Assemble and validate the frozen window table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="path to configs/data.yaml")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = get_paths().ensure()
    if paths.windows_parquet.exists() and not args.force:
        log.info("windows.parquet exists; use --force to rebuild. Skipping.")
        return

    ann = annotations.load_annotations(paths.meta / "Annotations.csv")
    events = annotations.merge_events(ann)
    win = windows.build_event_windows(events, cfg["window"]["length_s"])
    bg = windows.sample_background_windows(
        events,
        cfg["strong_providers"],
        cfg["window"]["background_per_strong_provider"],
        window_length_s=cfg["window"]["length_s"],
    )
    table = pd.concat([win, bg], ignore_index=True)

    # Balance dominant classes: seeded per-class random subsample applied AFTER
    # windowing (configs/data.yaml select.per_class_cap; e.g. humpback -> 25k).
    sel = cfg.get("select") or {}
    cap = sel.get("per_class_cap") or {}
    if cap:
        seed = int(sel.get("seed", 0))
        table = pd.concat(
            [
                g.sample(n=cap[lbl], random_state=seed)
                if lbl in cap and len(g) > cap[lbl]
                else g
                for lbl, g in table.groupby("label", sort=False)
            ],
            ignore_index=True,
        )

    table = splits.assign_splits(
        table,
        hidden_classes=list(cfg["hidden_classes"].values()),
        heldout_provider=cfg["heldout_provider"],
    )
    schema.validate(table)
    table.to_parquet(paths.windows_parquet)
    log.info("wrote %d windows -> %s", len(table), paths.windows_parquet)


if __name__ == "__main__":
    main()
