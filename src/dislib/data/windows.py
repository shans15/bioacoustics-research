"""Turn events into fixed 5 s windows and sample background windows.

Stage 2 logic. The owner implements this (CLAUDE.md section 9).

Data trap (section 10): background windows may be sampled only from STRONG
providers — weakly annotated providers may contain unlabeled calls.
"""

from __future__ import annotations

import pandas as pd


def _window_row(ev: pd.Series, w_start: float, w_end: float) -> dict:
    """Build one partial window row from an event and a [w_start, w_end] span."""
    stem = str(ev["soundfile"]).rsplit(".", 1)[0]
    start_ms = int(round(w_start * 1000))
    # label is appended for uniqueness: two labels can centre a window at the same
    # start_ms (same lesson as event_id). schema.validate re-checks window_id uniqueness.
    return {
        "window_id": f"{ev['provider']}_{stem}_{start_ms}_{ev['label']}",
        "gcs_key": ev["gcs_key"],
        "start_s": w_start,
        "end_s": w_end,
        "label": ev["label"],
        "event_id": ev["event_id"],
        "provider": ev["provider"],
        "deployment": ev["deployment"],
        "orig_sr": ev["orig_sr"],
        "annotation_strength": ev["annotation_strength"],
    }


def build_event_windows(
    events: pd.DataFrame,
    window_length_s: float = 5.0,
) -> pd.DataFrame:
    """Create one or more fixed-length windows centred on each event.

    Rules:
        - Short event (duration <= ``window_length_s``): one window centred on the
          event, left-clamped to t=0. The right edge past end-of-file is padded later
          by the audio loader (file duration is unknown here).
        - Long event (duration > ``window_length_s``): tiled non-overlapping windows
          covering the event span.
        - Dedup: within each ``(soundfile, label)`` group, events whose centre already
          falls inside the last emitted window are skipped (the box->window collapse).

    Args:
        events: Merged events (see :func:`dislib.data.annotations.merge_events`).
        window_length_s: Window length in seconds.

    Returns:
        Partial window rows (no split / hidden flags yet) with ``window_id``,
        ``gcs_key``, ``start_s``, ``end_s``, ``label``, ``event_id``, ``provider``,
        ``deployment``, ``orig_sr``, ``annotation_strength``.
    """
    L = window_length_s
    half = L / 2.0
    rows: list[dict] = []

    for _key, grp in events.groupby(["soundfile", "label"], sort=False):
        grp = grp.sort_values(["start_s", "end_s"])
        covered_end = float("-inf")

        for _, ev in grp.iterrows():
            start, end = ev["start_s"], ev["end_s"]
            if (end - start) <= L:
                centre = (start + end) / 2.0
                if centre <= covered_end:  # already represented -> dedup
                    continue
                w_start = max(0.0, centre - half)
                rows.append(_window_row(ev, w_start, w_start + L))
                covered_end = w_start + L
            else:
                # long event: tile the whole span in non-overlapping windows
                t = start
                while t < end:
                    rows.append(_window_row(ev, t, t + L))
                    t += L
                covered_end = max(covered_end, t)

    out = pd.DataFrame(rows)
    assert out["window_id"].is_unique, "duplicate window_id"
    return out.reset_index(drop=True)


def sample_background_windows(
    events: pd.DataFrame,
    strong_providers: list[str],
    n_per_provider: int,
    window_length_s: float = 5.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Sample ``background`` windows from strong providers only.

    Args:
        events: Merged events, used to avoid overlapping real calls.
        strong_providers: Providers safe to sample background from.
        n_per_provider: Target background windows per strong provider.
        window_length_s: Window length in seconds.
        seed: RNG seed.

    Returns:
        Background window rows with ``label == "background"``.

    Raises:
        NotImplementedError: Always — owner implements in stage 2.
    """
    raise NotImplementedError("TODO(stage2): background sampling from strong providers only")
