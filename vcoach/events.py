"""Locate kill/death events in a clip from killfeed own-row appearances."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2

from .killfeed import own_rows


@dataclass
class Event:
    kind: str     # kill | death
    t: float      # seconds, first frame the killfeed row appeared
    frame: int


def iter_frames(path: str, step: int = 1, t0: float = 0.0, t1: float | None = None):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    if t0:
        i = int(t0 * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    end = int(t1 * fps) if t1 else None
    while True:
        if end is not None and i > end:
            break
        if (i % step) == 0:
            ok, f = cap.read()
            if not ok:
                break
            yield i, i / fps, f
        elif not cap.grab():
            break
        i += 1
    cap.release()


def find_events(
    path: str,
    step: int = 2,
    persist: int = 3,
    drop_sec: float = 1.0,
) -> tuple[list[Event], list[dict]]:
    """Scan clip at fps/step. Debounced per-kind row count.

    When an older row above fades out, Valorant slides remaining rows UP (row idx decreases)
    with a brief ~0.1-0.4s transition where HSV detection drops to 0.
    To avoid double-counting a single kill as multiple kills:
      - lowering `stable[k]` requires the lower count to persist for `drop_sec` seconds, AND
      - if a row re-appears within `drop_sec` at a smaller row index, treat it as the same row sliding up.
    """
    events: list[Event] = []
    trace = []
    stable = {"kill": 0, "death": 0}
    cand = {"kill": [0, 0, None], "death": [0, 0, None]}   # value, hits, (frame, t) of first hit
    drop_since = {"kill": None, "death": None}
    last_seen = {"kill": (None, []), "death": (None, [])}  # (last_t, sorted row indices)

    for i, t, f in iter_frames(path, step=step):
        rows = own_rows(f)
        by_kind = {
            "kill": sorted(r.idx for r in rows if r.kind == "kill"),
            "death": sorted(r.idx for r in rows if r.kind == "death"),
        }
        cnt = {"kill": len(by_kind["kill"]), "death": len(by_kind["death"])}
        trace.append({"t": round(t, 3), **cnt})

        for k in ("kill", "death"):
            c = cand[k]
            cur = cnt[k]
            if cur == stable[k]:
                c[:] = [cur, 0, None]
                drop_since[k] = None
                if cur > 0:
                    last_seen[k] = (t, by_kind[k])
                continue

            if cur < stable[k]:
                # Require sustained absence (drop_sec) before lowering stable count.
                c[:] = [cur, 0, None]
                if drop_since[k] is None:
                    drop_since[k] = t
                elif t - drop_since[k] >= drop_sec:
                    stable[k] = cur
                    drop_since[k] = None
                continue

            # cur > stable[k]: potential new event
            drop_since[k] = None
            if c[0] == cur:
                c[1] += 1
            else:
                c[:] = [cur, 1, (i, t)]

            if c[1] >= persist:
                ev_frame, ev_t = c[2]
                prev_t, prev_idxs = last_seen[k]
                # Guard against a row sliding upward after a gap longer than drop_sec?
                # (Already prevented by drop_sec, plus skip exact same count if prev_t within 1.2s & moved up.)
                slid_up = (
                    prev_t is not None
                    and (ev_t - prev_t) < 1.2
                    and prev_idxs
                    and by_kind[k]
                    and min(by_kind[k]) < min(prev_idxs)
                    and cur <= len(prev_idxs)
                )
                if not slid_up:
                    for _ in range(cur - stable[k]):
                        events.append(Event(k, round(ev_t, 3), ev_frame))
                stable[k] = cur
                last_seen[k] = (t, by_kind[k])
                c[:] = [cur, 0, None]

    events.sort(key=lambda e: e.t)
    return events, trace


def events_json(events: list[Event]) -> list[dict]:
    return [asdict(e) for e in events]
