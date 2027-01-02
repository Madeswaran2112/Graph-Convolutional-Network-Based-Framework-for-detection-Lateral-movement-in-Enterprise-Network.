"""Replay recorded, labelled flows through a trained GCN as if they were arriving now.

This is a replay, not live capture. It plays only the held-out test period of the data the
checkpoint was trained on, and each scoring tick sees only flows that have already arrived.
Features come from `build_sliding_window_snapshots`, the same code used in training.

A flow "arrives" at its recorded start time. A real NetFlow exporter would send it when it ends.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import lateral_movement_gcn_advanced as lm

_QUIET = logging.getLogger("live_replay")
_QUIET.setLevel(logging.WARNING)


@dataclass
class ReplayDataset:
    """Chronological flows, plus where the held-out test period begins."""

    flows: pd.DataFrame
    ext_nodes: Set[str]
    test_start: float
    source: str

    def start_before_first_attack(self, stride: float, lead_sec: float = 30.0) -> float:
        """Time on the scoring grid at least `lead_sec` before the first held-out attack."""
        ts = self.flows["timestamp_s"].values
        attack_ts = ts[(ts >= self.test_start) & (self.flows["label"].values == 1)]
        if len(attack_ts) == 0:
            return self.test_start
        steps = math.floor((float(attack_ts[0]) - lead_sec - self.test_start) / stride)
        return self.test_start + max(0, steps) * stride


def load_replay_dataset(cfg: lm.PipelineConfig, base_dir: Path) -> ReplayDataset:
    """Reload the data a checkpoint was trained on and find its held-out test period."""
    if cfg.synthetic:
        mode, path = "synthetic", None
        source = f"Synthetic testbed (seed {cfg.seed})"
    else:
        name = Path(cfg.csv_path).name if cfg.csv_path else lm.V3_PREFERRED_CSVS[0]
        candidates = [base_dir / cfg.csv_path] if cfg.csv_path else []
        for root in (base_dir.parent / "dataset", base_dir / "dataset"):
            candidates += sorted(root.rglob(name)) if root.exists() else []
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            raise FileNotFoundError(f"Could not find {name}, which this checkpoint was trained on.")
        mode, path = "csv", str(found.resolve())
        source = f"{name} (first {cfg.nrows:,} rows)" if cfg.nrows and cfg.nrows > 0 else name

    df, _ = lm.load_and_normalize_netflow(mode, path, None, cfg, _QUIET)
    df, ext_nodes = lm.apply_external_aggregation(df, cfg.external_agg, _QUIET)
    buf = cfg.resolved_buffer_sec()
    _, t_val_end, _ = lm.compute_chronological_boundaries(
        df["timestamp_s"].values, cfg.train_ratio, cfg.val_ratio, buf
    )
    return ReplayDataset(df, ext_nodes, t_val_end + buf, source)


class _History:
    """Keeps only the past flows that can still change a feature.

    `is_new_pair` and `novelty` need the first flow of each (src, dst, port). `cold_start` needs
    each host's first three active time bins. Everything else can be dropped.
    """

    def __init__(self, stride: float) -> None:
        self.stride = stride
        self.rows: List[int] = []
        self._triples: Set[Tuple[str, str, int]] = set()
        self._host_bins: Dict[str, Set[int]] = {}

    def add(self, flows: pd.DataFrame, lo: int, hi: int) -> None:
        part = flows.iloc[lo:hi]
        for i, t, s, d, p in zip(
            range(lo, hi), part["timestamp_s"], part["src_ip"], part["dst_ip"], part["dst_port"]
        ):
            keep = (s, d, p) not in self._triples
            self._triples.add((s, d, p))
            time_bin = math.floor(t / self.stride)
            for host in (s, d):
                bins = self._host_bins.setdefault(host, set())
                if len(bins) < 3 and time_bin not in bins:
                    bins.add(time_bin)
                    keep = True
            if keep:
                self.rows.append(i)


class ReplayEngine:
    """Simulated clock that scores the trailing window every stride, using arrived flows only."""

    def __init__(
        self, dataset: ReplayDataset, bundle: Dict[str, Any], threshold: float, start: Optional[float] = None
    ) -> None:
        cfg = bundle["cfg"]
        self.dataset = dataset
        self.bundle = bundle
        self.threshold = float(threshold)
        self.window = max(cfg.window_sec, 1.0)
        self.stride = max(cfg.stride_sec, 0.5)
        self.start = dataset.test_start if start is None else float(start)

        self._ts = dataset.flows["timestamp_s"].values
        self.labels = dataset.flows["label"].values
        self.first = int(np.searchsorted(self._ts, self.start, side="left"))
        self.t_end = float(self._ts[-1])
        n = len(self._ts)
        self.scores = np.full(n, np.nan)  # peak score over the windows seen so far
        self.alerted_at = np.full(n, np.nan)  # replay time of each flow's first alert

        self.now = self.start
        self._ticks = 0
        self.last_tick_ms = 0.0
        self._history = _History(self.stride)
        self._evicted = 0
        self._wall: Optional[float] = None

    # --- clock ---

    @property
    def playing(self) -> bool:
        return self._wall is not None

    @property
    def finished(self) -> bool:
        return self.start + self._ticks * self.stride > self.t_end

    def play(self) -> None:
        if not self.finished:
            self._wall = time.monotonic()

    def pause(self) -> None:
        self._wall = None

    def sync(self, speed: float) -> None:
        """Move the replay clock forward by the real time elapsed, multiplied by `speed`."""
        if self._wall is None:
            return
        wall = time.monotonic()
        elapsed, self._wall = wall - self._wall, wall
        self.advance_to(self.now + elapsed * speed)
        if self.finished:
            self.pause()

    def advance_to(self, now: float) -> None:
        """Run every scoring tick due by replay time `now`."""
        while not self.finished and self.start + (self._ticks + 1) * self.stride <= now:
            self._ticks += 1
            self._score_window(self.start + self._ticks * self.stride)
        self.now = self.start + self._ticks * self.stride if self.finished else now

    # --- scoring ---

    def _score_window(self, w_end: float) -> None:
        t0 = time.perf_counter()
        w_start = w_end - self.window
        lo = int(np.searchsorted(self._ts, w_start, side="left"))
        hi = int(np.searchsorted(self._ts, w_end, side="left"))
        if lo > self._evicted:
            self._history.add(self.dataset.flows, self._evicted, lo)
            self._evicted = lo
        if hi == lo:
            return

        ids = np.concatenate([np.asarray(self._history.rows, dtype=np.int64), np.arange(lo, hi)])
        visible = self.dataset.flows.iloc[ids].reset_index(drop=True)
        # Shift by whole strides so w_start falls in [0, stride). Time bins keep their meaning, and
        # the boundaries below make the training code build exactly one window.
        shift = math.floor(w_start / self.stride) * self.stride
        visible["timestamp_s"] -= shift
        rel = w_start - shift
        cfg = self.bundle["cfg"]
        snaps = lm.build_sliding_window_snapshots(
            visible,
            cfg,
            self.bundle["role_map"],
            self.dataset.ext_nodes,
            t_train_end=0.0,
            t_val_end=rel - cfg.resolved_buffer_sec(),
            t_max=rel + self.window,
            logger=_QUIET,
        )["test"]
        if not snaps:
            return
        snap = snaps[0]
        data = snap.data
        data.x = self._scale(self.bundle["node_scaler"], snap.raw_node_features)
        data.flow_edge_attr = self._scale(self.bundle["edge_scaler"], snap.raw_edge_features)
        with torch.no_grad():
            probs = F.softmax(self.bundle["model"](data.to(self.bundle["device"])), dim=-1)[:, 1].cpu().numpy()

        flow_ids = ids[snap.flow_indices]
        keep = flow_ids >= self.first
        flow_ids, probs = flow_ids[keep], probs[keep]
        self.scores[flow_ids] = np.fmax(self.scores[flow_ids], probs)
        new = flow_ids[(probs >= self.threshold) & np.isnan(self.alerted_at[flow_ids])]
        self.alerted_at[new] = w_end
        self.last_tick_ms = (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def _scale(scaler: Any, raw: np.ndarray) -> torch.Tensor:
        clean = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.from_numpy(scaler.transform(clean).astype(np.float32))

    # --- results ---

    def stats(self) -> Dict[str, int]:
        scored = ~np.isnan(self.scores)
        alert = ~np.isnan(self.alerted_at)
        attack = self.labels == 1
        arrived = int(np.searchsorted(self._ts, self.now, side="right")) - self.first
        return {
            "arrived": max(0, arrived),
            "scored": int(scored.sum()),
            "alerts": int(alert.sum()),
            "attacks": int((scored & attack).sum()),
            "caught": int((alert & attack).sum()),
            "false_alarms": int((alert & ~attack).sum()),
        }

    def _table(self, ids: np.ndarray) -> pd.DataFrame:
        out = self.dataset.flows.iloc[ids][
            ["timestamp_s", "src_ip", "dst_ip", "dst_port", "label", "attack_type"]
        ].copy()
        out["score"] = self.scores[ids]
        out["alerted_at"] = self.alerted_at[ids]
        out["delay_s"] = out["alerted_at"] - out["timestamp_s"]
        return out

    def alerts(self) -> pd.DataFrame:
        """All alerts so far, newest first."""
        ids = np.flatnonzero(~np.isnan(self.alerted_at))
        return self._table(ids[np.lexsort((-ids, -self.alerted_at[ids]))])

    def recent(self, seconds: float) -> pd.DataFrame:
        """Scored flows from the last `seconds` of replay time."""
        return self._table(np.flatnonzero(~np.isnan(self.scores) & (self._ts >= self.now - seconds)))
