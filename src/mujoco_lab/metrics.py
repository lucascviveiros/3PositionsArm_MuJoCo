"""Metrics collection and export for repeatable simulation experiments."""

from __future__ import annotations

import csv
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

from .model import contact_force_norm


@dataclass
class MetricSample:
    time: float
    position_error: float
    speed: float
    contact_force: float
    contacts: int


class MetricsRecorder:
    """Record end-effector, motion and contact metrics at simulation steps."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, max_samples: int | None = None):
        self.model = model
        self.data = data
        self.samples: list[MetricSample] | deque[MetricSample]
        self.samples = [] if max_samples is None else deque(maxlen=max_samples)

    def record(self, target_pos: np.ndarray | None = None) -> MetricSample:
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "EEF")
        position = self.data.site_xpos[site_id]
        error = 0.0 if target_pos is None else float(np.linalg.norm(position - target_pos))
        sample = MetricSample(
            time=float(self.data.time),
            position_error=error,
            speed=float(np.linalg.norm(self.data.qvel[:7])),
            contact_force=contact_force_norm(self.model, self.data),
            contacts=int(self.data.ncon),
        )
        self.samples.append(sample)
        return sample

    def summary(self) -> dict[str, float | int]:
        if not self.samples:
            return {"samples": 0}
        errors = np.array([sample.position_error for sample in self.samples])
        forces = np.array([sample.contact_force for sample in self.samples])
        return {
            "samples": len(self.samples),
            "duration": self.samples[-1].time,
            "max_position_error": float(errors.max()),
            "mean_position_error": float(errors.mean()),
            "max_contact_force": float(forces.max()),
            "max_contacts": max(sample.contacts for sample in self.samples),
        }

    def export_csv(self, path: Path | str) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(asdict(self.samples[0]).keys()) if self.samples else ["time"])
            writer.writeheader()
            writer.writerows(asdict(sample) for sample in self.samples)
        return output

    def export_summary(self, path: Path | str) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.summary(), indent=2), encoding="utf-8")
        return output

