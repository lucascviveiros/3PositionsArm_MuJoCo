"""Metric plots for experiment reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from .metrics import MetricsRecorder


def export_metrics_plot(metrics: MetricsRecorder, path: Path | str) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    time = [sample.time for sample in metrics.samples]
    errors = [sample.position_error for sample in metrics.samples]
    forces = [sample.contact_force for sample in metrics.samples]
    contacts = [sample.contacts for sample in metrics.samples]

    figure, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(time, errors, color="#3b82f6", linewidth=1.2)
    axes[0].set_ylabel("EEF error (m)")
    axes[1].plot(time, forces, color="#ef4444", linewidth=1.2)
    axes[1].set_ylabel("Contact force")
    axes[2].plot(time, contacts, color="#22c55e", linewidth=1.2)
    axes[2].set_ylabel("Contacts")
    axes[2].set_xlabel("Simulation time (s)")
    figure.suptitle("MuJoCo Physics Lab metrics")
    figure.tight_layout()
    figure.savefig(output, dpi=140)
    plt.close(figure)
    return output

