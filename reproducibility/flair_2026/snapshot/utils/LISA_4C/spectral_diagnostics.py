"""Collect and summarize descriptive activations from spectral side modules."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


BAND_NAMES = {
    1: ("NIR",),
    2: ("Red", "NIR"),
    4: ("Red", "Green", "Blue", "NIR"),
}


def discover_spectral_probes(model) -> dict:
    """Locate one spectral-attention module and ordered fusion gates."""

    attention = None
    gates = []
    for name, module in model.named_modules():
        class_name = module.__class__.__name__
        if class_name == "SpectralChannelAttention" and attention is None:
            attention = module
        elif class_name == "GatedFusionModule":
            gates.append((name, module))
    return {"attention": attention, "gates": gates}


def capture_spectral_activations(probes: dict) -> dict | None:
    """Read activations produced by the most recent forward pass."""

    attention_module = probes.get("attention")
    if attention_module is None or not hasattr(attention_module, "current_attn"):
        return None
    attention = (
        attention_module.current_attn.detach().float().cpu().reshape(-1).tolist()
    )
    band_names = BAND_NAMES.get(len(attention))
    if band_names is None:
        band_names = tuple(f"Band-{index + 1}" for index in range(len(attention)))
    gates = []
    gate_names = []
    for name, module in probes.get("gates", []):
        if hasattr(module, "current_gate"):
            gate_names.append(name)
            gates.append(float(module.current_gate.detach().float().cpu().item()))
    return {
        "band_names": list(band_names),
        "attention_weights": [float(value) for value in attention],
        "fusion_gate_names": gate_names,
        "fusion_gate_means": gates,
    }


def _summarize_rows(rows: list[dict]) -> dict:
    attention = np.asarray([row["attention_weights"] for row in rows], dtype=np.float64)
    gates = np.asarray([row["fusion_gate_means"] for row in rows], dtype=np.float64)
    first = rows[0]
    return {
        "sample_count": len(rows),
        "band_names": first["band_names"],
        "attention_mean": attention.mean(axis=0).tolist(),
        "attention_std": attention.std(axis=0).tolist(),
        "fusion_gate_names": first["fusion_gate_names"],
        "fusion_gate_mean": gates.mean(axis=0).tolist() if gates.size else [],
        "fusion_gate_std": gates.std(axis=0).tolist() if gates.size else [],
    }


def summarize_spectral_activations(sample_results: list[dict]) -> dict | None:
    """Aggregate compatible activation records overall, by class, and domain."""

    usable = [
        row for row in sample_results
        if isinstance(row.get("spectral_activations"), dict)
    ]
    if not usable:
        return None
    activation_rows = [row["spectral_activations"] for row in usable]
    signature = (
        activation_rows[0]["band_names"],
        activation_rows[0]["fusion_gate_names"],
    )
    if any(
        (row["band_names"], row["fusion_gate_names"]) != signature
        for row in activation_rows[1:]
    ):
        raise ValueError("spectral activation records use inconsistent probes")

    by_class = defaultdict(list)
    by_domain = defaultdict(list)
    for sample in usable:
        activation = sample["spectral_activations"]
        by_class[str(sample["class"])].append(activation)
        by_domain[str(sample.get("source_domain") or "unspecified")].append(activation)
    return {
        "interpretation": (
            "descriptive internal activations; not causal feature-importance estimates"
        ),
        "overall": _summarize_rows(activation_rows),
        "per_class": {
            name: _summarize_rows(rows) for name, rows in sorted(by_class.items())
        },
        "per_domain": {
            name: _summarize_rows(rows) for name, rows in sorted(by_domain.items())
        },
    }
