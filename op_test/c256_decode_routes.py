"""Prepare and validate raw C256 VERIFY routes for the gfx938 W4A8 test."""
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SOURCE_RANKS = 8
SOURCE_ROWS = 192
EXPERTS = 384
TOPK = 6
TOTAL_ROWS = SOURCE_RANKS * SOURCE_ROWS
SHAPE = (5120, 2304, TOPK, EXPERTS)


@dataclass(frozen=True)
class RouteCase:
    ids: np.ndarray
    weights: np.ndarray
    expert_counts: np.ndarray
    sample: int
    layer: int

    def shards(self, ep):
        if ep not in (8, 16):
            raise ValueError(f"C256 replay supports EP8 and EP16, got EP{ep}")
        return (self.ids.reshape(ep, TOTAL_ROWS // ep, TOPK),
                self.weights.reshape(ep, TOTAL_ROWS // ep, TOPK))

    def traffic(self, ep):
        ids, _ = self.shards(ep)
        owners = ids // (EXPERTS // ep)
        return np.stack([np.bincount(row.ravel(), minlength=ep) for row in owners])

    def digest(self):
        return hashlib.sha256(self.ids.astype("<i2").tobytes()
                              + self.weights.astype("<f4").tobytes()).hexdigest()


def load_case(path):
    with np.load(path, allow_pickle=False) as source:
        case = RouteCase(source["expert_ids"], source["routing_weights"],
                         source["by_expert"], int(source["sample"]), int(source["layer"]))
        expected_traffic = source["ep8_traffic"]
    shape = (SOURCE_RANKS, SOURCE_ROWS, TOPK)
    if case.ids.shape != shape or case.weights.shape != shape:
        raise ValueError(f"C256 fixture must contain IDs and weights of shape {shape}")
    if case.ids.dtype != np.int16 or np.any(case.ids < 0) or np.any(case.ids >= EXPERTS):
        raise ValueError("Invalid C256 expert IDs")
    if case.weights.dtype != np.float32 or not np.isfinite(case.weights).all():
        raise ValueError("Invalid C256 router weights")
    if not np.array_equal(np.bincount(case.ids.ravel(), minlength=EXPERTS), case.expert_counts):
        raise ValueError("Routes do not match exported expert counts")
    if not np.array_equal(case.traffic(8), expected_traffic):
        raise ValueError("Routes do not match exported EP8 traffic")
    return case


def prepare_case(export, sample, layer, destination):
    with np.load(export / "c256_routes.npz", allow_pickle=False) as src:
        ids = src["expert_ids"][sample, layer]
        weights = src["routing_weights"][sample, layer]
    with np.load(export / "c256_counts.npz", allow_pickle=False) as src:
        expert_counts = src["by_expert"][sample, layer]
        ep8_traffic = src["traffic_by_source_dest"][sample, layer]
    with destination.open("xb") as output:
        np.savez_compressed(output, expert_ids=ids, routing_weights=weights,
                            by_expert=expert_counts, ep8_traffic=ep8_traffic,
                            sample=sample, layer=layer)


def routing_metrics(counts):
    """Five load measures, one row per replay and layer."""
    if counts.ndim != 3 or counts.shape[-1] != EXPERTS:
        raise ValueError("Expected [sample, layer, 384] global expert counts")
    def busiest(ep):
        return counts.reshape(*counts.shape[:2], ep, -1).sum(-1).max(-1)
    return np.stack((counts.max(-1), busiest(8), busiest(16),
                     (counts > 0).sum(-1), ((counts + 15) // 16).sum(-1)), axis=-1)


def average_case(counts):
    """Closest observed case to the five feature means in standard deviation units."""
    metrics = routing_metrics(counts)
    std = metrics.std(axis=(0, 1))
    z = (metrics - metrics.mean(axis=(0, 1))) / np.where(std > 0, std, 1)
    distance = (z * z).sum(-1)
    return tuple(map(int, np.unravel_index(distance.argmin(), distance.shape)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="Handoff export directory")
    parser.add_argument("destination", type=Path, help="New .npz for one replay case")
    parser.add_argument("--case", choices=("average", "heavy", "median", "p95", "max"), default="median")
    args = parser.parse_args()
    if args.case == "average":
        with np.load(args.export / "c256_counts.npz", allow_pickle=False) as src:
            sample, layer = average_case(src["by_expert"])
    else:
        summary = json.loads((args.export / "summary.json").read_text())
        key = "max" if args.case == "heavy" else args.case
        selected = summary["example_cases_ranked_by_peak_recv_assignments"][key]
        sample, layer = selected["sample"], selected["layer"]
    prepare_case(args.export, sample, layer, args.destination)
    case = load_case(args.destination)
    print(f"{args.case} sample={case.sample} layer={case.layer} sha256={case.digest()}")
    for ep in (8, 16):
        traffic = case.traffic(ep)
        print(f"EP{ep} rows_per_rank={TOTAL_ROWS // ep} assignments={traffic.sum()} "
              f"remote={traffic.sum() - traffic.trace()} recv={traffic.sum(axis=0).tolist()}")


if __name__ == "__main__":
    main()
