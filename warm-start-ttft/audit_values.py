#!/usr/bin/env python3
"""Recompute the P50 TTFT comparisons in Figure 9 and Section 5.5."""
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median


PUBLISHED_MS = {
    "full_3840": {"bulk_async": 113.19, "layerwise_async": 126.54, "layerwise_aiv": 118.99},
    "full_6912": {"layerwise_async": 192.75, "layerwise_aiv": 167.88},
    "suffix_128": {"bulk_async": 388.87, "layerwise_aiv": 369.09},
    "cross_layer_6912": {"bulk_async": 159.77, "one_aiv": 141.53},
}


def medians():
    samples = defaultdict(dict)
    positions = defaultdict(set)
    with Path(__file__).with_name("data").joinpath("samples.tsv").open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            case, policy = row["case"], row["policy"]
            assert policy in PUBLISHED_MS[case]
            round_id = int(row["round"])
            position = int(row["position"])
            latency = float(row["ttft_ms"])
            assert isfinite(latency) and latency > 0
            assert 1 <= position <= 3 and position not in positions[case, round_id]
            positions[case, round_id].add(position)
            assert round_id not in samples[case, policy]
            samples[case, policy][round_id] = latency
    result = {}
    for case, policies in PUBLISHED_MS.items():
        result[case] = {}
        for policy, expected_ms in policies.items():
            trials = samples[case, policy]
            assert set(trials) == set(range(1, 13)), (case, policy)
            result[case][policy] = median(trials.values())
            assert round(result[case][policy], 2) == expected_ms, (case, policy)
    return result


if __name__ == "__main__":
    print("case\tpolicy\tp50_ttft_ms")
    for case, policies in medians().items():
        for policy, p50 in policies.items():
            print(f"{case}\t{policy}\t{p50:.2f}")
