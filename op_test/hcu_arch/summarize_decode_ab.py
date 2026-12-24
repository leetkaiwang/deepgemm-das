"""Validate C256 decode logs and report the median of round medians."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median


def summarize(path, *, groups=None, rounds=None, iterations=None):
    log = path.read_text()
    ep = int(re.search(r"^C256 EP(\d+) ", log, re.M)[1])
    cases = re.findall(r"^cases (\d+)/(\d+) OK \(check_skipped=0\)", log, re.M)
    if len(cases) != 1 or cases[0][0] != cases[0][1]:
        raise ValueError(f"{path}: require completed reference checks")
    trials = int(cases[0][0])
    if trials < 1 or (groups is not None and groups != trials):
        raise ValueError(f"{path}: unexpected worker group count")
    ranks = Counter(map(int, re.findall(r"test rank (\d+) PASS", log)))
    if ranks != Counter({r: trials for r in range(ep)}):
        raise ValueError(f"{path}: incomplete rank checks")
    checks = re.findall(r"^\[decode-check\] rank=0 pass=1 impl=(\w+) ", log, re.M)
    if checks != ["original", "opt"] * trials:
        raise ValueError(f"{path}: missing kernel trace checks")
    blocks = re.findall(r"^\[c256-compare\] bit_exact=1 ranks=(\d+) (?:pairs|replays)=(\d+) ", log, re.M)
    records = [json.loads(line.split(" ", 1)[1]) for line in log.splitlines()
               if line.startswith("[c256-events] ")]
    declared = re.findall(r"^\[c256-rounds\] rounds=(\d+) iterations=(\d+) ", log, re.M)
    if declared:
        if len(declared) != trials or len(set(declared)) != 1:
            raise ValueError(f"{path}: missing or inconsistent round counts")
        reported_rounds, reported_iters = map(int, declared[0])
        if iterations is None:
            iterations = reported_iters
        if iterations != reported_iters:
            raise ValueError(f"{path}: unexpected replay count")
    else:
        # Older logs have one graph pair per fresh worker group.
        reported_rounds = 1
    if rounds is not None and reported_rounds != rounds:
        raise ValueError(f"{path}: unexpected rounds per worker group")
    total = trials * reported_rounds
    if not total or len(blocks) != total or len(records) != 2 * total:
        raise ValueError(f"{path}: incomplete comparison")
    samples = {"original": [], "opt": []}
    for i, (nranks, count) in enumerate(blocks):
        for j, impl in enumerate(samples):
            result = records[2 * i + j]
            times = result["max_rank_ms"]
            if (int(nranks) != ep or not result["graph"] or result["impl"] != impl or
                    len(times) != int(count) or len(times) != result["iterations"] or
                    (iterations is not None and len(times) != iterations) or
                    not times or not all(math.isfinite(ms) and ms > 0 for ms in times)):
                raise ValueError(f"{path}: invalid event data for {impl}, round {i+1}")
            samples[impl].append(times)
    medians = {name: [median(r) for r in runs] for name, runs in samples.items()}
    result = {name: median(values) for name, values in medians.items()}
    modes = {record.get("timing", "legacy") for record in records}
    if len(modes) != 1 or not modes <= {"queued", "legacy"}:
        raise ValueError(f"{path}: inconsistent graph timing methods")
    print(f"{path.name}  EP{ep}  {total} rounds  {sum(map(len, samples['original']))} "
          f"{modes.pop()} replays per implementation  "
          f"latency reduction {100 * (1 - result['opt'] / result['original']):+.2f}%")
    for name, runs in samples.items():
        pooled = sorted(t for run in runs for t in run)
        p95 = pooled[math.ceil(0.95 * len(pooled)) - 1]
        values = ", ".join(f"{v*1000:.2f}" for v in medians[name])
        print(f"  {name:8} median of medians {result[name]*1000:7.2f} us  "
              f"rounds [{values}] us  pooled p95 {p95*1000:7.2f} us")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    for path in parser.parse_args().logs:
        summarize(path)
