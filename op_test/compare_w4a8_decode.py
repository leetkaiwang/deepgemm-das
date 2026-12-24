"""Compare original and default gfx938 W4A8 decode with queued HIP graph replays."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from hcu_arch.summarize_decode_ab import summarize


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=HERE / "hcu_arch/results/dispatch-wave6/two-case")
    parser.add_argument("--output", type=Path, help="New directory for event logs (default: temporary directory)")
    parser.add_argument("--warmup", type=int, default=10, help="Untimed graph replays per implementation")
    parser.add_argument("--rounds", type=int, default=3, help="Graph captures per implementation in each worker group")
    parser.add_argument("--iterations", type=int, default=160, help="Timed replays per implementation per round")
    parser.add_argument("--repeats", type=int, default=1, help="Fresh worker groups per case")
    args = parser.parse_args()
    if min(args.warmup, args.rounds, args.iterations, args.repeats) < 1:
        parser.error("warmup, rounds, iterations and repeats must be positive")
    cases = ("average", "heavy")
    for case in cases:
        if not (args.fixtures / f"{case}.npz").is_file():
            parser.error(f"Missing {case}.npz in {args.fixtures}")
    output = args.output or Path(tempfile.mkdtemp(prefix="w4a8-graphs-"))
    if args.output:
        output.mkdir(parents=True)
    print(f"Logs in {output.resolve()}", flush=True)
    port = int(os.environ.get("MASTER_PORT", "36240"))
    for ep in (8, 16):
        for case in cases:
            path = output / f"ep{ep}-{case}.out"
            port += 1
            env = dict(os.environ, HIP_VISIBLE_DEVICES=",".join(map(str, range(ep))),
                       MASTER_PORT=str(port), DG_W4A8_FAST_MATH="1", W4A8_FAIL_FAST="1",
                       W4A8_CSV_DIR=str(output.resolve()))
            cmd = [sys.executable, str(HERE / "run_c256_w4a8_decode.py"), str(ep),
                   str(args.fixtures / f"{case}.npz"), "--graph", "--impl", "compare",
                   "--warmup", str(args.warmup), "--iterations", str(args.iterations),
                   "--rounds", str(args.rounds), "--repeats", str(args.repeats)]
            print(f"EP{ep} {case}, {args.repeats} worker group(s), {args.rounds} rounds × {args.iterations} queued replays per implementation", flush=True)
            with path.open("x") as log:
                result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(f"EP{ep} {case} failed, see {path}")
            summarize(path, groups=args.repeats, rounds=args.rounds, iterations=args.iterations)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
