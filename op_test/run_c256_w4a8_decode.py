"""Run one captured C256 case through only gfx938 W4A8 MLS Decode4W."""
import argparse
import os
from pathlib import Path

from c256_decode_routes import SHAPE, TOTAL_ROWS, load_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ep", type=int, choices=(8, 16))
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--smoke", action="store_true",
                        help="Check the executed kernel and finite output, skipping the numerical reference")
    parser.add_argument("--graph", action="store_true", help="Time HIP graph replay after the eager kernel check")
    parser.add_argument("--impl", choices=("original", "opt", "compare"),
                        default=os.environ.get("DG_W4A8_MLS_DECODE_IMPL") or "opt",
                        help="Decode4W kernel, or compare both with queued HIP graph replays")
    parser.add_argument("--repeats", type=int, help="Fresh worker groups (default 1 for compare, 3 otherwise)")
    parser.add_argument("--rounds", type=int, help="Rounds in the same worker group (compare only, default 3)")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations per implementation before timing")
    parser.add_argument("--iterations", type=int, default=160, help="Timed iterations per implementation per round")
    args = parser.parse_args()
    if args.repeats is None:
        args.repeats = 1 if args.impl == "compare" else 3
    if args.rounds is not None and args.impl != "compare":
        parser.error("--rounds requires --impl compare")
    if args.rounds is None:
        args.rounds = 3 if args.impl == "compare" else 1
    if min(args.repeats, args.rounds, args.iterations) < 1 or args.warmup < 0:
        parser.error("Require positive repeats, rounds and iterations, and nonnegative warmup")
    if args.impl == "compare" and not args.graph:
        parser.error("--impl compare requires --graph")
    case = load_case(args.fixture)
    traffic = case.traffic(args.ep)
    print(f"C256 EP{args.ep} sample={case.sample} layer={case.layer} "
          f"route_sha256={case.digest()} rows={TOTAL_ROWS} assignments={traffic.sum()} "
          f"recv={traffic.sum(axis=0).tolist()}", flush=True)
    if args.impl == "compare":
        os.environ.pop("DG_W4A8_MLS_DECODE_IMPL", None)
    else:
        os.environ["DG_W4A8_MLS_DECODE_IMPL"] = args.impl
    os.environ.update(
        DG_C256_ROUTE_CASE=str(args.fixture.resolve()),
        DG_TEST_SHAPE=",".join(map(str, SHAPE)),
        DG_MEGA_NNODES="1",
        DG_MEGA_NODE_RANK="0",
        DG_MEGA_PEER_MEMORY="ipc",
        MASTER_ADDR="127.0.0.1",
        DG_W4A8_MLS="1",
        DG_W4A8_MLS_DECODE="4",
        DG_W4A8_MLS_DECODE_BF16="1",
        DG_C256_ROUNDS=str(args.rounds),
        DG_C256_COMPARE=str(int(args.impl == "compare")),
        CHECK_RST="0" if args.smoke else "1",
        NORMAL_MODE_TOKEN_THRESHOLD="1",
        BENCH_FUSED_CUDAGRAPH=str(int(args.graph)),
        FUSED_WARMUP=str(args.warmup),
        FUSED_ITERS=str(args.iterations),
        W4A8_UT_STAGE="0",
    )
    os.environ["DEEP_EP_NORMAL_MNVL"] = str(int(args.ep == 16))
    os.environ["ROCSHMEM_IPC_MNVL"] = str(int(args.ep == 16))

    # The existing test reads its configuration at import. Run it after
    # setting the route, transport and decode selection above.
    import test_mega_moe_w4a8_ep as harness
    harness.run_token_mode(args.ep, f"c256_ep{args.ep}_s{case.sample}_l{case.layer}_{args.impl}",
                           [TOTAL_ROWS // args.ep] * args.repeats)


if __name__ == "__main__":
    main()
