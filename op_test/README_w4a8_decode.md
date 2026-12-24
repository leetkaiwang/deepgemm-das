# Comparing W4A8 MLS decode on gfx938

Rebuild the extension from this branch. Use a single node with 16 peer-accessible
72-CU gfx938 GPUs, Hygon PyTorch, DeepEP and HIPC. The comparison uses HIP IPC
and runs EP8 and EP16 sequentially. It selects the first 8 or 16 devices.

The [fixed-slot kernel](../csrc/megamoe/kernels/w4a8_mls/decode_fixed.cuh)
uses rank-aggregated push dispatch and K128 GEMMs in 216 persistent CTAs.
The test uses Decode4W, BF16 peer return and fast math. For a standalone
baseline, set `DG_W4A8_MLS_DECODE_IMPL=original` on every rank before buffer
allocation. The comparison sets this override for the baseline capture and
clears it to exercise the default OPT selector.

## Inputs

Supply a directory with `average.npz` and `heavy.npz`. Captured routes are
external inputs. Each file contains top-6 `expert_ids` (int16) and
`routing_weights` (float32) of shape (8, 192, 6), `by_expert` (384 counts),
`ep8_traffic` (8 by 8 assignment counts), and scalar `sample` and `layer`.
EP16 reshapes the same 1,536 activation rows to 96 per rank and assigns
24 contiguous experts per rank. Hidden and intermediate sizes are 5120 and 2304.

To select fixtures from a C256 export containing `c256_routes.npz`,
`c256_counts.npz` and `summary.json`, run the following from the repository root.

```bash
mkdir -p fixtures
python3 op_test/c256_decode_routes.py "$EXPORT" fixtures/average.npz --case average
python3 op_test/c256_decode_routes.py "$EXPORT" fixtures/heavy.npz --case heavy
```

Average selects the observed layer and step nearest the standardized mean of
five load measures. Heavy uses the export's maximum peak receive load.

## Timing and correctness

```bash
python3 op_test/compare_w4a8_decode.py --fixtures fixtures --output /tmp/decode-graphs-$(date +%s)
```

Each workload runs **three rounds of 160 queued replays per implementation** in
one worker group. Each round captures a new single-forward HIP graph per
implementation on the same inputs, weights and IPC buffers. A capture follows
10 eager warmups. Each graph runs 10 untimed warmup replays. A rank barrier
precedes each timed block. Every replay has a separate pair of GPU events.
The host enqueues the entire block before synchronizing and reading events.
Original runs first in odd rounds and OPT runs first in even rounds.

The harness compares the final timed outputs bitwise and checks both buffer
slots with two additional untimed replays per implementation on all ranks.
The independent numerical reference and kernel trace checks stay outside
timing. Intermediate timed outputs are overwritten on each replay.

For each implementation take the maximum rank time for each replay, then
the median of the 160 times in each round, then the median of those three
medians. Latency reduction is `100 * (1 - OPT / original)`. Pooled p95 is
reported over all 480 observations per implementation. The four workloads
run 3,840 timed forwards. These measurements describe steady-state graph
execution. Host-paced request latency requires a separate test.

Use `--rounds`, `--iterations` and `--warmup` to override the defaults.
`--repeats` starts additional worker groups when set above one. The summary
takes the median of all round medians for each workload across those groups.
Use a fresh output directory. To recompute results from saved logs, run
`python3 op_test/hcu_arch/summarize_decode_ab.py /path/to/output/ep*.out`.
The summary requires both decode kernel trace checks, bit-exact comparisons,
all rank checks and a completed numerical reference check.
