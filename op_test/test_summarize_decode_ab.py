"""Offline regression checks for paired decode timing logs."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hcu_arch.summarize_decode_ab import summarize


class DecodeSummaryTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name) / "comparison.out"
        lines = ["C256 EP8 sample=0 layer=0",
                 "[decode-check] rank=0 pass=1 impl=original kernel=A",
                 "[decode-check] rank=0 pass=1 impl=opt kernel=B"]
        original = [[1]*30, [2]*15 + [6]*15, [3]*14 + [8]*16]
        for i, times in enumerate(original, 1):
            for impl, samples in (("original", times), ("opt", [i]*30)):
                lines.append("[c256-events] " + json.dumps(dict(
                    impl=impl, graph=True, iterations=30, max_rank_ms=samples)))
            lines.append("[c256-compare] bit_exact=1 ranks=8 pairs=30 checked")
        lines.append("[c256-rounds] rounds=3 iterations=30 checked")
        lines.extend(f"test rank {r} PASS" for r in range(8))
        lines.append("cases 1/1 OK (check_skipped=0)")
        self.log.write_text("\n".join(lines))

    def test_median_of_round_medians(self):
        # Round medians are 1, 4 and 8 ms. Pooling the 90 samples gives 2.5 ms.
        with redirect_stdout(io.StringIO()):
            result = summarize(self.log, groups=1, rounds=3, iterations=30)
        self.assertEqual(result, {"original": 4, "opt": 2})

    def test_queued_rounds(self):
        log = self.log.read_text().replace("pairs=30", "replays=30")
        log = log.replace('"graph": true', '"graph": true, "timing": "queued"')
        self.log.write_text(log)
        output = io.StringIO()
        with redirect_stdout(output):
            result = summarize(self.log, groups=1, rounds=3, iterations=30)
        self.assertEqual(result, {"original": 4, "opt": 2})
        self.assertIn("90 queued replays per implementation", output.getvalue())
        self.assertNotIn("pairs", output.getvalue())
        self.log.write_text(log.replace('"queued"', '"legacy"', 1))
        with self.assertRaises(ValueError):
            summarize(self.log)

    def test_reject_invalid_runs(self):
        log = self.log.read_text()
        for marker in ("bit_exact=1", "test rank 7 PASS", "[decode-check]",
                       "[c256-events]", "check_skipped=0", "[c256-rounds]"):
            with self.subTest(marker=marker):
                self.log.write_text(log.replace(marker, "missing", 1))
                with self.assertRaises(ValueError):
                    summarize(self.log, groups=1, rounds=3, iterations=30)


if __name__ == "__main__":
    unittest.main()
