"""Unit tests for the three solution files (no network). Run: uv run python -m unittest -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from content import ContentReuser  # noqa: E402
from minhash import LSHIndex, MinHasher, estimate_jaccard, exact_jaccard, shingles  # noqa: E402
from policy import TaskReuse, guards_pass  # noqa: E402


class TestMinHash(unittest.TestCase):
    def test_shingles_three_words(self):
        self.assertEqual(shingles("a b c d"), {"a b c", "b c d"})
        self.assertIn("e-1100 on android", shingles("Error E-1100 on Android"))

    def test_identical_and_disjoint(self):
        h = MinHasher()
        a = h.signature("the quick brown fox jumps over the lazy dog")
        self.assertEqual(estimate_jaccard(a, h.signature("The quick  brown fox jumps over the lazy dog!")), 1.0)
        self.assertLess(estimate_jaccard(a, h.signature("completely unrelated words appear in this line")), 0.1)

    def test_estimate_close_to_exact(self):
        h = MinHasher()
        a = {f"s{i}" for i in range(300)}
        b = {f"s{i}" for i in range(100, 400)}
        self.assertAlmostEqual(estimate_jaccard(h.signature_of_set(a), h.signature_of_set(b)),
                               exact_jaccard(a, b), delta=0.15)

    def test_lsh_finds_near_duplicate(self):
        h = MinHasher()
        idx = LSHIndex(16, 8, h)
        base = " ".join(f"w{i}" for i in range(200))
        idx.insert("doc", h.signature(base))
        hits = idx.query(h.signature(base.replace("w50", "x50")))
        self.assertEqual(hits[0][0], "doc")


class TestPolicy(unittest.TestCase):
    def test_guards(self):
        a = {"tid": "1", "platform": "ios", "body": "login fails after the proxy change on build 4.2.1"}
        self.assertTrue(guards_pass(a, {**a, "tid": "2"}))
        self.assertFalse(guards_pass(a, {**a, "platform": "android"}))
        self.assertFalse(guards_pass(a, {**a, "body": a["body"].replace("4.2.1", "4.3.0")}))

    def test_reuse_and_record(self):
        p = TaskReuse(threshold=0.8)
        t = {"tid": "1", "q": "which packages changed between the two snapshots of host web-01"}
        self.assertIsNone(p.lookup(t)[0])
        p.record(t, {"a": 1})
        self.assertEqual(p.lookup({**t, "tid": "2"})[0], {"a": 1})
        self.assertIsNone(p.lookup({**t, "q": t["q"].replace("web-01", "web-02")})[0])


class TestContent(unittest.TestCase):
    def test_diff_is_lossless_and_shorter(self):
        c = ContentReuser()
        lines = [f"package{i} 1.{i}.0" for i in range(100)]
        first = "\n".join(lines)
        self.assertEqual(c.process("read_file", {"path": "a"}, first), first)
        lines[42] = "package42 1.42.7"
        out = c.process("read_file", {"path": "b"}, "\n".join(lines))
        self.assertTrue(out.startswith("[content-reuse]"))
        self.assertIn("-package42 1.42.0", out)
        self.assertIn("+package42 1.42.7", out)
        self.assertLess(len(out), len(first) / 2)
        self.assertIn("Identical", c.process("read_file", {"path": "a2"}, first))

    def test_short_or_dissimilar_unchanged(self):
        c = ContentReuser()
        self.assertEqual(c.process("grep", {}, "x"), "x")
        a = "\n".join(f"alpha{i} beta gamma" for i in range(80))
        b = "\n".join(f"delta{i} epsilon zeta" for i in range(80))
        c.process("read_file", {"path": "a"}, a)
        self.assertEqual(c.process("read_file", {"path": "b"}, b), b)


if __name__ == "__main__":
    unittest.main()
