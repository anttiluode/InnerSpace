"""Offline checks. python3.13 -m unittest -v test_innerspace

The geometry and parsing tests are exact. The pipeline test uses a tiny random Qwen3 and checks the plumbing
only: its replies are noise, so every decision falls back to a step forward and its readings are empty."""
import unittest
import numpy as np

import brain as B
from space import Body, unit


class FakeSpace:
    """Enough of Space for the body: random concepts in 32 dimensions."""
    def __init__(self, d=32, n=50, seed=0):
        rng = np.random.default_rng(seed)
        self.C = rng.standard_normal((n, d))
        self.words = [f"w{i}" for i in range(n)]
        self.index = {w: i for i, w in enumerate(self.words)}
        self.m = float(np.median(np.linalg.norm(self.C, axis=1)))

    def vec(self, c):
        return self.C[self.index[c]]

    def to3d(self, p):
        return p[:3]


class TestParse(unittest.TestCase):
    def test_actions(self):
        cases = {
            "THOUGHT: I am near rain.\nACTION: GO ocean": {"op": "go", "a": "ocean"},
            "THOUGHT: x\nACTION: go to the sea": {"op": "go", "a": "the sea"},
            "THOUGHT: x\nACTION: BRIDGE fire TO kindness": {"op": "bridge", "a": "fire", "b": "kindness"},
            "THOUGHT: x\nACTION: bridge from memory and imagination.": {"op": "bridge", "a": "memory", "b": "imagination"},
            "THOUGHT: x\nACTION: TURN LEFT": {"op": "turn", "a": "left"},
            "ACTION: FORWARD": {"op": "forward"},
            "THOUGHT: x\nACTION: **LISTEN**": {"op": "listen"},
            "THOUGHT: x\nACTION: MARK warm place": {"op": "mark", "a": "warm place"},
            "THOUGHT: x\nACTION: RETURN to home": {"op": "return", "a": "home"},
            "THOUGHT: x\nACTION: NOTE: warmth turns into love near comfort": {"op": "note", "a": "warmth turns into love near comfort"},
        }
        for text, want in cases.items():
            self.assertEqual(B.parse(text)[1], want, text)
        self.assertEqual(B.parse("THOUGHT: I feel lost\nACTION: GO ocean")[0], "I feel lost")

    def test_rejects(self):
        for text in ["THOUGHT: hmm", "ACTION: dance wildly around", "ACTION: GO", "t123 t456"]:
            self.assertIsNone(B.parse(text)[1], text)


class TestBody(unittest.TestCase):
    def setUp(self):
        self.sp = FakeSpace()
        self.b = Body(self.sp, "w0", seed=1)

    def test_turn_then_walk_reaches_target(self):
        x = self.sp.vec("w7")
        ang = self.b.recut("w7", x)
        self.assertAlmostEqual(self.b.heading, 0.0, places=6)
        self.b.turn(ang)
        self.assertLess(abs(self.b.bearing(x)["ego"]), 1e-6)       # facing it exactly
        self.assertAlmostEqual(self.b.bearing(x)["inplane"], 1.0, places=6)
        d = np.linalg.norm(x - self.b.p)
        for _ in range(7):
            self.b.step(d / 7)
        self.assertLess(np.linalg.norm(self.b.p - x), 1e-6 * d)

    def test_right_is_v_side(self):
        p = self.b.p
        right = p + 2.0 * self.b.v
        left = p - 2.0 * self.b.v
        ahead = p + 2.0 * self.b.u
        self.assertGreater(self.b.bearing(right)["ego"], 1.5)
        self.assertLess(self.b.bearing(left)["ego"], -1.5)
        self.assertLess(abs(self.b.bearing(ahead)["ego"]), 1e-9)
        self.b.turn(np.pi / 2)                                       # turn right: what was right is ahead
        self.assertLess(abs(self.b.bearing(right)["ego"]), 1e-6)
        self.assertIn("straight ahead", Body.phrase("x", self.b.bearing(right)))
        self.assertIn("left", Body.phrase("x", self.b.bearing(ahead)))

    def test_recut_keeps_right_on_the_same_side(self):
        for k in range(1, 20):
            old_v = self.b.v.copy()
            self.b.recut(f"w{k}", self.sp.vec(f"w{k}"))
            self.assertGreaterEqual(self.b.v @ old_v, -1e-9)
            self.assertAlmostEqual(float(self.b.u @ self.b.v), 0.0, places=9)

    def test_recut_keeps_forward(self):
        self.b.turn(0.7)
        f = self.b.forward()
        self.b.recut("w3", self.sp.vec("w3"))
        self.assertLess(np.linalg.norm(self.b.forward() - unit(f)), 1e-9)


class TestPipeline(unittest.TestCase):
    def test_tiny_runs_end_to_end(self):
        import qwen
        from space import Space
        from explorer import Expedition
        lm = qwen.tiny()
        sp = Space(lm, limit=300)
        self.assertEqual(sp.C.shape[0], 300)
        ex = Expedition(lm, sp, step_delay=0.0)
        ex.think()
        self.assertEqual(ex.stats["decisions"], 1)
        for a in [{"op": "go", "a": "water"}, {"op": "go", "a": "a word not in the list"},
                  {"op": "bridge", "a": "fire", "b": "kindness"}, {"op": "turn", "a": "left"},
                  {"op": "listen"}, {"op": "mark", "a": "camp"}, {"op": "return", "a": "home"},
                  {"op": "note", "a": "a finding"}]:
            ex.act(a, by="you")
        st = ex.state()
        self.assertEqual(st["stats"]["listens"], 1)
        self.assertGreaterEqual(st["stats"]["live_concepts"], 1)
        self.assertTrue(st["listens"][0]["here"])
        self.assertEqual(len(st["ring"]), 64)
        self.assertTrue(any(m["name"] == "camp" for m in st["markers"]))
        lay = ex.layout()
        self.assertEqual(len(lay["p"]), 3 * 300)

    def test_crossing_is_logged_when_reading_changes(self):
        import qwen
        from space import Space
        from explorer import Expedition
        lm = qwen.tiny()
        sp = Space(lm, limit=120)
        ex = Expedition(lm, sp, step_delay=0.0)
        names = iter(["sun", "sun", "heat", "heat", "love", "heat"])

        def fake(vecs, k=3):
            n = next(names)
            return [{q: {"cal": [(n, 1.0)], "raw": [(n, 0.5)]} for q in ("name", "kind", "mean")}]
        lm.read_spot = fake
        ex.history = []
        for _ in range(6):
            ex.observe()
        # sun -> heat and heat -> love are crossings; love -> heat is not (heat was seen in the last 3 steps)
        self.assertEqual([(c["from"], c["to"]) for c in ex.crossings], [("sun", "heat"), ("heat", "love")])


if __name__ == "__main__":
    unittest.main()
