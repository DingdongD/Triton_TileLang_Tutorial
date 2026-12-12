"""Portable tests for the desktop data, course, grading and chat boundaries."""
import ast
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from desktop.studio import Studio, LABS, CHAPTERS, DEFAULTS


class StudioTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = Studio(self.root)

    def test_all_boards(self):
        self.assertEqual(len(CHAPTERS), len(LABS))
        for i, lab in enumerate(LABS):
            with self.subTest(lab=lab.name):
                data = self.app.lesson(str(i))
                self.assertTrue(CHAPTERS[i].startswith(f"{i:02} · "))
                self.assertIn("TODO", data["template"])
                self.assertIn("PASS  ", data["template"])
                self.assertNotEqual(data["template"], data["reference"])
                ast.parse(data["code"])

    def test_beginner_boards(self):
        for i in range(50, 62):
            info = self.app.lesson(str(i))
            source = info["reference"].splitlines()
            template = info["template"].splitlines()
            diffs = [j for j, pair in enumerate(zip(source, template)) if pair[0] != pair[1]]
            self.assertEqual(len(diffs), 2)
            self.assertEqual(template[diffs[-1]].strip(), "pass")
            self.assertIn("error", self.app.start(str(i), info["template"], "board"))

    def test_questions(self):
        import json
        from desktop.studio import UI
        s = (UI/"checks.js").read_text(encoding="utf8").split("const questions = ")[1]
        questions = json.loads(s)
        self.assertEqual(len(questions), len(LABS))
        for question, number, explanation in questions:
            self.assertIsInstance(number, (float, int))
            self.assertTrue(question and explanation)

    def test_progress_migration(self):
        (self.root/"local.ini").write_text("[General]\nlast=29\n[done]\n2=yes\n")
        (self.root/LABS[29].name).write_text("print(1)")
        app = Studio(self.root)
        self.assertEqual(app.boot()["completed"], ["2"])
        self.assertEqual(app.boot()["last"], "29")
        self.assertEqual(app.lesson("29")["code"], "print(1)")
        self.assertEqual(app.history(), [])
        app.save("29", "print(2)")
        self.assertEqual(Studio(self.root).lesson("29")["code"], "print(2)")

    def run_output(self, key, mode, text, rc=0):
        self.app._output = ""
        proc = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(text.encode()))
        proc.wait.return_value = rc
        self.app._watch(proc, b"", key, mode, 10)
        return self.app.poll()["result"]["solved"]

    def test_count_runs_but_deduplicate_learning(self):
        for kind in ("read", "quiz"):
            for _ in range(2):
                self.app.mark(kind, "3")
        self.assertFalse(self.run_output("3", "probe", "PASS  ok"))
        self.assertFalse(self.run_output("3", "reference", "PASS  ok"))
        self.assertFalse(self.run_output("3", "board", "PASS  ok", 1))
        self.assertFalse(self.run_output("3", "board", "no marker"))
        self.assertEqual(self.app.boot()["completed"], [])
        for _ in range(2):
            self.assertTrue(self.run_output("3", "board", "PASS  ok"))
        kinds = [e[1] for e in self.app.history()]
        self.assertEqual(kinds.count("run"), 5)
        for kind in ("read", "quiz", "solve"):
            self.assertEqual(kinds.count(kind), 1)
        self.assertEqual(Studio(self.root).boot()["completed"], ["3"])

    def test_custom_exercise(self):
        data = dict(title="我的练习", body="求和", starter="pass",
                    solution="print(21)", expected="21")
        key = self.app.exercise("", data)
        self.app.save(key, "print(20+1)")
        self.assertEqual(self.app.exercise(key, dict(data, starter="")), key)
        self.assertEqual(Studio(self.root).lesson(key)["code"], "print(20+1)")
        self.assertFalse(self.run_output(key, "board", "20"))
        self.assertTrue(self.run_output(key, "board", "21"))
        with self.assertRaises(ValueError):
            self.app.lesson("../other")

    @patch("desktop.coach.protect")
    @patch("desktop.coach.request")
    def test_private_chat(self, request, protect):
        request.return_value = {"choices": [{"message": {"content": "hello"}}]}
        self.app.configure(DEFAULTS, "model", "dummy-value", False)
        protect.assert_called_once()
        self.assertNotIn("dummy-value", (self.root/"studio.json").read_text(encoding="utf8"))
        self.app.save("3", "private_source")
        self.app._output = "private_output"
        reply = self.app.ask("3", "test", "", "", [["user", str(i)] for i in range(8)])
        self.assertEqual(reply, {"text": "hello"})
        messages = request.call_args.args[2]["messages"]
        self.assertEqual(len(messages), 8)
        self.assertNotIn("private_", str(messages))
        self.assertNotIn("dummy-value", str(messages))
        self.assertIn("Softmax", messages[-1]["content"])
