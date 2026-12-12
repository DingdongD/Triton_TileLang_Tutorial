import ast
import json
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

from remote import ROOT, command


class LabTest(unittest.TestCase):
    def test_lessons(self):
        titles = re.findall(r"(?m)^## (\d\d) · ", (ROOT / "GUIDE.md").read_text(encoding="utf-8"))
        paths = sorted((ROOT / "lessons").rglob("*.py"), key=lambda p:p.name)
        self.assertEqual(len(paths), 74)
        self.assertEqual([p.name[:2] for p in paths], titles)
        for path in paths:
            code = path.read_text(encoding="utf-8")
            ast.parse(code)
            self.assertIn("PASS  ", code)

    def test_validation(self):
        for k, v in (("host", "-oProxyCommand=bad"), ("host", "x y"),
                     ("port", "0"), ("gpu", "0;1"), ("timeout", "3601"),
                     ("python", "relative")):
            with self.subTest(k=k), self.assertRaises(ValueError):
                command({"host": "demo", k: v}, "")

    @patch("remote.shutil.which", return_value="ssh")
    def test_transport(self, _):
        source = "print('中文 $HOME')\n"
        args, data = command({"host": "demo@lab", "port": "2222"}, source)
        self.assertNotIn("$HOME", " ".join(args))
        self.assertIn("StrictHostKeyChecking=yes", args)
        self.assertIn("BatchMode=yes", args)
        self.assertEqual(json.loads(data)["source"], source)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux worker")
    def test_linux_worker(self):
        for code, status in [("print('ok')", 0), ("raise ValueError()", 1),
                             ("import time; time.sleep(5)", 124)]:
            _, data = command(dict(host="demo", python=sys.executable, timeout="1"), code)
            with subprocess.Popen([sys.executable, ROOT / "runtime/worker.py"],
                                  stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL) as proc:
                proc.stdin.write(data)
                proc.stdin.flush()
                self.assertEqual(proc.wait(timeout=6), status)
