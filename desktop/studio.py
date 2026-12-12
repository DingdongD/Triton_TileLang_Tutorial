"""Windows study workspace. Only this application controls disk paths and SSH commands."""
import ast
import base64
import codecs
import configparser
from contextlib import contextmanager, closing
import datetime as dt
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import threading
import time
from urllib.parse import quote
import uuid
import zipfile

from desktop import coach
from remote import ROOT, DEFAULTS, command

UI = ROOT / "desktop/ui"
LABS = sorted((ROOT / "lessons").rglob("[0-9][0-9]_*.py"), key=lambda f: f.name)
BOOK = (ROOT / "GUIDE.md").read_text(encoding="utf-8")
CHAPTERS = re.split(r"(?m)^## (?=\d\d · )", BOOK.split("## 自行部署")[0])[1:]
CAT = json.loads((ROOT / "library/catalog.json").read_text(encoding="utf8"))
SOURCES = {s["key"]:s for s in json.loads((ROOT/"library/sources.json").read_text(encoding="utf8"))}


def starter(source):
    """Keep signatures, layout and numerical tests, omit compute bodies."""
    lines = source.splitlines()
    # One-line exercises retain the surrounding kernel as a worked example.
    for i, line in enumerate(lines):
        if line.strip().startswith("# 练习 · "):
            indent = line[:len(line)-len(line.lstrip())]
            lines[i] = line.replace("# 练习 · ", "# TODO ")
            lines[i+1] = indent + "pass"
            return "\n".join(lines)
    ranges = []
    for f in ast.walk(ast.parse(source)):
        if isinstance(f, ast.FunctionDef) and f.decorator_list:
            tags = [ast.unparse(d) for d in f.decorator_list]
            if any(t.startswith(("triton.jit", "T.prim_func")) for t in tags):
                ranges.append((f.body[0].lineno-1, f.end_lineno, f.col_offset+4))
    for lo, hi, spaces in sorted(ranges, reverse=True):
        lines[lo:hi] = [" "*spaces + "# TODO 在这里实现计算逻辑", " "*spaces + "pass"]
    if not ranges:
        # In the warm-up, retain environment diagnostics and the self-check.
        return re.sub(r"(?m)^x = torch[.]arange.*$",
                      'x = None  # TODO 在 CUDA 上将 0 到 5 排成两行三列\n'
                      'assert x is not None, "请先补全 x 的赋值，再检查步长和总和"', source)
    return "\n".join(lines)


def atomic(path, content):
    tmp = path.with_suffix(".writing")
    tmp.write_text(content, encoding="utf8")
    tmp.replace(path)


class Studio:
    def __init__(self, root):
        self._home = Path(root)
        self._boards = self._home / "boards"
        self._boards.mkdir(exist_ok=True, parents=True)
        self._lock = threading.RLock()
        self._state = self._home / "studio.json"
        self._proc = None
        self._stop = False
        self._output = ""
        self._result = None
        self._window = None
        self._external = {}
        cfg = configparser.ConfigParser(interpolation=None)
        cfg.read(self._home / "local.ini", encoding="utf-8-sig")
        self._prefs = dict(ssh={k:cfg.get("General", k, fallback=v) for k,v in DEFAULTS.items()},
                           last=cfg.get("General","last",fallback="50"),
                           model="gpt-5.6", custom={}, completed=[
                               str(i) for i in range(len(LABS)) if cfg.get("done",str(i),fallback="")=="yes"])
        if self._state.exists():
            self._prefs.update(json.loads(self._state.read_text(encoding="utf8")))
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS events(day TEXT, kind TEXT, item TEXT, detail TEXT)")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS once_daily ON events(day,kind,item) WHERE kind IN ('read','solve','quiz')")

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self._home/"activity.sqlite3", timeout=10)) as db:
            with db:
                yield db

    def _record(self, kind, key, detail=""):
        with self._db() as db:
            db.execute("INSERT OR IGNORE INTO events VALUES(?,?,?,?)",
                       (dt.date.today().isoformat(),kind,str(key),detail))

    def history(self):
        with self._db() as db:
            events = db.execute("SELECT day,kind,item,detail FROM events ORDER BY rowid DESC").fetchall()
        return events

    def _persist(self):
        atomic(self._state, json.dumps(self._prefs, ensure_ascii=False, indent=2))

    def boot(self):
        lessons = []
        for i, path in enumerate(LABS):
            source = path.read_text(encoding="utf8")
            tech = ("双框架" if i in [0,9] else "TileLang" if "import tilelang" in source else "Triton")
            lessons.append(dict(id=str(i), title=CHAPTERS[i].splitlines()[0][5:],
                                tech=tech, name=path.name, group=path.parent.name))
        return dict(**self._prefs, lessons=lessons, key=(self._home/"coach.dpapi").exists(),
                    rows=CAT, sources=list(SOURCES), events=self.history(),
                    guide=BOOK.split("## 00 ·")[0] + "\n## 自行部署" + BOOK.split("## 自行部署")[-1])

    def _path(self, key):
        if key in self._external:
            return self._external[key]
        if key in self._prefs["custom"]:
            return self._boards/(key+".py")
        if key.isdecimal() and 0 <= int(key) < len(LABS):
            return self._boards/LABS[int(key)].name
        raise ValueError("无效的练习编号")

    def check_source(self):
        return LABS[0].read_text(encoding="utf8")

    def lesson(self, key):
        path = self._path(key)
        if key.isdecimal():
            i = int(key)
            body = CHAPTERS[i].split("\n",1)[1].strip()
            solution = LABS[i].read_text(encoding="utf-8")
            template = starter(solution)
            old = self._home / LABS[i].name
            if not path.exists() and old.is_file():
                prior = old.read_text(encoding="utf-8-sig")
                if prior.strip() != solution.strip():
                    atomic(path, prior)
        else:
            ex = self._prefs["custom"].get(key,{})
            body, solution = ex.get("body","自由练习"), ex.get("solution","")
            template = ex.get("starter","")
        if key not in self._external:
            with self._lock:
                self._prefs["last"] = key
                self._persist()
        code = path.read_text(encoding="utf-8-sig") if path.exists() else template
        return dict(body=body, reference=solution, code=code, template=template,
                    name=path.name, key=key, expected=self._prefs["custom"].get(key,{}).get("expected",""))

    def save(self, key, code):
        with self._lock:
            path = self._path(key)
            if key in self._external:
                if path.read_text(encoding="utf-8-sig") != self._snapshot[key]:
                    return False
                self._snapshot[key] = code
            atomic(path, code)
            return True

    def exercise(self, key, data):
        with self._lock:
            if key not in self._prefs["custom"]:
                key = "ex-" + uuid.uuid4().hex[:12]
            if not data["title"].strip():
                raise ValueError("题目不能为空")
            self._prefs["custom"][key] = {k:str(data.get(k,"")) for k in ("title","body","solution","starter","expected")}
            self._persist()
            return key

    def open_script(self, content=None):
        import webview
        mode = webview.FileDialog.OPEN if content is None else webview.FileDialog.SAVE
        selected = self._window.create_file_dialog(mode, directory=str(self._boards), file_types=("Python (*.py)",))
        if not selected:
            return None
        path = Path(selected if isinstance(selected,str) else selected[0])
        if path.suffix.lower() != ".py":
            return None
        if content is not None:
            atomic(path, content)
        key = "local-"+uuid.uuid4().hex
        self._external[key] = path
        if not hasattr(self,"_snapshot"):
            self._snapshot = {}
        self._snapshot[key] = path.read_text(encoding="utf-8-sig")
        return dict(id=key,title=path.name,tech="Python",name=path.name)

    def folder(self):
        os.startfile(self._boards)

    def configure(self, cfg, model, secret, clear):
        settings = {k:str(cfg[k]).strip() for k in DEFAULTS}
        try:
            if settings["host"]:
                command(settings, "")
            if not re.fullmatch(r"[\w./:-]{1,100}",model):
                raise ValueError("模型名称无效")
            if clear:
                (self._home/"coach.dpapi").unlink(missing_ok=True)
            elif secret.strip():
                coach.protect(self._home,secret)
            with self._lock:
                self._prefs.update(ssh=settings,model=model)
                self._persist()
            return dict(ok=True,key=(self._home/"coach.dpapi").exists())
        except ValueError as err:
            return dict(error=str(err))
        except Exception:
            return dict(error="保存失败，请检查本地写入权限")

    def mark(self, kind, key):
        if kind in ("read","quiz","solve"):
            self._record(kind,key)
        return self.history()

    def page(self, index):
        src, kind, title, name, ids = CAT[int(index)]
        meta = SOURCES[src]
        url = f"https://github.com/{meta['repo']}/blob/{meta['rev']}/{quote(name)}"
        result = dict(title=title, src=src, kind=kind, ids=ids, url=url, path=name)
        try:
            with zipfile.ZipFile(self._home/"library"/(meta["rev"]+".zip")) as z:
                text = z.read(name).decode("utf8",errors="replace").lstrip("\ufeff")
                if kind == "测验":
                    result["quiz"] = json.loads(text)["items"]
                elif name.endswith(".ipynb"):
                    parts = []
                    for cell in json.loads(text)["cells"]:
                        data = "".join(cell["source"])
                        if cell["cell_type"] == "code":
                            data = "\n~~~python\n"+data+"\n~~~"
                        parts.append(data)
                    result["text"] = "\n\n".join(parts)
                    result["images"] = {k:base64.b64encode(z.read(k)).decode() for k in z.namelist()
                                        if k.startswith("images/") and k.endswith(".png") and k in result["text"]}
                elif name.endswith(".md"):
                    result["text"] = text
                else:
                    result["code"] = text
        except (OSError, KeyError, zipfile.BadZipFile):
            result["text"] = "本机尚无缓存。可查看 GitHub 原文，或在仓库运行 \x60python scripts/sync_library.py\x60。"
        return result

    def ask(self, key, question, code, log, previous):
        context = ""
        if code:
            context += "\n白板代码\n"+code[:8500]
        if log:
            context += "\n末尾输出\n"+log[-3000:]
        title = CHAPTERS[int(key)].splitlines()[0] if key.isdecimal() else "自由练习"
        try:
            text = coach.ask(self._home, self._prefs["model"], question, title, context, previous)
            return dict(text=text)
        except FileNotFoundError:
            return dict(error="请在设置中保存服务商密钥")
        except RuntimeError as e:
            return dict(error=str(e)[:140])
        except Exception:
            return dict(error="连接超时或服务异常，请稍后重试")

    def start(self, key, code, mode):
        with self._lock:
            if self._proc:
                return {"error":"已有任务正在执行"}
            if not code.strip():
                return {"error":"白板是空的，请先写入代码"}
            if mode == "board" and re.search(r"(?m)^ +# TODO .*\n +pass\b", code):
                return {"error":"还有未完成的函数。请替换模板中的 pass，或切换到参考代码试跑。"}
            cfg = self._prefs["ssh"]
            try:
                args, payload = command(cfg,code)
                proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            except (ValueError,OSError) as e:
                return dict(error=str(e)[:140])
            self._proc, self._result, self._output, self._stop = proc,None,"",False
            threading.Thread(target=self._watch, args=(proc,payload,key,mode,int(cfg["timeout"])),daemon=True).start()
            return dict(ok=True)

    def _watch(self, proc, payload, key, mode, timeout):
        started = time.monotonic()
        timer = threading.Timer(timeout+40, lambda: proc.kill() if proc.poll() is None else None)
        timer.daemon = True
        timer.start()
        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            while chunk := proc.stdout.read1(32768):
                self._output = (self._output + decoder.decode(chunk))[-250000:]
        except (OSError,ValueError):
            pass
        finally:
            rc = proc.wait()
            timer.cancel()
            proc.stdin.close()
            proc.stdout.close()
        with self._lock:
            expected = self._prefs["custom"].get(key,{}).get("expected","")
            matched = (expected in self._output if expected else
                       bool(re.search(r"(?m)^PASS  ", self._output)) if key.isdecimal() else bool(self._output.strip()))
            ok = rc == 0 and not self._stop
            solved = ok and matched and mode == "board"
            if mode != "probe":
                self._record("run", key, mode + ("/stop" if self._stop else "/ok" if ok else "/error"))
            if solved:
                self._record("solve",key)
                if key not in self._external and key not in self._prefs["completed"]:
                    self._prefs["completed"].append(key)
                    self._persist()
            self._result = dict(rc=rc, stop=self._stop, solved=solved, matched=matched,
                                time=round(time.monotonic()-started,2), key=key, mode=mode)
            self._proc = None

    def poll(self):
        return dict(text=self._output, result=self._result)

    def stop(self):
        with self._lock:
            if self._proc:
                self._stop = True
                p = self._proc
                try:
                    p.stdin.close()
                except OSError:
                    pass
                timer = threading.Timer(4, lambda: p.kill() if p.poll() is None else None)
                timer.daemon = True
                timer.start()


def main():
    import webview
    api = Studio(Path(os.environ["LOCALAPPDATA"])/"Kernel Lab")
    webview.settings["ALLOW_FILE_URLS"] = False
    win = webview.create_window("Kernel Lab   ·   Triton × TileLang",str(UI/"index.html"),
                                width=1440,height=910,min_size=(980,620),js_api=api,
                                background_color="#f5f7fb",text_select=True)
    api._window = win
    # Flush the last keystrokes before closing without blocking the WebView UI thread.
    allow_exit = threading.Event()
    def on_close():
        if allow_exit.is_set() or not win.events.loaded.is_set():
            return True
        def finish():
            try:
                if win.evaluate_js("!!window.ready && dirty && mode === 'board'"):
                    key, code = win.evaluate_js("[L.id, cm.getValue()]")
                    if not api.save(key,code):
                        win.run_js("toast('检测到外部修改，请先另存为，或重新打开文件。')")
                        return
            except Exception:
                pass
            allow_exit.set()
            win.destroy()
        threading.Thread(target=finish,daemon=True).start()
        return False
    win.events.closing += on_close
    win.events.closed += api.stop
    webview.start(gui="edgechromium",private_mode=True)
