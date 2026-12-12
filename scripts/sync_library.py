"""Build personal, versioned, read-only tutorial caches from exact Git commits."""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "library"
SOURCES = json.loads((LIB / "sources.json").read_text(encoding="utf8"))
RELATED = [[1, 9], [0, 9], [5], [7], [9], [], [0, 5], [5, 20], [21, 22, 44, 45, 47],
           [2, 20, 48], [6, 18], [7, 9], [8, 14, 15, 24, 38, 39, 40, 41, 43], [4, 6, 23, 25, 49], [30, 31, 32, 33, 34, 35, 36, 37, 42],
           [26, 16], [19, 29], [16, 31, 35, 36], [], [7], [2, 20], [6, 25], [], [7],
           [], [5, 18], [27], [9, 28], [10], [], [], [], [1, 5], [16], [6], [31],
           [26], [], []]


def download(src, local):
    with tempfile.TemporaryDirectory() as temp:
        cwd = local / src["key"] if local else Path(temp)
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=cwd)
        if not local:
            git("init", "--quiet")
            git("fetch", "-q", "--depth=1", "https://github.com/" + src["repo"] + ".git", src["rev"])
        if git("cat-file", "-t", src["rev"]).strip() != b"commit":
            raise RuntimeError("Commit mismatch")
        return git("archive", "--format=zip", src["rev"], "--", *src["paths"])


def classify(key, path, chapters):
    if key == "huandu":
        part = path.removeprefix("src/tutorial/").split("/")
        group = part[0]
        idx = part[1][:2] if len(part) > 1 else ""
        if not idx.isdigit():
            return "导读", path.removeprefix("src/tutorial/"), []
        title = idx + " " + chapters[int(idx)-1]["title"]
        if group == "content":
            kind = {"exercises": "习题", "solutions": "解答", "references": "参考"}.get(part[1].split(".")[1], "正文")
        else:
            kind = {"source-figures": "图解", "quiz": "测验", "figures": "图规格",
                    "code": "示例"}.get(group, "导读")
        if len(part) > 2:
            title = idx + " " + "/".join(part[2:])
        labs = RELATED[int(idx)-1] if len(part) == 2 else []
        return kind, title, labs
    suffix = Path(path).suffix
    kind = {".ipynb": "笔记本", ".py": "示例", ".md": "讲义", ".html": "网页源码"}.get(suffix, "导读")
    if key == "nvkda":
        if path == "LICENSE":
            return kind, path, []
        if "bwd/" in path:
            return kind, "TIRx / 反向接口与限制", [68]
        title = "Kimi Delta Attention / Blackwell 实现说明" if path == "README.md" else path.split("/")[0] + " / 前向入口"
        return kind, title, [63, 66, 67, 69]
    if key == "flakda":
        name = Path(path).name
        labs = {"naive.py": [65, 66, 67, 69], "gate.py": [63, 64, 68],
                "kda.py": [62, 63, 66], "fused_recurrent.py": [65, 66, 67],
                "chunk.py": [64, 69], "flash_kda.py": [66, 67]}.get(name, [])
        if name.startswith("chunk_fwd"):
            labs = [64, 69]
        if "triton_ascend" in path:
            kind, labs = "昇腾", []
        return kind, path, labs
    if key == "VikParuchuri":
        labs = [[0, 50, 51], [1, 52, 53], [4, 58, 61], [3, 59], [4, 25, 60], [19, 7]][int(path[:2])-1] if path[:2].isdigit() else []
    elif key == "dsl-learn":
        labs = {"ex1": [1, 50, 51, 52, 53], "ex2": [2, 20, 57, 58], "hom": [10, 11, 12], "aut": [18], "lan": [13, 17, 46, 54, 55, 56, 59, 60, 61]}.get(path[:3], [])
    else:
        labs = {"01": [7], "02": [5, 20, 22], "00": [0]}.get(path[:2], [])
        if "npu" in path:
            labs = []
        if path.startswith(("04_", "05_")) or "npu" in path:
            kind = "昇腾"
        elif path.startswith("03_"):
            kind = "CPU"
    return kind, path, labs


def catalog(src, archive):
    key = src["key"]
    chapters = json.loads(archive.read("src/tutorial/meta.json"))["chapters"] if key == "huandu" else []
    entries = []
    for path in archive.namelist():
        if path.endswith("/") or (Path(path).suffix not in {".md", ".json", ".py", ".html", ".ipynb", ".cc", ".cpp", ".cu", ".mmd"} and path != "LICENSE"):
            continue
        kind, title, labs = classify(key, path, chapters)
        entries.append([key, kind, title, path, labs])
    order = ["正文", "笔记本", "讲义", "习题", "解答", "测验", "示例", "图解", "参考", "CPU", "昇腾", "图规格", "导读", "网页源码"]
    return sorted(entries, key=lambda x: (order.index(x[1]), x[2]))


def publish_index(entries):
    (LIB / "catalog.json").write_text("[\n" + ",\n".join(json.dumps(row, ensure_ascii=False)
                                        for row in entries) + "\n]\n", encoding="utf8")
    lines = ["# 原教程导航", "", "原文链接固定到核验过的提交。实验编号是相关练习，只覆盖部分主题。横线表示没有直接配套实验。桌面「原教程库」还可按文件名查示例、图解和参考资料。", ""]
    labs = {int(p.name[:2]): p.relative_to(ROOT).as_posix() for p in (ROOT/"lessons").rglob("*.py")}
    for s in SOURCES:
        key = s["key"]
        url = "https://github.com/" + s["repo"]
        items = [e for e in entries if e[0] == key]
        lines += [f"## [{s['repo']}]({url}/tree/{s['rev']})", "",
                  f"共 {len(items)} 个可浏览条目。", ""]
        if key == "huandu":
            lines += ["| 章节 | 配套材料 | 相关实验 |", "| --- | --- | --- |"]
        else:
            lines += ["| 文件 | 分类 | 相关实验 |", "| --- | --- | --- |"]
        def link(e, name):
            return f"[{name}]({url}/blob/{s['rev']}/{quote(e[3])})"
        for e in items:
            _, kind, title, path, ids = e
            if key == "huandu" and kind != "正文":
                continue
            refs = kind
            if key == "huandu":
                refs = " · ".join(link(o, o[1]) for o in items if o[1] in ["习题","解答","测验","参考"] and o[2] == title)
                folder = Path(path).stem
                refs += f" · [代码]({url}/tree/{s['rev']}/src/tutorial/code/{folder})"
            mapped = " / ".join(f"[{n:02}](../{labs[n]})" for n in ids) or "—"
            lines.append(f"| {link(e, title.replace('|','/'))} | {refs} | {mapped} |")
        lines.append("")
    (LIB / "INDEX.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path, help="Directory containing local clones by key")
    parser.add_argument("--index", action="store_true", help="Maintainer mode: regenerate index")
    args = parser.parse_args()
    base = (Path(os.environ["LOCALAPPDATA"]) if sys.platform == "win32" else
            Path(os.environ.get("XDG_DATA_HOME", Path.home()/".local/share")))
    dest = base / "Kernel Lab" / "library"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for source in SOURCES:
        blob = download(source, args.local)
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            if z.testzip():
                raise ValueError("Invalid archive")
            part = catalog(source, z)
            rows.extend(part)
        path = dest / (source["rev"] + ".zip")
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(blob)
        tmp.replace(path)
        print(source["key"], len(part), "entries", len(blob), "bytes")
    if args.index:
        publish_index(rows)
    else:
        assert rows == json.loads((LIB / "catalog.json").read_text(encoding="utf8")), "Unexpected upstream inventory"
    print("OK", len(rows), dest)
