"""Read-only upstream browser. No imports or execution of upstream programs."""
import json
import posixpath
from zipfile import ZipFile, BadZipFile
from urllib.parse import quote

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QTextCursor, QTextDocument
from PySide6.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QPushButton, QSplitter, QTextBrowser, QVBoxLayout, QWidget)

from remote import ROOT

LIB = ROOT / "library"
SOURCES = {s["key"]: s for s in json.loads((LIB / "sources.json").read_text(encoding="utf8"))}
ROWS = json.loads((LIB / "catalog.json").read_text(encoding="utf8"))


def notebook(raw):
    blocks = []
    for cell in json.loads(raw)["cells"]:
        code = "".join(cell["source"])
        if cell["cell_type"] == "code":
            code = "\n```python\n" + code + "\n```"
        blocks.append(code)
    return "\n\n".join(blocks)


def quiz(raw, reveal):
    blocks = []
    for n, q in enumerate(json.loads(raw)["items"], 1):
        blocks.append(f"### {n}. {q['stem']}")
        blocks.extend(f"- {chr(65+i)}. {a}" for i, a in enumerate(q["options"]))
        if reveal:
            blocks.append(f"**答案 {chr(65 + q['answer'])}**  {q['explain']}")
    return "\n\n".join(blocks)


class Page(QTextBrowser):
    archive = None

    def loadResource(self, kind, url):
        # Only load local PNGs from the selected archive, never arbitrary URLs.
        path = url.path().lstrip("/")
        if self.archive and path.startswith("images/") and path.endswith(".png"):
            try:
                with ZipFile(self.archive) as z:
                    pic = QImage.fromData(z.read(path))
                    return pic.scaledToWidth(min(560, pic.width()), Qt.SmoothTransformation)
            except (KeyError, OSError, BadZipFile):
                pass
        return None


class Library(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.home = window
        self.setWindowTitle("Kernel Lab   /   原教程库")
        self.resize(min(window.width(), 1200), min(window.height(), 825))
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 16)
        filters = QHBoxLayout()
        self.source, self.kind = QComboBox(), QComboBox()
        self.source.addItems(["全部来源", *SOURCES])
        self.kind.addItems(["全部类型", *dict.fromkeys(row[1] for row in ROWS)])
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索标题或路径，例如 15、softmax、GEMM、ascend")
        self.search.setClearButtonEnabled(True)
        self.count = QLabel()
        self.related = QPushButton("仅看本课相关")
        self.related.setCheckable(True)
        self.related.setEnabled(window.lesson is not None)
        self.related.setStyleSheet("QPushButton:checked {background:#275cec;color:white;}")
        for w in (self.source, self.kind, self.search, self.related, self.count):
            filters.addWidget(w)
        outer.addLayout(filters)
        pane = QSplitter(Qt.Horizontal)
        self.list = QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setTextElideMode(Qt.ElideMiddle)
        self.list.setMinimumWidth(245)
        pane.addWidget(self.list)
        right = QWidget()
        layout = QVBoxLayout(right)
        self.title = QLabel()
        self.title.setTextFormat(Qt.PlainText)
        self.title.setWordWrap(True)
        self.title.setStyleSheet("color:#234ea0;font-weight:bold;")
        layout.addWidget(self.title)
        self.page = Page()
        self.page.setOpenLinks(False)
        self.page.setStyleSheet("font-size:15px;padding:10px;")
        self.page.anchorClicked.connect(self.link)
        layout.addWidget(self.page, 1)
        self.answers = QPushButton("显示答案")
        self.answers.setCheckable(True)
        self.answers.clicked.connect(self.render)
        self.labs = QComboBox()
        self.jump = QPushButton("打开配套实验")
        self.jump.clicked.connect(self.open_lab)
        self.origin = QPushButton("查看 GitHub 原文 ↗")
        self.origin.clicked.connect(lambda: QDesktopServices.openUrl(self.url))
        actions = QHBoxLayout()
        for widget in (self.answers, self.labs, self.jump, self.origin):
            actions.addWidget(widget)
        layout.addLayout(actions)
        pane.addWidget(right)
        pane.setSizes([340, 800])
        outer.addWidget(pane, 1)
        outer.addWidget(QLabel("原资料为只读快照，保留上游署名和许可。笔记本展示文字与代码单元。昇腾 NPU、CPU 和多卡内容仅供查阅。"))
        self.list.currentItemChanged.connect(self.choose)
        self.search.textChanged.connect(self.reload)
        self.source.currentIndexChanged.connect(self.reload)
        self.kind.currentIndexChanged.connect(self.reload)
        self.related.clicked.connect(self.reload)
        self.reload()

    def reload(self):
        self.list.clear()
        terms = self.search.text().lower().split()
        for i, (src, kind, title, path, ids) in enumerate(ROWS):
            if self.source.currentIndex() and self.source.currentText() != src:
                continue
            if self.kind.currentIndex() and self.kind.currentText() != kind:
                continue
            if self.related.isChecked() and self.home.lesson not in ids:
                continue
            if any(word not in f"{src} {kind} {title} {path}".lower() for word in terms):
                continue
            item = QListWidgetItem(f"{kind}   {title}", self.list)
            item.setToolTip(f"{src} / {path}")
            item.setData(Qt.UserRole, i)
        self.count.setText(f"{self.list.count()} 项")
        self.list.setCurrentRow(0)
        if not self.list.count():
            self.choose(None)

    def choose(self, item, old=None):
        self.answers.setChecked(False)
        self.labs.clear()
        self.page.clear()
        self.title.setText("没有匹配的资料，请更换来源或关键词。")
        for widget in (self.jump, self.labs, self.answers, self.origin):
            widget.hide()
        if not item:
            return
        src, kind, title, self.path, ids = ROWS[item.data(Qt.UserRole)]
        self.key = src
        info = SOURCES[src]
        self.title.setText(f"{info['repo']}   /   {kind}   ·   {title}")
        self.url = QUrl("https://github.com/" + info["repo"] + "/blob/" + info["rev"] + "/" + quote(self.path))
        self.origin.show()
        for n in ids:
            self.labs.addItem(self.home.items[n].text(), n)
        self.labs.setVisible(bool(ids))
        self.jump.setVisible(bool(ids))
        self.page.archive = self.home.data / "library" / (info["rev"] + ".zip")
        try:
            with ZipFile(self.page.archive) as z:
                self.raw = z.read(self.path).decode("utf-8-sig", errors="replace")
        except (OSError, KeyError, BadZipFile):
            self.page.setPlainText("尚无此份本地缓存。请点击右下角查看原文，或在项目目录执行 python scripts/sync_library.py 后重新打开。")
            return
        self.answers.setVisible(kind == "测验")
        self.is_quiz = kind == "测验"
        self.render()

    def render(self):
        text = self.raw
        if self.is_quiz:
            text = quiz(text, self.answers.isChecked())
            self.answers.setText("隐藏答案" if self.answers.isChecked() else "显示答案")
        elif self.path.endswith(".ipynb"):
            text = notebook(text)
        elif not self.path.endswith(".md"):
            self.page.setPlainText(text)
            return
        self.page.document().setMarkdown(text, QTextDocument.MarkdownDialectGitHub | QTextDocument.MarkdownNoHTML)
        self.page.moveCursor(QTextCursor.Start)
        self.page.verticalScrollBar().setValue(0)

    def link(self, url):
        if url.scheme() == "https":
            QDesktopServices.openUrl(url)
        elif url.isRelative() and url.path():
            target = posixpath.normpath(posixpath.join(posixpath.dirname(self.path), url.path()))
            self.source.setCurrentText(self.key)
            self.related.setChecked(False)
            self.kind.setCurrentIndex(0)
            self.search.setText(target)
        elif url.fragment():
            self.page.scrollToAnchor(url.fragment())

    def open_lab(self):
        index = self.labs.currentData()
        if index is not None:
            self.accept()
            self.home.search.clear()
            self.home.load_lesson(index)
