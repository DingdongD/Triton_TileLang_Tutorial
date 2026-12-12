"""Kernel Lab — local Python editor and SSH course runner."""
import codecs
import html
from pathlib import Path
import re
import sys
import time

from PySide6.QtCore import (QIODevice, QPoint, QProcess, QSaveFile, QSettings, QStandardPaths,
                            Qt, QTimer, QUrl)
from PySide6.QtGui import (QColor, QDesktopServices, QIcon, QKeySequence,
                           QPainter, QPixmap, QPolygon, QShortcut, QTextCursor)
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QSplitter, QTextBrowser,
                               QVBoxLayout, QWidget)

from .editor import Editor
from .library import Library
from remote import DEFAULTS, ROOT, command

FILES = sorted((ROOT / "lessons").rglob("[0-9][0-9]_*.py"), key=lambda p: p.name)
BOOK = (ROOT / "GUIDE.md").read_text(encoding="utf-8")
CHAPTERS = re.split(r"(?m)^## (?=\d\d · )", BOOK.split("## 自行部署")[0])[1:]
TITLES = [chapter.splitlines()[0][5:] for chapter in CHAPTERS]


def logo():
    pix = QPixmap(64, 64)
    pix.fill(Qt.transparent)
    paint = QPainter(pix)
    paint.setRenderHint(QPainter.Antialiasing)
    paint.setPen(Qt.NoPen)
    paint.setBrush(QColor("#285bea"))
    paint.drawRoundedRect(0, 0, 64, 64, 15, 15)
    for y, color in [(26, "#80f4df"), (17, "#accbff"), (8, "#ffffff")]:
        paint.setBrush(QColor(color))
        paint.drawPolygon(QPolygon([QPoint(32, y), QPoint(55, y + 12),
                                    QPoint(32, y + 24), QPoint(9, y + 12)]))
    paint.end()
    return QIcon(pix)


def label(text, name="tag"):
    w = QLabel(text)
    w.setObjectName(name)
    w.setTextFormat(Qt.PlainText)
    return w


def button(text, slot, name=""):
    w = QPushButton(text)
    w.setObjectName(name)
    w.clicked.connect(slot)
    w.setCursor(Qt.PointingHandCursor)
    return w


def panel(name, vertical=False, pad=12, gap=8):
    w = QWidget()
    w.setObjectName(name)
    box = (QVBoxLayout if vertical else QHBoxLayout)(w)
    box.setContentsMargins(pad, pad, pad, pad)
    box.setSpacing(gap)
    return w, box


def notes(index):
    if index is None:
        return "<h2>自由实验</h2><p>打开或新建一个 UTF-8 Python 文件。按 Ctrl+S 保存，按 F5 发送当前文件到远端运行。</p><p>使用独立脚本。当前目录和其他本地文件不会同步。请只运行你信任的代码。</p>"
    lines = CHAPTERS[index].splitlines()
    out = [f'<p style="color:#2659dc;font-weight:bold">LAB  /  {index:02}</p>',
           f'<h2 style="color:#152b51">{TITLES[index]}</h2>']
    for line in lines[1:]:
        if not line:
            continue
        s = re.sub(r"\x60([^\x60]+)\x60", r'<span style="color:#1756bd;font-family:Consolas">\1</span>', html.escape(line))
        if s.startswith("### "):
            out.append(f'<p style="margin-top:19px;color:#087e76;font-weight:bold">{s[4:]}</p>')
        else:
            out.append(f'<p style="line-height:145%;margin-top:6px;color:#394e6b">{s}</p>')
    return "".join(out)


class Window(QMainWindow):
    def __init__(self, data):
        super().__init__()
        self.data = data
        data.mkdir(parents=True, exist_ok=True)
        self.settings = QSettings(str(data / "local.ini"), QSettings.IniFormat)
        self.config = {k: self.settings.value(k, default) for k, default in DEFAULTS.items()}
        self.path = self.lesson = self.job = self.saved = None
        self.setWindowTitle("Kernel Lab   /   Triton × TileLang")
        self.setWindowIcon(logo())
        self.resize(1360, 850)
        self.setMinimumSize(960, 600)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(self.width(), screen.width()-36), min(self.height(), screen.height()-56))
        root, outer = panel("root", True, 0, 0)
        self.setCentralWidget(root)
        head, h = panel("header", pad=13)
        h.setContentsMargins(20, 13, 20, 13)
        icon = QLabel()
        icon.setPixmap(self.windowIcon().pixmap(35, 35))
        h.addWidget(icon)
        h.addWidget(label("Kernel Lab", "name"))
        h.addSpacing(8)
        h.addWidget(label("TRITON   /   TILELANG", "meta"))
        h.addStretch()
        self.host = label("", "health")
        h.addWidget(self.host)
        self.setup = button("连接设置", self.configure)
        h.addWidget(self.setup)
        self.test = button("检测环境", lambda: self.run(True))
        h.addWidget(self.test)
        self.go = button("▶   远程运行    F5", lambda: self.run(), "run")
        self.stop = button("■   停止", self.cancel, "stop")
        self.stop.hide()
        h.addWidget(self.go)
        h.addWidget(self.stop)
        outer.addWidget(head)
        body, row = panel("body", False, 0, 0)
        outer.addWidget(body, 1)
        side, s = panel("sidebar", True, 13, 7)
        side.setFixedWidth(235)
        row.addWidget(side)
        s.addSpacing(5)
        s.addWidget(label("学习路径", "section"))
        self.progress = label("")
        s.addWidget(self.progress)
        self.meter = QProgressBar()
        self.meter.setRange(0, len(FILES))
        self.meter.setTextVisible(False)
        s.addWidget(self.meter)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索编号、课名或文件")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter_lessons)
        s.addWidget(self.search)
        self.menu = QListWidget()
        self.menu.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.items = []
        for i, title in enumerate(TITLES):
            groups = {0: "入门 · 双框架", 10: "索引练习", 13: "TRITON 进阶",
                      20: "TILELANG 进阶", 26: "模型算子"}
            if i in groups:
                item = QListWidgetItem(groups[i], self.menu)
                item.setFlags(Qt.NoItemFlags)
            item = QListWidgetItem(title, self.menu)
            item.setData(Qt.UserRole, i)
            self.items.append(item)
        self.menu.itemClicked.connect(self.pick)
        self.menu.itemActivated.connect(self.pick)
        s.addWidget(self.menu, 1)
        s.addWidget(button("原教程库    /    4 个来源", self.library, "run"))
        s.addWidget(button("＋  新建脚本", self.new))
        s.addWidget(button("打开本地文件    Ctrl+O", self.open_file))
        s.addWidget(button("我的练习目录   ↗", self.folder, "link"))
        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(5)
        row.addWidget(split, 1)
        middle, col = panel("middle", True, 0, 0)
        split.addWidget(middle)
        bar, b = panel("filebar", pad=9)
        self.file = label("", "file")
        b.addWidget(self.file, 1)
        b.addWidget(button("查找", lambda: self.edit.search(), "link"))
        b.addWidget(button("保存", self.save))
        b.addWidget(button("另存为", self.save_as))
        self.reset = button("恢复示例", self.restore)
        b.addWidget(self.reset)
        b.addWidget(button("讲义", self.toggle))
        col.addWidget(bar)
        vertical = QSplitter(Qt.Vertical)
        vertical.setHandleWidth(4)
        col.addWidget(vertical, 1)
        self.edit = Editor()
        vertical.addWidget(self.edit)
        self.edit.document().modificationChanged.connect(self.update_name)
        bottom, stack = panel("terminal", True, 0, 0)
        terminal, tb = panel("bar", pad=7)
        tb.addWidget(label("  运行输出", "signal"))
        self.status = label("就绪", "status")
        tb.addSpacing(10)
        tb.addWidget(self.status)
        tb.addStretch()
        tb.addWidget(button("复制", self.copy, "ghost"))
        tb.addWidget(button("清空", lambda: self.console.clear(), "ghost"))
        stack.addWidget(terminal)
        self.console = QPlainTextEdit()
        self.console.setObjectName("console")
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(3000)
        self.console.setPlainText("选择实验后按 F5，输出将实时显示在这里。\n首次编译可能需要一两分钟。")
        stack.addWidget(self.console)
        vertical.addWidget(bottom)
        vertical.setSizes([500, 235])
        self.right, r = panel("notes", True, 14)
        r.addWidget(label("随堂讲义", "section"))
        self.reader = QTextBrowser()
        self.reader.setStyleSheet("font-size:14px;")
        r.addWidget(self.reader, 1)
        self.next = button("下一课    →", self.advance)
        r.addWidget(self.next)
        r.addWidget(button("完整指南与故障排查", self.guide, "link"))
        split.addWidget(self.right)
        split.setSizes([790, 300])
        split.setStretchFactor(0, 1)
        split.setCollapsible(0, False)
        self.tick = QTimer(self)
        self.tick.timeout.connect(self.elapsed)
        for keys, action in [("F5", self.run), ("Ctrl+Return", self.run),
                             ("Ctrl+S", self.save), ("Ctrl+O", self.open_file),
                             ("Ctrl+N", self.new), ("Ctrl+F", self.edit.search)]:
            QShortcut(QKeySequence(keys), self, activated=action)
        self.refresh()
        self.load_lesson(min(int(self.settings.value("last", 0)), len(FILES)-1))

    def filter_lessons(self, query):
        query = query.strip().lower()
        for row in range(self.menu.count()):
            item = self.menu.item(row)
            i = item.data(Qt.UserRole)
            hide = i is None or query not in (item.text()+" "+str(FILES[i].relative_to(ROOT))).lower()
            item.setHidden(bool(query) and hide)

    def library(self):
        dialog = Library(self)
        dialog.exec()
        dialog.deleteLater()

    def refresh(self):
        host = self.config["host"]
        self.host.setText(f"SSH   ·   {host.split('@')[-1][:22]}    /    GPU {self.config['gpu']}"
                          if host else "SSH   ·   待设置")
        self.host.setToolTip(f"{host}:{self.config['port']}")
        total = 0
        for i, item in enumerate(self.items):
            done = self.settings.value(f"done/{i}") == "yes"
            total += done
            item.setText(f"{'✓ ' if done else ''}{i:02}   {TITLES[i]}")
        self.progress.setText(f"已运行通过   {total} / {len(FILES)}")
        self.meter.setValue(total)

    def configure(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("SSH 连接设置")
        form = QFormLayout(dialog)
        form.addRow(label("使用本机 OpenSSH 密钥和 known_hosts。首次连接请先在终端核实指纹。"))
        fields = {}
        labels = ["用户@主机或别名", "端口", "物理 GPU 编号", "超时（秒）", "远程 Python", "CUDA 目录"]
        for (k, v), title in zip(self.config.items(), labels):
            fields[k] = QLineEdit(v)
            form.addRow(title, fields[k])
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        form.addRow(buttons)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        while dialog.exec():
            cfg = {k: field.text().strip() for k, field in fields.items()}
            try:
                command(cfg, "")
            except ValueError as err:
                QMessageBox.warning(self, "连接设置", str(err))
                continue
            self.config = cfg
            for k, v in cfg.items():
                self.settings.setValue(k, v)
            self.settings.sync()
            self.refresh()
            return True
        return False

    def guide(self):
        dialog = QDialog(self)
        dialog.resize(825, min(self.height(), 780))
        dialog.setWindowTitle("Kernel Lab   /   学习指南")
        layout = QVBoxLayout(dialog)
        view = QTextBrowser()
        view.setStyleSheet("font-size:15px;padding:14px;")
        view.setOpenExternalLinks(True)
        view.setMarkdown(BOOK)
        layout.addWidget(view)
        dialog.exec()

    def folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.data)))

    def toggle(self):
        self.right.setVisible(not self.right.isVisible())

    def pick(self, item):
        i = item.data(Qt.UserRole)
        if i is not None and i != self.lesson:
            self.load_lesson(i)

    def advance(self):
        self.search.clear()
        self.load_lesson((self.lesson + 1) % len(FILES) if self.lesson is not None else 0)

    def load_lesson(self, i):
        path = self.data / FILES[i].name
        if not self.switch(path, i):
            if self.lesson is not None:
                self.menu.setCurrentItem(self.items[self.lesson])
            else:
                self.menu.clearSelection()

    def confirm(self):
        if not self.edit.document().isModified():
            return True
        response = QMessageBox.question(self, "保存改动", "当前文件有修改，是否保存？",
                                       QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                                       QMessageBox.Save)
        return response == QMessageBox.Discard or (response == QMessageBox.Save and self.save())

    def switch(self, path, lesson=None, blank=False):
        if not self.confirm():
            return False
        try:
            source = path if path.exists() or lesson is None else FILES[lesson]
            text = "" if blank else source.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as err:
            QMessageBox.warning(self, "打开失败", str(err))
            return False
        self.path = path
        self.saved = text if not blank and path.exists() else None
        self.edit.setPlainText(text)
        self.edit.document().setModified(blank)
        self.show_lesson(lesson)
        if not path.exists() and lesson is not None:
            self.save()
        return True

    def show_lesson(self, lesson):
        self.lesson = lesson
        if lesson is None:
            self.menu.clearSelection()
        else:
            self.settings.setValue("last", lesson)
            self.menu.setCurrentItem(self.items[lesson])
        self.next.setText("下一课    →" if lesson is not None and lesson < len(FILES)-1 else "回到第一课")
        self.reader.setHtml(notes(lesson))
        self.reader.verticalScrollBar().setValue(0)
        self.reset.setVisible(lesson is not None)
        self.update_name()

    def update_name(self):
        if self.path:
            self.file.setText(("● " if self.edit.document().isModified() else "") + self.path.name[:32])
            self.file.setToolTip(str(self.path))

    def choose(self):
        path = QFileDialog.getSaveFileName(self, "保存 Python 脚本", str(self.data / "scratch.py"),
                                           "Python (*.py)")[0]
        return Path(path) if path else None

    def new(self):
        path = self.choose()
        if path:
            self.switch(path, blank=True)

    def open_file(self):
        path = QFileDialog.getOpenFileName(self, "打开 UTF-8 脚本", str(self.data), "Python (*.py)")[0]
        if path:
            self.switch(Path(path))

    def save_as(self):
        path = self.choose()
        if path and self.write(path):
            self.path = path
            self.show_lesson(None)

    def save(self):
        if self.saved is not None and self.path.exists():
            try:
                current = self.path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError) as err:
                QMessageBox.warning(self, "读取失败", str(err))
                return False
            if current != self.saved:
                action = QMessageBox.question(
                    self, "文件已在外部修改", "覆盖磁盘上的修改？选择 No 重新加载，Cancel 保留编辑器内容。",
                    QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, QMessageBox.Cancel)
                if action == QMessageBox.No:
                    self.edit.setPlainText(current)
                    self.saved = current
                if action != QMessageBox.Yes:
                    return False
            elif not self.edit.document().isModified() and self.edit.toPlainText() == current:
                return True
        return self.write(self.path)

    def write(self, path):
        file = QSaveFile(str(path))
        code = self.edit.toPlainText().encode("utf-8")
        if not file.open(QIODevice.WriteOnly) or file.write(code) != len(code) or not file.commit():
            QMessageBox.warning(self, "保存失败", file.errorString())
            return False
        self.saved = self.edit.toPlainText()
        self.edit.document().setModified(False)
        return True

    def restore(self):
        if QMessageBox.question(self, "恢复原稿", "将编辑器内容替换为示例？按 Ctrl+Z 可撤销。") == QMessageBox.Yes:
            self.edit.selectAll()
            self.edit.insertPlainText(FILES[self.lesson].read_text(encoding="utf-8"))
            self.edit.moveCursor(QTextCursor.Start)

    def copy(self):
        QApplication.clipboard().setText(self.console.toPlainText())

    def run(self, probe=False):
        if self.job or (not self.config["host"] and not self.configure()):
            return
        if not probe and not self.save():
            return
        src = FILES[0].read_text(encoding="utf-8") if probe else self.edit.toPlainText()
        try:
            args, payload = command(self.config, src)
        except ValueError as err:
            QMessageBox.warning(self, "无法运行", str(err))
            return
        self.running = None if probe else self.lesson
        self.jobname = "环境检测" if probe else self.path.name
        self.console.clear()
        self.console.appendPlainText(f"› {self.jobname}   ·   GPU {self.config['gpu']}   ·   SSH\n")
        self.job = proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.readyReadStandardOutput.connect(self.read)
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        proc.started.connect(lambda: proc.write(payload))
        proc.finished.connect(self.finish)
        proc.errorOccurred.connect(self.error)
        self.go.hide()
        self.stop.show()
        self.stop.setEnabled(True)
        self.test.setEnabled(False)
        self.setup.setEnabled(False)
        self.stopped = False
        self.started = time.monotonic()
        self.tick.start(250)
        self.elapsed()
        proc.start(args[0], args[1:])

    def read(self):
        if self.job:
            text = self.decoder.decode(bytes(self.job.readAllStandardOutput()))
            self.console.moveCursor(QTextCursor.End)
            self.console.insertPlainText(text)
            self.console.ensureCursorVisible()

    def elapsed(self):
        elapsed = time.monotonic() - self.started
        self.status.setText(f"运行中   {elapsed:.1f} s")
        if elapsed > int(self.config["timeout"]) + 40:
            self.cancel()

    def cancel(self):
        if self.job:
            self.stopped = True
            self.stop.setEnabled(False)
            proc = self.job
            proc.closeWriteChannel()
            QTimer.singleShot(3500, lambda: proc.kill() if self.job is proc else None)

    def error(self, err):
        if err == QProcess.FailedToStart and self.job:
            self.console.appendPlainText(self.job.errorString())
            self.finish(255)

    def finish(self, code, *_):
        if not self.job:
            return
        self.read()
        self.job.deleteLater()
        self.job = None
        self.tick.stop()
        if self.stopped:
            state = "已停止"
        elif code == 0:
            state = "运行成功"
            if self.running is not None and re.search(r"(?m)^PASS  ", self.console.toPlainText()):
                self.settings.setValue(f"done/{self.running}", "yes")
                self.refresh()
        else:
            state = f"运行失败  ·  退出码 {code}"
            if code == 255:
                self.console.appendPlainText("请核对网络、端口、密钥和主机指纹，详见完整指南。")
        self.status.setText(f"{state}    {time.monotonic()-self.started:.1f} s")
        self.stop.hide()
        self.go.show()
        self.setup.setEnabled(True)
        self.test.setEnabled(True)

    def closeEvent(self, event):
        if not self.confirm():
            event.ignore()
            return
        if self.job:
            self.cancel()
            job = self.job
            if not job.waitForFinished(2500):
                job.kill()
                job.waitForFinished(1000)
        self.settings.sync()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Kernel Lab")
    app.setStyle("Fusion")
    app.setStyleSheet((ROOT / "desktop/style.qss").read_text(encoding="utf-8"))
    data = Path(QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation))
    window = Window(data)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
