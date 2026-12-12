"""Small Python editor for the lesson workspace."""
import keyword
import re

from PySide6.QtCore import Qt, QRect, QSize
from PySide6.QtGui import (QColor, QFont, QPainter, QSyntaxHighlighter,
                           QTextCharFormat, QTextCursor, QTextFormat)
from PySide6.QtWidgets import QPlainTextEdit, QTextEdit, QWidget, QInputDialog


class Syntax(QSyntaxHighlighter):
    pattern = re.compile(
        r"""(?P<comment>\#.*)|(?P<string>'''[^\n]*?'''|\"\"\".*?\"\"\"|'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")"""
        r"|(?P<decorator>@[\w.]+)|(?P<number>\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)"
        r"|(?P<word>\b[A-Za-z_]\w*)"
    )
    palette = dict(comment="#91a4bc", string="#a6dfaa", decorator="#ffcb7b",
                   number="#ffa88d", special="#c9a4ff", call="#82cdff", dsl="#56dfd5")

    def highlightBlock(self, text):
        for m in self.pattern.finditer(text):
            kind = m.lastgroup
            if kind == "word":
                if keyword.iskeyword(m[0]):
                    kind = "special"
                elif m[0] in ("triton", "tl", "tilelang", "T", "torch"):
                    kind = "dsl"
                elif text[m.end():].startswith("("):
                    kind = "call"
                else:
                    continue
            self.setFormat(m.start(), len(m[0]), QColor(self.palette[kind]))


class Numbers(QWidget):
    def paintEvent(self, event):
        editor = self.parent()
        painter = QPainter(self)
        painter.fillRect(event.rect(), QColor("#162136"))
        painter.setFont(editor.font())
        block = editor.firstVisibleBlock()
        while block.isValid():
            top = int(editor.blockBoundingGeometry(block).translated(editor.contentOffset()).top())
            if top > event.rect().bottom():
                break
            active = block == editor.textCursor().block()
            painter.setPen(QColor("#62e3d5" if active else "#778da9"))
            painter.drawText(0, top, self.width() - 12, editor.fontMetrics().height(),
                             Qt.AlignRight, str(block.blockNumber() + 1))
            block = block.next()


class Editor(QPlainTextEdit):
    def __init__(self):
        super().__init__()
        self.setObjectName("editor")
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setFont(QFont("Consolas", 11))
        self.setTabStopDistance(self.fontMetrics().horizontalAdvance(" ") * 4)
        self.margin = Numbers(self)
        self.setViewportMargins(54, 0, 0, 0)
        self.updateRequest.connect(lambda *_: self.margin.update())
        self.cursorPositionChanged.connect(self.mark)
        self.syntax = Syntax(self.document())
        self.mark()

    def mark(self):
        line = QTextEdit.ExtraSelection()
        line.format.setBackground(QColor("#22304a"))
        line.format.setProperty(QTextFormat.FullWidthSelection, True)
        line.cursor = self.textCursor()
        line.cursor.clearSelection()
        self.setExtraSelections([line])
        self.margin.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.margin.setGeometry(0, 0, 50, self.height())

    def keyPressEvent(self, event):
        cur = self.textCursor()
        if event.key() == Qt.Key_Tab and not cur.hasSelection():
            cur.insertText(" " * (4 - cur.positionInBlock() % 4))
        elif event.key() in (Qt.Key_Return, Qt.Key_Enter) and not cur.hasSelection():
            before = cur.block().text()[:cur.positionInBlock()]
            indent = re.match(r"\s*", before)[0]
            cur.insertText("\n" + indent + ("    " if before.rstrip().endswith(":") else ""))
        else:
            super().keyPressEvent(event)

    def search(self):
        query, ok = QInputDialog.getText(self, "查找代码", "输入关键字（从光标向后查找）",
                                         text=self.textCursor().selectedText())
        if ok and query and not self.find(query):
            self.moveCursor(QTextCursor.Start)
            self.find(query)
