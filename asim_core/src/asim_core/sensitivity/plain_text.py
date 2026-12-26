"""The report as plain text (Markdown), for an AI agent, a terminal or a pull request.

It is made from the page itself, so the two always say the same. A chart becomes the numbers that it is drawn
from (its ``<desc>``), or else what it is a chart of.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

HEADINGS = {"h1": "# ", "h2": "## ", "h3": "### ", "summary": "## "}
MARKS = {"b": "**", "code": "`"}
LEFT_OUT = {"style", "title", "text"}


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.done: list[str] = []
        self.text = ""  # of the paragraph or cell at hand
        self.rows: list[list[str]] | None = None
        self.skip = 0
        self.chart: str | None = None

    def handle_starttag(self, tag, attrs):
        if tag in LEFT_OUT:
            self.skip += 1
        elif tag in MARKS:
            self.text += MARKS[tag]
        elif tag == "table":
            self.rows = []
        elif tag == "tr":
            self.rows.append([])
        elif tag in ("th", "td", "p", "li", *HEADINGS):
            self.text = ""
        elif tag == "span":
            self.text += " "
        elif tag == "br":
            self.text += "; "
        elif tag == "svg":
            self.chart, self.skip = dict(attrs).get("aria-label", ""), self.skip + 1
        elif tag == "desc":
            self.chart, self.skip = "", self.skip - 1

    def handle_endtag(self, tag):
        text = re.sub(r"\s+", " ", self.text).strip()
        if tag in LEFT_OUT:
            self.skip -= 1
        elif tag in MARKS:
            self.text += MARKS[tag]
        elif tag in ("th", "td"):
            self.rows[-1].append(text.replace("|", "\\|"))
        elif tag == "table":
            self._table()
        elif tag in HEADINGS:
            self.done.append(HEADINGS[tag] + text)
        elif tag == "p" and text:
            self.done.append(text)
        elif tag == "li":
            self.done.append(f"- {text}")
        elif tag == "desc":
            self.skip += 1
        elif tag == "svg":
            self.text, self.chart, self.skip = f"{self.text}{self.chart} ", None, self.skip - 1

    def handle_data(self, data):
        if self.chart is not None and not self.skip:
            self.chart += data
        elif not self.skip:
            self.text += data

    def _table(self):
        head, *rows = self.rows
        lines = [head, ["---"] * len(head), *rows]
        self.done.append("\n".join(f"| {' | '.join(cells)} |" for cells in lines))
        self.rows = None


def markdown(page: str) -> str:
    """The page (report.py) as Markdown."""
    parser = _Page()
    parser.feed(page)
    text = ""
    for n, block in enumerate(parser.done):
        together = n and block.startswith("- ") and parser.done[n - 1].startswith("- ")
        text += ("\n" if together else "\n\n") + block
    return text.strip() + "\n"
