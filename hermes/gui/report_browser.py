"""Interactive mission plan report in the window (conic and n-body reports of the Report tab)."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QTextBrowser

from hermes.report.html_report import default_collapsed, render_html, section_ids


class ReportBrowser(QTextBrowser):
    """Report of a plan (hermes.report.plan.Plan) with the maneuver frame buttons (links
    "frame:<event>:<frame>") and collapsible sections (links "toggle:<id>"). Re-rendering keeps the
    scroll position; http/https/file links open outside the window."""

    content_changed = Signal()       # a plan or a message was set (``plan`` is None for a message)

    def __init__(self):
        super().__init__()
        self.setOpenLinks(False)
        self.anchorClicked.connect(self.link)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.plan = None
        self.selection = {}          # {event number: chosen maneuver frame}
        self.collapsed = set()       # collapsed sections

    def show_plan(self, plan):
        self.plan = plan
        self.selection, self.collapsed = {}, default_collapsed(plan)
        self.render()
        self.content_changed.emit()

    def view_state(self):
        """The shown plan as the user left it: the plan, the chosen maneuver frames, the collapsed sections and the
        scroll position (for ``restore_view``)."""
        return self.plan, dict(self.selection), set(self.collapsed), self.verticalScrollBar().value()

    def restore_view(self, state):
        """Shows a plan as ``view_state`` returned it, without building it again."""
        self.plan, selection, collapsed, pos = state
        self.selection, self.collapsed = dict(selection), set(collapsed)
        self.setHtml(render_html(self.plan, self.selection, collapsed=self.collapsed))
        self.verticalScrollBar().setValue(pos)
        self.content_changed.emit()

    def keep_choices(self, other):
        """The maneuver frames and the collapsed sections chosen in ``other``, a report of the same plan."""
        choices = dict(other.selection), set(other.collapsed)
        if self.plan is not None and other.plan is not None and choices != (self.selection, self.collapsed):
            self.selection, self.collapsed = choices
            self.render()

    def show_text(self, html=""):
        """A message instead of the report (no plan)."""
        self.plan = None
        self.collapsed = set()
        self.setHtml(html)
        self.content_changed.emit()

    def render(self):
        bar = self.verticalScrollBar()
        pos = bar.value()
        self.setHtml(render_html(self.plan, self.selection, collapsed=self.collapsed))
        bar.setValue(pos)  # switching the frame does not scroll the report to the top

    def collapse_all(self, collapse):
        if self.plan is None:
            return
        self.collapsed = section_ids(self.plan) if collapse else set()
        self.render()

    def link(self, url):
        parts = url.toString().split(":")
        if parts[0] == "frame" and len(parts) == 3 and self.plan is not None:
            self.selection[int(parts[1])] = int(parts[2])
            self.render()
        elif parts[0] == "toggle" and len(parts) == 2 and self.plan is not None:
            self.collapsed ^= {parts[1]}
            self.render()
        elif url.scheme() in ("http", "https", "file"):
            QDesktopServices.openUrl(url)
