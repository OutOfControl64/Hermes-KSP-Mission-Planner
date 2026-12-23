"""Window theme (dark or light), in the colours of hermes.report.palette, like the plots and the reports."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QWidget

from hermes.report.palette import colors, report_colors

# The Qt style sheet accepts icons only as file paths.
ICONS = (Path(__file__).resolve().parent / "icons").as_posix()


# i18n: ok
def stylesheet():
    """Style sheet of the application in the colours of the current theme."""
    c = colors
    return f"""
QWidget {{
    background: {c.bg};
    color: {c.text};
    font-size: 10pt;
}}
QMainWindow::separator {{ background: {c.panel}; width: 4px; height: 4px; }}
QGroupBox {{
    background: {c.panel};
    border: 1px solid {c.orbit};
    border-radius: 6px;
    margin-top: 1.4em;
    padding: 8px 6px 6px 6px;
    font-weight: bold;
}}
/* Group box of a collapsible form section: the title is in the header button above it, so no title margin. */
QGroupBox[collapsible="true"] {{ margin-top: 0; }}
/* Group box of a section whose content has a frame of its own (the Corrections list). */
QGroupBox[frameless="true"] {{ background: transparent; border: none; padding: 0; }}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: {c.accent};
}}
QGroupBox QWidget {{ background: {c.panel}; font-weight: normal; }}
QLabel[hint="true"] {{ color: {c.muted}; }}
/* Monospaced text (logs, run list, times and orbit tables - aligned columns): mono(widget). */
*[mono="true"] {{ font-family: Consolas, 'DejaVu Sans Mono', monospace; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QDateEdit, QComboBox, QPlainTextEdit, QListWidget, QTableWidget {{
    background: {c.input};
    border: 1px solid {c.orbit};
    border-radius: 4px;
    padding: 3px 5px;
    selection-background-color: {c.orbit};
}}
QGroupBox QLineEdit, QGroupBox QSpinBox, QGroupBox QDoubleSpinBox, QGroupBox QDateEdit,
QGroupBox QComboBox, QGroupBox QTableWidget {{ background: {c.input}; }}
QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled {{ color: {c.muted}; }}

/* Spin box arrow buttons: explicitly one above the other, with visible
   arrows. Without this the windows11 style places them side by side (▲ ▼) and
   the dark theme does not draw them, so a click in the top-right corner hit ▼. */
QAbstractSpinBox {{ padding-right: 24px; }}
/* Spin box without arrow buttons (flight times in the sequence table): no room reserved for them. */
QAbstractSpinBox[compact="true"] {{ padding-right: 5px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
    subcontrol-origin: border;
    width: 20px;
    background: {c.panel_hover};
    border-left: 1px solid {c.orbit};
}}
QAbstractSpinBox::up-button {{
    subcontrol-position: top right;
    border-top-right-radius: 4px;
    border-bottom: 1px solid {c.orbit};
}}
QAbstractSpinBox::down-button {{
    subcontrol-position: bottom right;
    border-bottom-right-radius: 4px;
}}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {c.hover}; }}
QAbstractSpinBox::up-button:pressed, QAbstractSpinBox::down-button:pressed {{ background: {c.orbit}; }}
QAbstractSpinBox::up-arrow {{ image: url({ICONS}/arrow_up{c.icons}.svg); width: 10px; height: 6px; }}
QAbstractSpinBox::down-arrow {{ image: url({ICONS}/arrow_down{c.icons}.svg); width: 10px; height: 6px; }}
QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::up-arrow:off {{ image: url({ICONS}/arrow_up_muted.svg); }}
QAbstractSpinBox::down-arrow:disabled, QAbstractSpinBox::down-arrow:off {{ image: url({ICONS}/arrow_down_muted.svg); }}
/* (no padding for the drop-down button: Qt takes its width off the text field by itself) */
QComboBox::drop-down, QDateEdit::drop-down {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 20px;
    background: {c.panel_hover};
    border-left: 1px solid {c.orbit};
    border-top-right-radius: 4px;
    border-bottom-right-radius: 4px;
}}
QComboBox::down-arrow, QDateEdit::down-arrow {{ image: url({ICONS}/arrow_down{c.icons}.svg); width: 10px; height: 6px; }}
QComboBox QAbstractItemView {{ background: {c.input}; selection-background-color: {c.orbit}; }}
/* Pen of the mission and the variant name (NamePen), room for it in the variant list, the editor it opens. */
QComboBox[pen="true"] {{ padding-right: 22px; }}
QToolButton#namePen {{ background: transparent; border: none; border-radius: 3px; padding: 2px; image: url({ICONS}/pen{c.icons}.svg); }}
QToolButton#namePen:hover, QToolButton#namePen:focus {{ background: {c.orbit}; }}
QToolButton#namePen:disabled {{ image: url({ICONS}/pen_muted.svg); }}
QLineEdit#nameEditor {{ border: 1px solid {c.accent}; }}

QHeaderView::section {{
    background: {c.panel};
    color: {c.muted};
    border: none;
    border-bottom: 1px solid {c.orbit};
    padding: 4px;
}}
QTableWidget {{ gridline-color: {c.orbit}; }}
QTableWidget#sequenceTable {{ border: none; border-radius: 0; padding: 0; }}
QTableWidget#correctionsTable {{ padding: 0; outline: none; }}
QTableWidget#correctionsTable::item {{ padding: 0 4px; }}
/* Its sort arrow above the header's text: the number column has no room next to it. Pointing down for ascending, as Qt
   draws it in the Runs list. */
QTableWidget#correctionsTable QHeaderView::up-arrow, QTableWidget#correctionsTable QHeaderView::down-arrow {{
    subcontrol-position: top center;
    top: 2px;
    image: url({ICONS}/arrow_down{c.icons}.svg);
    width: 8px;
    height: 5px;
}}
QTableWidget#correctionsTable QHeaderView::down-arrow {{ image: url({ICONS}/arrow_up{c.icons}.svg); }}
/* Active sequence row: cell widgets hide the normal selection highlight,
   so the fields themselves are highlighted (activeRow property from MissionForm). */
QTableWidget QComboBox[activeRow="true"], QTableWidget QAbstractSpinBox[activeRow="true"] {{
    border: 2px solid {c.accent};
    background: {c.active};
}}
QHeaderView::section:vertical {{ padding: 0 8px; border: none; border-right: 1px solid {c.orbit}; }}
QHeaderView::section:vertical:checked {{ color: {c.accent}; font-weight: bold; background: {c.active}; }}
QPushButton {{
    background: {c.panel_hover};
    border: 1px solid {c.orbit};
    border-radius: 5px;
    padding: 6px 14px;
}}
/* Small button in a tight row (theme.compact). */
QPushButton[compact="true"] {{ padding: 2px 8px; }}
QPushButton:hover {{ background: {c.hover}; }}
QPushButton:disabled {{ color: {c.muted}; background: {c.panel}; }}
QPushButton:checked {{
    color: {c.bg};
    background: {c.accent};
    border: 1px solid {c.accent};
}}
QPushButton:checked:hover {{ background: {c.accent_hover}; }}
QPushButton:checked:disabled {{ color: {c.panel}; background: {c.orbit}; border-color: {c.orbit}; }}
QPushButton[accent="true"] {{
    background: {c.accent};
    color: {c.bg};
    font-weight: bold;
    border: none;
}}
QPushButton[accent="true"]:hover {{ background: {c.accent_hover}; }}
QPushButton[accent="true"]:disabled {{ background: {c.orbit}; color: {c.panel}; }}
/* On/off setting (mission_form.ToggleButton): blue when on, red when off. */
QPushButton[toggle="true"] {{ background: {c.danger}; color: #ffffff; border: 1px solid {c.danger}; }}
QPushButton[toggle="true"]:hover {{ background: {c.danger_hover}; }}
QPushButton[toggle="true"]:checked {{ color: {c.bg}; background: {c.accent}; border-color: {c.accent}; }}
QPushButton[toggle="true"]:checked:hover {{ background: {c.accent_hover}; }}
QPushButton[toggle="true"]:disabled, QPushButton[toggle="true"]:checked:disabled {{
    color: {c.muted}; background: {c.panel}; border-color: {c.orbit};
}}
/* Button that starts a long computation (optimization, n-body recalculation): green. */
QPushButton[run="true"] {{ background: {c.run}; color: {c.bg}; font-weight: bold; border: none; }}
QPushButton[run="true"]:hover {{ background: {c.run_hover}; }}
QPushButton[run="true"]:disabled {{ background: {c.orbit}; color: {c.panel}; }}
/* Button that sends the plan to the game: gold. */
QPushButton[send="true"] {{ background: {c.send}; color: {c.send_text}; font-weight: bold; border: none; }}
QPushButton[send="true"]:hover {{ background: {c.send_hover}; }}
QPushButton[send="true"]:disabled {{ background: {c.orbit}; color: {c.panel}; }}
QPushButton[danger="true"] {{ background: {c.danger}; color: #ffffff; border: none; font-weight: bold; }}
QPushButton[danger="true"]:hover {{ background: {c.danger_hover}; }}
QPushButton[danger="true"]:disabled {{ background: {c.panel}; color: {c.muted}; }}
/* Small "+" (new) and "✕" (delete) buttons: outlined in green and red, filled under the mouse. */
QPushButton[mark="add"] {{ color: {c.run}; border-color: {c.run}; font-weight: bold; }}
QPushButton[mark="add"]:hover {{ background: {c.run}; color: {c.bg}; }}
QPushButton[mark="delete"] {{ color: {c.danger_hover}; border-color: {c.danger}; font-weight: bold; }}
QPushButton[mark="delete"]:hover {{ background: {c.danger}; color: #ffffff; }}
QPushButton[mark="add"]:disabled, QPushButton[mark="delete"]:disabled {{
    color: {c.muted}; background: {c.panel}; border-color: {c.orbit};
}}
/* Field next to a form section's title (mission_form, e.g. the rounds): framed, so it stands out from the title. */
QWidget[headerField="true"] {{ background: {c.panel}; border: 1px solid {c.accent}; border-radius: 5px; }}
QWidget[headerField="true"] QLabel {{ background: transparent; color: {c.accent}; font-weight: bold; }}
QWidget[headerField="true"]:disabled {{ border-color: {c.orbit}; }}
QWidget[headerField="true"] QLabel:disabled {{ color: {c.muted}; }}
/* Header of the main window, the workflow bar (hermes.gui.workflow_bar): the mission and variant rows framed, the
   steps as pills - the selected one outlined in the accent colour, the state line green when the step has a result. */
QToolBar#header {{ background: {c.bg}; border: none; border-bottom: 1px solid {c.orbit}; padding: 1px 4px; spacing: 0; }}
QFrame#missionGroup {{ background: {c.panel}; border: 1px solid {c.orbit}; border-radius: 8px; }}
QFrame#missionGroup QLabel {{ background: transparent; }}
QLabel#workflowArrow {{ color: {c.muted}; font-size: 16pt; }}
WorkflowPill {{
    background: {c.panel};
    border: 1px solid {c.orbit};
    border-radius: 8px;
    padding: 0;
    text-align: left;
}}
WorkflowPill:hover {{ background: {c.panel_hover}; }}
WorkflowPill:checked, WorkflowPill:checked:hover {{ background: {c.active}; border: 2px solid {c.accent}; }}
WorkflowPill:disabled {{ background: {c.panel}; border-color: {c.panel_hover}; }}
WorkflowPill QLabel {{ background: transparent; color: {c.text}; }}
WorkflowPill QLabel[role="name"] {{ font-weight: bold; font-size: 14pt; }}
WorkflowPill QLabel[role="name"][selected="true"] {{ color: {c.accent}; }}
WorkflowPill QLabel[role="model"], WorkflowPill QLabel[role="state"] {{ color: {c.muted}; }}
WorkflowPill QLabel[role="state"] {{ font-size: 11pt; }}
WorkflowPill QLabel[role="state"][done="true"] {{ color: {c.run}; }}
WorkflowPill QLabel[role="badge"] {{
    background: {c.orbit};
    color: {c.text};
    font-weight: bold;
    font-size: 13pt;
    border-radius: 15px;
    min-width: 30px; max-width: 30px; min-height: 30px; max-height: 30px;
}}
WorkflowPill QLabel[role="badge"][selected="true"] {{ background: {c.accent}; color: {c.bg}; }}
WorkflowPill QLabel:disabled, WorkflowPill QLabel[role="state"][done="true"]:disabled {{ color: {c.muted}; }}
/* Caption in the corner of the result tabs: the model chip (CONIC / N-BODY) and what the tabs show. */
QLabel#modelChip {{
    color: {c.accent};
    background: {c.panel};
    border: 1px solid {c.accent};
    border-radius: 9px;
    padding: 1px 8px;
    font-weight: bold;
    font-size: 9pt;
}}
QLabel#modelChip[nbody="true"] {{ color: {c.burn}; border-color: {c.burn}; }}
QLabel#resultCaption {{ color: {c.muted}; }}
/* Runs button at the end of the caption: names the loaded run, opens the Runs drawer. */
QPushButton#runsButton {{ background: transparent; border: 1px solid {c.orbit}; border-radius: 4px; padding: 2px 8px; }}
QPushButton#runsButton:hover {{ background: {c.panel_hover}; }}
QPushButton#runsButton:checked, QPushButton#runsButton:checked:hover {{
    color: {c.text}; background: {c.active}; border-color: {c.accent};
}}
/* Page of the N-body step without an n-body recalculation: why the step is needed and its start button. */
QLabel#emptyTitle {{ font-size: 15pt; font-weight: bold; }}
QPushButton#emptyRun {{ font-size: 12pt; padding: 10px 28px; }}
/* Page of the Plan step without a run: how to compute the plan, as a card. */
QLabel#emptyCard {{ background: {c.panel}; border: 1px solid {c.orbit}; border-radius: 10px; padding: 14px 18px; }}
/* Runs drawer over the right part of the result area; the grip on its left edge changes its width. */
QFrame#runsDrawer {{ background: {c.panel}; border-left: 2px solid {c.accent}; }}
QWidget#drawerGrip {{ background: {c.orbit}; }}
QWidget#drawerGrip:hover {{ background: {c.accent}; }}
QLabel#drawerTitle {{ font-size: 12pt; font-weight: bold; }}
/* 3D view: the other model's path for comparison, set off from the list of visible elements. */
QCheckBox#overlay {{ background: {c.active}; border: 1px solid {c.orbit}; border-radius: 5px; padding: 2px 6px; }}
/* Link-like buttons of the empty step pages; what the N-body step starts from (its left panel). */
QPushButton#nextStep {{ background: transparent; border: none; color: {c.accent}; font-weight: bold; padding: 2px 4px; }}
QPushButton#nextStep:hover {{ text-decoration: underline; }}
QPushButton#nextStep:disabled {{ color: {c.muted}; }}
QLabel#startsFrom {{ background: {c.panel}; border: 1px solid {c.orbit}; border-radius: 5px; padding: 5px 8px; }}
QLabel#startsFrom[missing="true"] {{ border-color: {c.accent}; }}
QTabWidget::pane {{ border: 1px solid {c.orbit}; top: -1px; }}
QTabBar::tab {{
    background: {c.panel};
    color: {c.muted};
    padding: 8px 18px;
    border: 1px solid {c.orbit};
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    margin-right: 2px;
}}
QTabBar::tab:selected {{ background: {c.bg}; color: {c.text}; }}
/* The selected result tab (Trajectory, Report, Progress) outlined in the green of the start buttons; the wider border
   comes out of the padding, so the tab keeps its size and its text its place. */
QTabWidget#resultTabs > QTabBar::tab:selected {{
    border: 2px solid {c.run};
    border-bottom: none;
    padding: 7px 17px 8px 17px;
}}
QTabWidget#subtabs::pane {{ border: none; border-top: 1px solid {c.orbit}; top: 0; }}
/* Sub-tabs (the Trajectory tab's views): framed and set a few pixels below the main tab bar. */
QTabWidget#subtabs QTabBar::tab {{
    background: transparent;
    color: {c.muted};
    padding: 4px 14px;
    border: 1px solid {c.orbit};
    border-radius: 4px;
    margin: 6px 4px 4px 0;
}}
QTabWidget#subtabs QTabBar::tab:first {{ margin-left: 4px; }}
QTabWidget#subtabs QTabBar::tab:selected {{ background: transparent; color: {c.text}; border-bottom: 2px solid {c.accent}; }}
QMenuBar, QMenu, QStatusBar, QToolBar {{ background: {c.panel}; }}
QMenu::item:selected, QMenuBar::item:selected {{ background: {c.orbit}; }}
QScrollArea {{ border: none; }}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {c.muted};
    border-radius: 3px;
    background: {c.input};
}}
QCheckBox::indicator:hover {{ border-color: {c.text}; }}
QCheckBox::indicator:checked {{ background: {c.accent}; border-color: {c.accent}; image: url({ICONS}/check.svg); }}
QCheckBox::indicator:disabled {{ border-color: {c.orbit}; }}
QToolTip {{ background: {c.panel}; color: {c.text}; border: 1px solid {c.orbit}; }}
/* The margin around the report's text: the background of its page (html_report). */
ReportBrowser {{ background: {report_colors.bg}; }}
SidePanel, SidePanel QWidget {{ background: {c.panel}; }}
SidePanel#viewSide {{ border-left: 1px solid {c.orbit}; }}
/* (less padding at the sides: a row of buttons fits in a narrow panel) */
SidePanel QPushButton {{ background: {c.panel_hover}; padding-left: 6px; padding-right: 6px; }}
QSplitter#sideSplit::handle {{ background: {c.panel}; }}
QSplitter#sideSplit::handle:hover {{ background: {c.accent}; }}
SidePanel QLineEdit, SidePanel QComboBox, SidePanel QComboBox QAbstractItemView {{ background: {c.input}; }}
"""


class SidePanel(QWidget):
    """Panel with the "panel" background (side panels and the time bar of the 3D views).

    The background comes from the theme (the "SidePanel" selector): a style sheet set on the panel itself
    would also apply to its buttons and override their normal / checked look."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground)   # a QWidget subclass draws the style-sheet background only then


def hint(label, on=True):
    """Grayed-out hint text (the QLabel[hint="true"] selector); can be switched off later."""
    label.setProperty("hint", on)
    label.style().unpolish(label)
    label.style().polish(label)
    return label


def compact(button):
    """Small button for a tight row (the [compact="true"] selector: less padding)."""
    button.setProperty("compact", True)
    return button


def mono(widget):
    """Monospaced font (the [mono="true"] selector); other style-sheet properties of the widget stay."""
    widget.setProperty("mono", True)
    return widget


def apply_theme(app):
    """Theme on the Fusion style: the same look and control layout on every system."""
    app.setStyle("Fusion")
    apply_colors(app)


def apply_colors(app):
    """The style sheet and the palette in the colours of the current theme, also after a change of the theme."""
    app.setStyleSheet(stylesheet())
    # Links in rich-text labels (e.g. the About box) take their colour from the palette, not the style sheet.
    pal = app.palette()
    for role in (QPalette.Link, QPalette.LinkVisited):
        pal.setColor(role, QColor(colors.accent))
    app.setPalette(pal)
