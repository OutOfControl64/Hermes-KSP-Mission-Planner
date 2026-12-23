"""HTML report: a readable version of the mission plan (the conic and n-body reports of the Report tab).

The HTML is simple (tables with attributes, CSS classes), because it is displayed by QTextBrowser,
which supports only a subset of CSS and does not run JavaScript. That is why the maneuver frame
buttons are links ``frame:<event>:<frame>``, which the window handles and regenerates the report with
the new choice. Section collapsing works the same way: the header is a ``toggle:<id>`` link (the
window keeps the set of collapsed sections).

An event card has two columns: KSP / Principia data on the left, auxiliary values on the right (rows
and groups with ``aux``).
"""

import re
from html import escape

from hermes.report.frame_text import frame_info
from hermes.report.palette import report_colors as colors
from hermes.i18n.fmt import fmt_duration
from hermes.i18n import N_, tr

# Names of the colours (hermes.report.palette) of the parts of the highlighted event line (plan.Part.kind).
PART_COLORS = {"name": "burn", "date": "accent", "met": "met", "duration": "duration", "dv": "dv", "text": "text"}
# Event kinds: name of the colour and the label's translation key (passed through tr in the report).
KIND = {"start": ("burn", N_("report.manoeuvre")), "dsm": ("dsm", N_("report.manoeuvre")),
        "flyby": ("flyby", N_("report.flyby")), "coast": ("muted", N_("report.coast")),
        "arrival": ("arrival", N_("report.arrival")), "state": ("state", N_("report.state"))}


def kind_color(kind):
    """Colour of an event kind (KIND) in the current theme."""
    return colors[KIND[kind][0]]


def _css():
    c = colors
    return f"""
body {{ background-color: {c.bg}; color: {c.text};
        font-family: 'Segoe UI', 'DejaVu Sans', sans-serif; font-size: 10pt; }}
h1 {{ color: {c.text}; font-size: 18pt; margin-bottom: 0; }}
h2 {{ font-size: 13pt; margin-top: 20px; margin-bottom: 4px; }}
.route {{ color: {c.accent}; font-size: 12pt; }}
.muted {{ color: {c.muted}; }}
.frame {{ color: {c.muted}; font-size: 9pt; margin-bottom: 2px; }}
.highlight {{ color: {c.burn}; font-weight: bold; font-size: 11pt; }}
.aux {{ color: {c.muted}; }}
.auxhead {{ color: {c.muted}; font-size: 9pt; font-weight: bold; margin-top: 0; }}
.note {{ color: {c.muted}; font-style: italic; }}
th {{ color: {c.muted}; text-align: left; font-weight: normal; }}
td.num {{ text-align: right; font-family: Consolas, 'DejaVu Sans Mono', monospace; }}
td.label {{ color: {c.muted}; }}
td.comp {{ color: {c.accent}; font-size: 15pt; font-weight: bold; text-align: center;
            font-family: Consolas, 'DejaVu Sans Mono', monospace; }}
th.comp {{ text-align: center; }}
tr.total td {{ font-weight: bold; }}
a.btn {{ color: {c.text}; text-decoration: none; }}
a.toggle {{ text-decoration: none; }}
"""


def _table_tag():
    """Table with subtle borders (the attributes are understood by both QTextBrowser and the browser)."""
    return (f'<table cellspacing="0" cellpadding="5" border="1" '
            f'style="border-collapse: collapse; border-color: {colors.grid}; border-style: solid;">')


def _cell(value, cls=None, width=None, color=None):
    num = isinstance(value, (int, float))
    classes = cls or ("num" if num else None)
    text = f"{value:,.1f}" if isinstance(value, float) else escape(str(value)).replace("\n", "<br>")
    attrs = ((f' class="{classes}"' if classes else "") + (f' width="{width}"' if width else "")
             + (f' style="color: {color};"' if color else ""))
    return f"<td{attrs}>{text}</td>"


def _table(rows, header=None, label_width=None, color_col=0):
    """rows: lists of cells or (list, row_class[, colour of cell color_col]). The table is fitted to its content.
    In the header "\n" is a line break (narrower columns)."""
    out = [_table_tag()]
    if header:
        out.append("<tr>" + "".join(f"<th>{escape(h).replace(chr(10), '<br>')}</th>" for h in header) + "</tr>")
    for row in rows:
        cells, row_cls, color = (*row, None)[:3] if isinstance(row, tuple) else (row, "", None)
        tds = [_cell(c, width=label_width if k == 0 and label_width else None, color=color if k == color_col else None)
               for k, c in enumerate(cells)]
        out.append(f'<tr class="{row_cls}">' + "".join(tds) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


LABEL_WIDTH = 170   # label column width [px]; longer labels wrap onto two lines


# Leading value of a row: a date (UTC or game time) or a number with its unit.
_HEAD = re.compile(r"\d{4}-\d\d-\d\d[\d :.]*(?:UTC)?|[+\-−]?\d[\d,.]*(?:\s?(?:°|km/s|km|m/s|AU|d))?")


def _bold_head(value, head=None):
    """Value with only its leading part bold (a date or a number with its unit, otherwise the text before the
    first comment in parentheses or after a comma); the rest is a comment in plain text. head - the leading
    part to make bold instead (plan.Row.bold given as text)."""
    text = str(value)
    if head and text.startswith(head):
        return f"<b>{escape(head)}</b>{escape(text[len(head):])}"
    m = _HEAD.match(text)
    end = m.end() if m else min([i for i in (text.find(" ("), text.find(",")) if i > 0] or [len(text)])
    return f"<b>{escape(text[:end].rstrip())}</b>{escape(text[len(text[:end].rstrip()):])}"


def _kv_table(rows):
    """Label - value table (labels greyed out). rows: plan.Row or (label, value) pairs;
    values can be bold (bold: only the leading value) or auxiliary (aux, greyed out)."""
    out = [_table_tag()]
    for row in rows:
        label, value, aux, bold = (tuple(row) + (False, False))[:4]
        text = _bold_head(value, bold if isinstance(bold, str) else None) if bold else escape(str(value))
        cls = ' class="aux"' if aux else ""
        out.append(f'<tr><td class="label" width="{LABEL_WIDTH}">{escape(label)}</td><td{cls}>{text}</td></tr>')
    out.append("</table>")
    return "\n".join(out)


def _frame_caption(frame):
    if frame is None:
        return f"<p class='frame'>{escape(tr("report.values_independent_reference_frame"))}</p>"
    name, principia = frame_info(frame)
    return f"<p class='frame'>{escape(tr("report.frame"))} <b>{escape(name)}</b> — {escape(principia)}</p>"


def _separated(line):
    """[(separator, Part)]: "NAME: START date,  T+ …,  duration …,  Δv …"."""
    out = []
    for k, part in enumerate(line):
        sep = ": " if k == 1 and line[0].kind == "name" else (",  " if k > 1 else "")
        if part.kind == "date" and k > 0 and line[k - 1].kind == "text":
            sep = " "   # "START 1969-07-11 …" without a comma
        out.append((sep, part))
    return out


def highlight_text(line):
    """Highlighted event line as plain text."""
    return line if isinstance(line, str) else "".join(sep + part.text for sep, part in _separated(line))


def _highlight(line):
    """Highlighted event line: text or parts (plan.Part) in separate colors."""
    if isinstance(line, str):
        return f"<p class='highlight'>{escape(line)}</p>"
    return "<p class='highlight'>" + "".join(
        f"{sep}<span style='color: {colors[PART_COLORS.get(part.kind, 'text')]};'>{escape(part.text)}</span>"
        for sep, part in _separated(line)) + "</p>"


def _burn_frame_body(bf):
    """Burn components in the chosen frame: a highlighted table + details without the auxiliary values (they
    go to the right column)."""
    comps = (f"{_table_tag()}<tr><th class='comp'>tangent (prograde)</th>"
             f"<th class='comp'>{escape(tr("report.normal_trajectory_curvature"))}</th><th class='comp'>binormal</th></tr>"
             f"<tr><td class='comp' width='140'>{bf.tangent:+.3f}</td>"
             f"<td class='comp' width='140'>{bf.normal:+.3f}</td>"
             f"<td class='comp' width='140'>{bf.binormal:+.3f}</td></tr></table>"
             f"<p class='muted'>{escape(tr("report.m_s_enter_principia_planner"))}</p>")
    extra = [r for r in bf.extra if not r.aux]
    return _frame_caption(bf.frame) + comps + (_kv_table(extra) if extra else "")


def _burn_selector(n, ev, selected):
    """Frame selection buttons + components for event n."""
    k_sel = selected.get(n, 0)
    out = [f"<p><b>{escape(tr("report.manoeuvre_components_frame"))}</b></p>", '<table cellspacing="4" cellpadding="6"><tr>']
    for k, bf in enumerate(ev.burn_frames):
        on = k == k_sel
        bg, fg = (colors.accent, colors.bg) if on else (colors.panel, colors.text)
        out.append(f'<td style="background-color: {bg}; border: 1px solid {colors.orbit};">'
                   f'<a class="btn" href="frame:{n}:{k}" style="color: {fg};">{escape(bf.label)}</a></td>')
    out.append("</tr></table>")
    out.append(_burn_frame_body(ev.burn_frames[k_sel]))
    return "\n".join(out)


def _section(h, sid, title, body, collapsed, color=None, badge=""):
    """Collapsible section: a ▼/▶ header and the content (omitted when collapsed)."""
    style = f" style='color: {color};'" if color else ""
    badge = f" <span class='muted' style='font-size: 9pt;'>{escape(badge)}</span>" if badge else ""
    closed = sid in collapsed
    h.append(f"<a name='{sid}'></a><h2{style}><a class='toggle' href='toggle:{sid}' "
             f"style='color: {color or colors.text};'>{'▶' if closed else '▼'} {escape(title)}</a>{badge}</h2>")
    if not closed:
        h.append(body())


DETAILS = "details"      # identifier of the section with the computation details (right column)


def section_ids(plan):
    """Identifiers of all collapsible sections (for "Collapse all")."""
    ids = {"budget", "timeline", "conventions"} | {f"ev{n}" for n in range(1, len(plan.events) + 1)}
    return ids | {DETAILS} if plan.details else ids


def default_collapsed(plan):
    """Sections collapsed when the plan is first shown: the computation details."""
    return {DETAILS} if plan.details else set()


def _summary_html(plan):
    """Key facts of the computation under the budget: label and value in the full text colour (brighter
    than the muted sentences), the most important values bold, a failure in the warning colour."""
    rows = []
    for label, value, *emphasis in plan.summary:
        style = f"color: {colors.burn if emphasis and emphasis[0] == 'warn' else colors.text};"
        value = escape(value)
        if emphasis:
            value = f"<b>{value}</b>"
        rows.append(f'<tr><td style="color: {colors.text}; padding-right: 14px;">{escape(label)}</td>'
                    f'<td style="{style}">{value}</td></tr>')
    return ('<table cellspacing="0" cellpadding="0"><tr><td style="padding-top: 14px;">'
            f"<p class='auxhead' style='margin-top: 0; color: {colors.text};'>"
            f"{escape(tr('report.about_computation'))}</p>"
            '<table cellspacing="0" cellpadding="2">' + "".join(rows) + "</table></td></tr></table>")


def _details_html(plan, collapsed):
    """The computation sentences that are not in the summary (model, method, RCS limits ...) as a collapsible
    section of the right column: the title bold in the accent colour, the text in a box of the panel colour."""
    closed = DETAILS in collapsed
    title = (f"<a name='{DETAILS}'></a><a class='toggle' href='toggle:{DETAILS}' "
             f"style='color: {colors.accent}; font-weight: bold;'>{'▶' if closed else '▼'} "
             f"{escape(tr('report.computation_details'))}</a>")
    body = "" if closed else (
        f'<table width="100%" cellspacing="0" cellpadding="8" style="background-color: {colors.panel}; '
        f'border: 1px solid {colors.orbit};"><tr><td>'
        + "".join(f"<p class='muted' style='font-size: 9pt;'>{escape(i)}</p>" for i in plan.details)
        + "</td></tr></table>")
    return ('<table width="100%" cellspacing="0" cellpadding="0"><tr>'
            f'<td style="padding-top: 12px;">{title}{body}</td></tr></table>')


def render_html(plan, selected=None, collapsed=None):
    """selected: {event number: maneuver frame index}; the first one (heliocentric) by default.
    collapsed: set of identifiers of collapsed sections (None: the default ones, ``default_collapsed``)."""
    selected = selected or {}
    if collapsed is None:
        collapsed = default_collapsed(plan)
    h = [f"<html><head><meta charset='utf-8'><title>{escape(plan.name)}</title>"
         f"<style>{_css()}</style></head><body>"]
    h.append(f"<h1>{escape(plan.name)}</h1><p class='route'>{escape(plan.route)}</p>")

    # The most important times: the departure burn is highlighted.
    cells = []
    for label, date, *main in plan.headline:
        main = bool(main and main[0])
        color, border = (colors.burn, colors.burn) if main else (colors.text, colors.orbit)
        cells.append(f'<td style="border: 2px solid {border}; background-color: {colors.panel}; padding: 10px;">'
                     f'<span class="muted">{escape(label)}</span><br>'
                     f'<span style="color: {color}; font-size: 13pt; font-weight: bold;">{escape(date)}</span></td>')
    h.append('<table cellspacing="8"><tr>' + "".join(cells) + "</tr></table>")
    if not plan.summary:
        h.append("<p class='muted'>" + "<br>".join(escape(i) for i in plan.info) + "</p>")

    def budget():
        # A budget row's kind (manoeuvre type) sets the colour of its label, as in the event list.
        rows = [([label, value, note], "", kind_color(kind[0]) if kind else None)
                for label, value, note, *kind in plan.budget]
        rows += [([label, value, note[0] if note else ""], "total") for label, value, *note in plan.totals]
        return _table(rows, [tr("report.item"), "m/s", tr("report.notes")])

    def timeline():
        rows = []
        for n, ev in enumerate(plan.events, 1):
            badge = tr(KIND[ev.kind][1])
            badge = f"{badge} {ev.maneuver_no}" if ev.maneuver_no else badge
            # The event's kind colours the row's first cells, as in the Δv budget and the event cards.
            rows.append(([f"{n}", f"{badge}: {ev.title}", plan.event_date(ev),
                          fmt_duration(ev.since_start) if ev.since_start is not None else "",
                          fmt_duration(ev.since_point) if ev.since_point is not None else "",
                          fmt_duration(ev.since_prev[0]) if ev.since_prev else "",
                          fmt_duration(ev.since_assist[0]) if ev.since_assist else "",
                          f"{ev.dv:.1f}" if ev.dv is not None else ""], "", kind_color(ev.kind)))
        return _table(rows, ["#", tr("report.event"), plan.date_header, plan.since_start_label,
                             tr("report.from_prev_point"), tr("report.from_prev_manoeuvre"), tr("report.from_prev_assist"), "Δv\n[m/s]"],
                      color_col=1)

    # The key facts under the budget; the rest of the description (n-body report) in a column on the right, next to
    # the budget.
    summary = _summary_html(plan) if plan.summary else ""
    details = _details_html(plan, collapsed) if plan.details else ""
    if details:
        # The wide timeline below keeps the full width.
        left = []
        _section(left, "budget", tr("report.dv_budget"), budget, collapsed)
        h.append('<table width="100%" cellspacing="0" cellpadding="0"><tr>'
                 f'<td width="62%" valign="top" style="padding-right: 12px;">{"".join(left)}{summary}</td>'
                 f'<td width="38%" valign="top" style="padding-left: 12px; padding-top: 24px; '
                 f'border-left: 1px solid {colors.grid};">{details}</td></tr></table>')
    else:
        _section(h, "budget", tr("report.dv_budget"), budget, collapsed)
        if summary:
            h.append(summary)
    _section(h, "timeline", tr("report.timeline"), timeline, collapsed)

    # Event details.
    for n, ev in enumerate(plan.events, 1):
        badge = tr(KIND[ev.kind][1])
        badge = f"{badge} {ev.maneuver_no}" if ev.maneuver_no else badge

        def card(n=n, ev=ev):
            out = [_highlight(line) for line in ev.highlight]
            times = []
            if ev.since_start is not None:
                times.append([plan.since_start_label, fmt_duration(ev.since_start)])
            if ev.since_point is not None:
                times.append([tr("report.from_previous_point"), fmt_duration(ev.since_point)])
            if ev.since_prev:
                times.append([tr("report.from_previous_manoeuvre_name", name=ev.since_prev[1]),
                              fmt_duration(ev.since_prev[0])])
            if ev.since_assist:
                times.append([tr("report.from_previous_assist_name", name=ev.since_assist[1]),
                              fmt_duration(ev.since_assist[0])])
            if times:
                out.append(_kv_table(times))
            # Two columns: KSP / Principia data and auxiliary values.
            aux = []
            if ev.burn_frames:
                out.append(_burn_selector(n, ev, selected))
                bf = ev.burn_frames[selected.get(n, 0)]
                rows = [r for r in bf.extra if r.aux]
                if rows:
                    aux += [_frame_caption(bf.frame), _kv_table(rows)]
            for g in ev.groups:
                main = [r for r in g.rows if not r.aux]
                extra = [r for r in g.rows if r.aux]
                if main:
                    out += [_frame_caption(g.frame), _kv_table(main)]
                if extra:
                    aux += [_frame_caption(g.frame), _kv_table(extra)]
            notes = "".join(f"<p class='note'>{escape(note)}</p>" for note in ev.notes)
            if not aux:
                return "\n".join(out) + notes
            right = (f"<p class='auxhead'>{escape(tr("report.auxiliary_values_diagnostics"))}</p>" + "\n".join(aux))
            return ('<table width="100%" cellspacing="0" cellpadding="0"><tr>'
                    f'<td width="60%" valign="top" style="padding-right: 12px;">{"".join(out)}</td>'
                    f'<td width="40%" valign="top" style="padding-left: 12px; border-left: 1px solid {colors.grid};">'
                    f'{right}</td></tr></table>' + notes)

        _section(h, f"ev{n}", f"[{n}] {ev.title}", card, collapsed, color=kind_color(ev.kind), badge=badge)

    _section(h, "conventions", tr("report.conventions"),
             lambda: "<ul>" + "".join(f"<li class='muted'>{escape(c)}</li>" for c in plan.conventions) + "</ul>",
             collapsed)
    h.append("</body></html>")
    return "\n".join(h)
