"""Report content as text - a test helper (text reports were removed from the app)."""


def plan_text(plan):
    """Plan (report) content as plain text - for checking in tests what the report contains."""
    from hermes.report.frame_text import frame_info
    from hermes.i18n.fmt import fmt_duration
    from hermes.report.html_report import highlight_text
    from hermes.i18n import tr

    out = [plan.name, plan.name.upper(), plan.route]
    out += [f"{label}: {date}" for label, date, *_ in plan.headline]
    out += plan.info
    out += [f"{label} {value:.1f} {note}" for label, value, note, *_ in plan.budget]
    out += [f"{label} {value:.1f} {note[0] if note else ''}".rstrip() for label, value, *note in plan.totals]
    out += [tr("report.conventions") + ":"] + plan.conventions
    for n, ev in enumerate(plan.events, 1):
        out += ["", f"[{n}] {ev.title.upper()}", ev.title, plan.event_date(ev)]
        out += [highlight_text(line) for line in ev.highlight]
        if ev.since_start is not None:
            label = plan.since_start_label
            out.append(f"{label[0].upper() + label[1:]}: {fmt_duration(ev.since_start)}")
        for key, since in (("report.from_previous_manoeuvre_name", ev.since_prev),
                           ("report.from_previous_assist_name", ev.since_assist)):
            if since:
                label = tr(key, name=since[1])
                out.append(f"{label[0].upper() + label[1:]}: {fmt_duration(since[0])}")
        for bf in ev.burn_frames:
            out.append(f"{bf.label}: tangent {bf.tangent:+.3f}   normal {bf.normal:+.3f}   binormal {bf.binormal:+.3f}")
            out += [f"{row.label}: {row.value}" for row in bf.extra]
        for g in ev.groups:
            if g.frame is not None:
                out.append(" — ".join(frame_info(g.frame)))
            out += [f"{row.label}: {row.value}" for row in g.rows]
        out += ev.notes
    return "\n".join(out)
