"""The report: one HTML page that needs nothing else. Every sentence in it comes from
the numbers, by the rules in this file."""

from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .meta_model import ESTIMATES, WEAK, Answer, Findings, least, number
from .settings import SensitivityConfig, SensitivityInput, SensitivityScope

if TYPE_CHECKING:
    from .with_calibration import Calibrated

W, H = 176, 84  # one small chart
LEFT, RIGHT, TOP, BOTTOM = 6, W - 6, 12, H - 20
SIDE = {"<": "below", "<=": "at or below", ">": "above", ">=": "at or above"}


def _share(v: float) -> str:
    if v != v:
        return "–"
    if 0.005 <= v <= 0.995 or v in (0, 1):
        return f"{v:.0%}"
    return "under 1%" if v < 0.5 else "over 99%"


def _table(head: list[str], rows: list[str], kind: str = "num") -> str:
    """A table that scrolls on its own when the page is narrow. Cells are HTML."""
    top = "".join(f"<th>{h}</th>" for h in head)
    return (
        f'<div class="wide"><table class="{kind}"><thead><tr>{top}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _row(name, cells: list) -> str:
    """Cells are HTML: either all of a <td>, or what goes in one."""
    cells = [c if str(c).startswith("<td") else f"<td>{c}</td>" for c in cells]
    return f"<tr><th>{escape(str(name))}</th>{''.join(cells)}</tr>"


def _scaled(v, low: float, high: float, start: float, end: float):
    return start + (v - low) / ((high - low) or 1) * (end - start)


# --- what an output does as one input moves ----------------------------------------


def movement(y: np.ndarray) -> str:
    """What an output does as an input goes from lowest to highest. A step back smaller
    than a tenth of the whole move is left out: random draws alone can cause that."""
    size = np.ptp(y)
    if size <= 1e-3 * np.abs(y).max():
        return "no change"
    ways, at = [], y[0]
    for v in y[1:]:
        way = "rises" if v > at else "falls"
        if abs(v - at) >= size / 10:
            if not ways or ways[-1] != way:
                ways.append(way)
            at = v
        elif ways and ways[-1] == way:
            at = v
    return ", then ".join(ways)


class Curves:
    """Each output against each input, from the runs with one input changed."""

    def __init__(self, config: SensitivityConfig, plan: pd.DataFrame, results: pd.DataFrame):
        self.config, self.plan, self.results = config, plan, results

    def get(self, name: str, output: str) -> tuple[list, np.ndarray]:
        """The input's values in order, today's among them, and the output at each."""
        plan, i = self.plan, self.config.inputs[name]
        mine = (plan.kind == "today") | ((plan.kind == "one") & (plan.input == name))
        y = self.results.loc[mine, output].astype(float).dropna()
        pairs = [(plan.at[n, name], v) for n, v in y.items()]
        place = i.values.index if i.values else float
        pairs.sort(key=lambda p: place(p[0]))
        return [x for x, _ in pairs], np.array([v for _, v in pairs])


def _chart(name: str, i: SensitivityInput, output: str, x: list, y: np.ndarray, span: tuple) -> str:
    places = np.arange(len(x)) if i.values else np.array(x, float)
    across = _scaled(places, places.min(), places.max(), LEFT, RIGHT)
    up = _scaled(y, *span, BOTTOM, TOP)
    marks, numbers = [], []
    for value, v, a, b in zip(x, y, across, up, strict=True):
        now = value == i.default
        numbers.append(f"{number(v)} at {number(value)}{' (today)' if now else ''}")
        said = f"{name} = {number(value)}{' (today)' if now else ''}: {number(v)}"
        marks.append(
            f'<circle class="p{" now" if now else ""}" cx="{a:.1f}" cy="{b:.1f}" '
            f'r="{4 if now else 2.5}"/><circle class="hit" cx="{a:.1f}" '
            f'cy="{b:.1f}" r="11"><title>{escape(said)}</title></circle>'
        )
    points = [f"{a:.1f},{b:.1f}" for a, b in zip(across, up, strict=True)]
    line = "" if i.values else " ".join(points)
    label = f"{output} against {name}: {movement(y)}"
    return (
        f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-label="{escape(label)}"><desc>{escape("; ".join(numbers))}:</desc>'
        f'<line class="base" x1="{LEFT}" x2="{RIGHT}" '
        f'y1="{BOTTOM + 6}" y2="{BOTTOM + 6}"/><polyline points="{line}"/>'
        f'{"".join(marks)}<text x="0" y="{H - 2}">{number(y[0])}</text>'
        f'<text x="{W}" y="{H - 2}" text-anchor="end">{number(y[-1])}</text></svg>'
    )


def _one_at_a_time(curves: Curves, outputs: list[str]) -> str:
    if not (curves.plan.kind == "one").any():
        return ""
    head, rows = [""], []
    for name, i in curves.config.inputs.items():
        if i.values:
            values = ", ".join(map(number, i.values))
        else:
            values = f"{number(i.min)} to {number(i.max)}"
        head.append(f"<b>{escape(name)}</b><span>{escape(values)}; today {escape(number(i.default))}</span>")
    for o in outputs:
        mine = {name: curves.get(name, o) for name in curves.config.inputs}
        every = np.concatenate([y for _, y in mine.values()])
        span, cells = (every.min(), every.max()) if len(every) else (0, 0), []
        for name, (x, y) in mine.items():
            if len(y) < 2:
                cells.append("no number")
                continue
            what, share = movement(y), np.ptp(y) / ((span[1] - span[0]) or 1)
            if what != "no change" and share < 0.1:
                what = "hardly changes"  # next to what the other inputs do
            chart = _chart(name, curves.config.inputs[name], o, x, y, span)
            cells.append(f'<td style="--s:{share * 26:.0f}%">{chart}<span>{what}</span></td>')
        rows.append(_row(o, cells))
    return (
        "<h2>One input at a time</h2><p>Each chart moves one input across its range, "
        "left to right, and leaves the others as they are today. The ringed point is "
        "today. The numbers under a chart are the output at the input's lowest and "
        "highest value. Charts in a row share one scale, and a darker cell means a "
        f"bigger effect on that output.</p>{_table(head, rows, 'grid')}"
    )


def _facts(curves: Curves, outputs: list[str]) -> str:
    """What stands out: failed runs, then for each input the outputs that at least
    double or halve, those that turn around, and inputs that do nothing."""
    results, facts, turned = curves.results, [], False
    if failed := int((results.problem != "").sum()):
        facts.append(
            f"<b>{failed} of {len(results)} runs failed.</b> They are left out here, "
            "and listed at the end with the reason."
        )
    for o in outputs:
        if none := int(results.loc[results.problem == "", o].isna().sum()):
            facts.append(f"<b>{escape(o)}</b> has no number in {none} runs.")
    one = (curves.plan.kind == "one").any()
    for name, i in curves.config.inputs.items() if one else ():
        large, turns, moved = {}, [], False
        for o in outputs:
            x, y = curves.get(name, o)
            now = results.at[0, o]
            if len(y) < 2 or now != now:
                continue
            what = movement(y)
            moved |= what != "no change"
            if _few_people(results, o):
                continue
            far = int(np.argmax(np.abs(y - now)))
            if now and (abs(y[far]) >= 2 * abs(now) or abs(y[far]) <= abs(now) / 2):
                large.setdefault(number(x[far]), []).append(f"{escape(o)} from {number(now)} to {number(y[far])}")
            if "then" in what and not i.values and np.ptp(y) > 0.1 * abs(now):
                turns.append(f"{escape(o)} {what}")
        facts += [
            f"<b>{escape(name)}</b> at {escape(at)} (today {escape(number(i.default))}) takes {'; '.join(what)}."
            for at, what in large.items()
        ]
        if turns:
            facts.append(f"As <b>{escape(name)}</b> goes up, {'; '.join(turns)}.")
            turned = True
        if not moved:
            facts.append(f"<b>{escape(name)}</b> made no difference to any output.")
    if turned:
        facts.append("A small rise and fall can be chance, more so with a small sample of households.")
    items = "".join(f"<li>{f}</li>" for f in facts)
    return f"<h2>Worth a look</h2><ul>{items}</ul>" if facts else ""


def _few_people(results: pd.DataFrame, output: str) -> bool:
    """Whether it is one group of several, with less than 1% of the total in every run:
    too few people to read anything into."""
    group = output.rpartition(": ")[0]
    mine = [c for c in results if group and c.startswith(f"{group}: ")]
    total = results[mine].abs().sum(axis=1).max() if len(mine) > 1 else 0
    return results[output].abs().max() < 0.01 * total


# --- every input at once -----------------------------------------------------------


def _together(plan: pd.DataFrame, results: pd.DataFrame, outputs: list[str]) -> str:
    """How far each output goes in the runs with every input varied."""
    mine = plan.index[(plan.kind == "together") & (results.problem == "")]
    if not len(mine):
        return ""
    rows = []
    for o in outputs:
        v, now = results.loc[mine, o].astype(float).dropna(), results.at[0, o]
        if v.empty:
            continue
        span = (min(v.min(), now), max(v.max(), now)) if now == now else (v.min(), v.max())
        dots = "".join(
            f'<circle class="dot" cx="{_scaled(a, *span, 8, 192):.1f}" cy="12" r="4">'
            f"<title>run {n}: {number(a)}</title></circle>"
            for n, a in v.items()
        )
        if now == now:
            at = f"{_scaled(now, *span, 8, 192):.1f}"
            dots += f'<line class="nowline" x1="{at}" x2="{at}" y1="2" y2="22"/>'
        strip = (
            f'<svg viewBox="0 0 200 24" width="200" height="24" role="img" '
            f'aria-label="{escape(o)} in every run">{dots}</svg>'
        )
        rows.append(_row(o, [number(now), number(v.min()), number(v.max()), strip]))
    return (
        f"<h2>All inputs varied at once</h2><p>{len(mine)} real runs, each with every "
        "input somewhere in its range. Each dot is a run, and the upright line is "
        f"today.</p>{_table(['Output', 'Today', 'Lowest', 'Highest', 'All runs'], rows)}"
    )


def _against(output: str, real: pd.Series, estimated: pd.Series) -> str:
    """The model's result across, the meta-model's up, and the line where they are the
    same."""
    span = min(real.min(), estimated.min()), max(real.max(), estimated.max())
    dots = "".join(
        f'<circle class="dot" cx="{_scaled(a, *span, 6, 78):.1f}" '
        f'cy="{_scaled(b, *span, 78, 6):.1f}" r="3.5"><title>run {n}: the model gave '
        f"{number(a)}, the meta-model {number(b)}</title></circle>"
        for n, a, b in zip(real.index, real, estimated, strict=True)
    )
    return (
        '<svg viewBox="0 0 84 84" width="84" height="84" role="img" '
        f'aria-label="{escape(output)}: the model against the meta-model">'
        f'<line class="base" x1="6" y1="78" x2="78" y2="6"/>{dots}</svg>'
    )


def _meta_model(config: SensitivityConfig, outputs: list[str], found) -> str:
    """Which inputs matter, and how close the meta-model is to the model."""
    if not found:
        return (
            "<h2>The meta-model</h2><p>There is none: it needs at least "
            f"{least(len(config.inputs))} good runs with every input varied, in which "
            "an output changes. So this report doesn't say what leads to a result, or "
            "how much each input matters.</p>"
        )
    rows = []
    for o in outputs:
        if o not in found.scores.index:
            rows.append(_row(o, ["the same in every run, or missing in some"]))
            continue
        fit = found.accuracy.loc[o]
        cells = [f'<td class="up" style="--s:{r * 60:.0f}%">{_share(r)}</td>' for r in found.scores.loc[o]]
        cells.append(_against(o, found.real[o], found.estimated[o]))
        usual = _share(fit.typical)
        cells.append(f'<td class="bad">{usual} (weak)</td>' if fit.weak else usual)
        rows.append(_row(o, [*cells, _share(fit.largest)]))
    head = ["Output", *map(escape, found.scores), "Model and meta-model"]
    weak = int(found.accuracy.weak.sum())
    sums_up = "It is not weak for any output."
    if weak:
        sums_up = (
            f"It is weak for {weak} of {len(found.accuracy)} outputs. More runs with "
            "every input varied would help, and until then what it says about them is "
            "only a hint."
        )
    return (
        f"<h2>The meta-model</h2><p>It is made from the {found.runs} runs with every "
        "input varied: a formula that gives nearly the model's outputs, at once "
        f"instead of after a run. {ESTIMATES:,} of its estimates, spread evenly over "
        "the ranges, show what a few dozen runs can't: how much each input matters, "
        "and what leads to a result.</p><p><b>How much each input matters.</b> The "
        "input columns say how much of an output's ups and downs is each input's "
        "doing, and add up to 100%.</p><p><b>How close it is.</b> It was tried on "
        f"{len(found.real)} real runs that it wasn't made from. Each is a dot: across "
        "is what the model gave, up is what the meta-model gave, and on the line they "
        "are the same. The last columns are its misses, as a share of the output's "
        f"range. It is weak when it usually misses by more than {WEAK:.0%}. {sums_up}"
        f"</p>{_table([*head, 'Usually misses by', 'At most'], rows)}"
    )


def _answer(a: Answer) -> str:
    """What leads to one result, and how the answer did against real runs."""
    q = a.question
    title = f"<h3>{escape(q.output)} {SIDE[q.side]} {q.limit:g}</h3>"
    said = f"It happened in {a.runs[0]} of {a.runs[1]} runs."
    if a.note:
        return f"{title}<p>{said} {escape(a.note)}</p>"
    said += f" The meta-model's estimates, spread evenly over the ranges, have it in {_share(a.share)} of cases."
    if a.weak:
        said += " <b>The meta-model is weak for this output: take this as a hint.</b>"
    text = f"{title}<p>{said}</p>"
    if a.causes:
        items = "".join(
            f"<li><b>{escape(str(c))}</b>: {_share(c.sure)} of these cases have it, "
            f"and they are {_share(c.covers)} of all that do</li>"
            for c in a.causes
        )
        text += f"<p>It mostly happens when:</p><ul>{items}</ul>"
        if a.covers < 0.95:
            text += (
                f"<p>The other {_share(1 - a.covers)} is spread over mixes of inputs that these lines don't cover.</p>"
            )
    else:
        text += "<p>No one input, or few together, lead to it: it depends on the mix of them.</p>"
    sides = [f"{ok} of {n} runs where it said {'yes' if side else 'no'}" for side, (ok, n) in a.right.items() if n]
    text += f"<p>Checked against real runs that the meta-model wasn't made from: it was right in {' and '.join(sides)}."
    if a.off:
        text += f" Where it was wrong, the real result was within {number(a.off)} of {q.limit:g}."
    return f"{text}</p>"


# --- the details -------------------------------------------------------------------


def _what_changes(config: SensitivityConfig) -> str:
    inputs = []
    for name, i in config.inputs.items():
        places = "<br>".join(
            f"<code>{escape(a.file)}</code> {escape(a.target)}"
            f"{escape(f' where {a.where}' if a.where else '')} ({a.change})"
            for a in i.address
        )
        kind = "policy" if i.ptype == "lever" else "uncertainty"
        inputs.append(_row(name, [kind, escape(i.desc), places]))
    outs = [_row(name, [escape(o.desc), f"<code>{escape(o.address)}</code>"]) for name, o in config.outputs.items()]
    return (
        "<details><summary>What each input changes, and how each output is worked out"
        "</summary>"
        + _table(["Input", "Kind", "Description", "Where it is"], inputs, "text")
        + _table(["Output", "Description", "From the final tables"], outs, "text")
        + "</details>"
    )


def _runs(
    config: SensitivityConfig,
    plan: pd.DataFrame,
    results: pd.DataFrame,
    outputs: list[str],
) -> str:
    rows = []
    for n, r in plan.iterrows():
        cells = []
        for name, i in config.inputs.items():
            changed = ' class="changed"' if r[name] != i.default else ""
            cells.append(f"<td{changed}>{escape(number(r[name]))}</td>")
        if problem := results.at[n, "problem"]:
            cells.append(f'<td class="bad" colspan="{len(outputs)}">{escape(problem)}</td>')
        else:
            cells += [number(results.at[n, o]) for o in outputs]
        rows.append(_row(n, cells))
    head = ["Run", *map(escape, [*config.inputs, *outputs])]
    return (
        f"<details><summary>Every run ({len(plan)})</summary><p>Run 0 is the model as "
        "it is today. Inputs that differ from today are in bold. The same numbers, "
        f"unrounded, are in results.csv.</p>{_table(head, rows)}</details>"
    )


def _sample(runs: list, whole: int | None) -> str:
    """How many households each run had, of how many the model has."""
    if None in runs or not runs:
        return "The model doesn't write its households table, so their number isn't known."
    each = " to ".join(f"{n:,}" for n in sorted({min(runs), max(runs)}))
    if not whole:
        return f"Each run had {each} households."
    each = "all" if min(runs) == whole else f"{each} of"
    return f"Each run had {each} the model's {whole:,} households."


COLORS = (
    "--bg:{};--fg:{};--soft:{};--rule:{};--line:{};--bad:{}",
    ("#fbfbfa", "#1c2024", "#5b636b", "#dfe2e5", "#2a6fb8", "#b3441c"),
    ("#15181b", "#e8eaec", "#a5adb5", "#30363c", "#6aa9e9", "#e0835f"),
)
CSS = """
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
main{max-width:1240px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:28px;line-height:1.2;margin:0 0 8px}h2{font-size:20px;margin:40px 0 6px}
h3{font-size:16px;margin:24px 0 4px}p,ul{max-width:72ch;margin:6px 0 14px}
.sub{color:var(--soft)}li{margin:4px 0}.wide{overflow-x:auto;margin:12px 0}
table{border-collapse:collapse;font-size:13px}
th,td{padding:8px 10px;border-bottom:1px solid var(--rule);text-align:left}
th,td{vertical-align:top}thead th{color:var(--soft);vertical-align:bottom}
.num td{text-align:right;font-variant-numeric:tabular-nums;vertical-align:middle}
.num th{vertical-align:middle}.num thead th:not(:first-child){text-align:right}
.bad{color:var(--bad)}.changed{font-weight:700}
.up{background:color-mix(in srgb,var(--line) var(--s),transparent)}
.grid span{display:block;font-weight:400;color:var(--soft);font-size:12px}
.grid th{max-width:176px}.grid tr>:first-child{position:sticky;left:0;z-index:1}
.grid tr>:first-child{background:var(--bg);min-width:120px}
.grid td{background:color-mix(in srgb,var(--line) var(--s),transparent)}
.grid td{border-left:2px solid var(--bg)}svg{display:block}
svg text{font-size:11px;fill:var(--soft)}.p{fill:var(--line)}.hit{fill:transparent}
polyline{fill:none;stroke:var(--line);stroke-width:2;stroke-linejoin:round}
.now{fill:var(--bg);stroke:var(--line);stroke-width:2}.base{stroke:var(--rule)}
.dot{fill:var(--line);fill-opacity:.5}.nowline{stroke:var(--fg);stroke-width:2}
code{font:12px ui-monospace,Consolas,monospace}details{margin:28px 0}
summary{cursor:pointer;font-size:17px;font-weight:600}
"""


# --- what should happen ------------------------------------------------------------


def _expected(config: SensitivityConfig, verdicts: list, before: dict | None = None) -> str:
    """Each rule under expect, what the model does, and where to look if that isn't it. ``before``: what came of
    the rules before the calibration, by input and output."""
    if not verdicts:
        return ""
    rows, sizes, sources = [], any(v.rule.elasticity for v in verdicts), any(v.rule.source for v in verdicts)
    for v in verdicts:
        does = "–"
        if v.ends:
            does = f"{v.does}: {number(v.ends[0])} to {number(v.ends[1])}"
        cells = [escape(v.rule.says(v.output))]
        if before:
            was = before.get(v.key, {})
            cells.append("–" if not was else f"{number(was['low'])} to {number(was['high'])} ({was['result']})")
        cells += [
            does,
            escape(v.result) if v.holds else f'<td class="bad"><b>{escape(v.result)}</b></td>',
        ]
        if sizes and v.rule.elasticity:
            low, high = v.rule.elasticity
            said = f"{number(v.size)}, expected {low:g} to {high:g}" if v.size is not None else "not known"
            cells.append(f'<td class="bad">{said}</td>' if v.size_fits is False else said)
        elif sizes:
            cells.append("")
        if sources:
            cells.append(escape(v.rule.source))
        rows.append(_row(f"{v.rule.when} up", cells))
    head = ["When only this goes", "Expected"]
    head += ["Before calibration", "After calibration", "Result now"] if before else ["What the model does", "Result"]
    head += ["Elasticity"] * sizes + ["Source"] * sources
    good, all_ = sum(v.holds for v in verdicts), len(verdicts)
    text = (
        f"<h2>Does it respond as expected?</h2><p>{good} of {all_} responses are as expected. The rules are those "
        "under expect in sensitivity.yaml. A change of less than 1% of today's value counts as no response."
    )
    if sizes:
        text += (
            " An elasticity is how many percent the output changes for each percent of the input, close to today's "
            "value. One outside its range is worth a look, but can have a good reason, such as very short trips."
        )
    text += f"</p>{_table(head, rows, 'text')}"
    places = []  # outputs of the same step share their coefficients
    for v in verdicts:
        if v.holds or not v.ends:
            continue
        same = next((p for p in places if p[0].rule.when == v.rule.when and p[0].look_at == v.look_at), None)
        if same:
            same.append(v)
        else:
            places.append([v])
    return text + "".join(map(_where_to_look, places))


def _where_to_look(verdicts: list) -> str:
    v = verdicts[0]
    outputs = ", ".join(x.output for x in verdicts)
    title = f"<h3>Where to look: {escape(v.rule.when)}, and {escape(outputs)}</h3>"
    if not v.look_at:
        return f"{title}<p>No step's utilities were found that make this output.</p>"
    text = title
    for look in v.look_at:
        if not look.coefficients:
            text += (
                f"<p>No formula in <code>{escape(look.file)}</code> ({escape(look.step)}) uses this input, or what "
                "the annotate files work out from it. It can still matter through the choices made before.</p>"
            )
            continue
        rows = []
        for name, (value, used) in sorted(look.coefficients.items(), key=lambda c: -c[1][0]):
            more = f"; and {len(used) - 4} more" if len(used) > 4 else ""
            rows.append(_row(name, [number(value), escape("; ".join(used[:4]) + more)]))
        text += (
            f"<p>{escape(look.step)} makes it. These are the coefficients in <code>{escape(look.file)}</code> that "
            f"go with this input, the highest first.</p>{_table(['Coefficient', 'Value', 'Used for'], rows, 'text')}"
        )
    return text


def page(name: str, content: str) -> str:
    """The page around its content. Both are HTML."""
    light, dark = (COLORS[0].format(*c) for c in COLORS[1:])
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta '
        'name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{name}</title><style>:root{{{light};color-scheme:light dark}}"
        f"@media(prefers-color-scheme:dark){{:root{{{dark}}}}}{CSS}</style></head>"
        f"<body><main><h1>{name}</h1>{content}</main></body></html>\n"
    )


def html(
    config: SensitivityConfig,
    plan: pd.DataFrame,
    results: pd.DataFrame,
    found: Findings | None = None,
    households: list | None = None,
    all_households: int | None = None,
    expected: list | None = None,
    calibrated: Calibrated | None = None,
) -> str:
    """The whole page. ``calibrated``: what the calibration before the tests did, for one page of both."""
    outputs = [c for c in results if c not in ("folder", "problem")]
    curves, kinds = Curves(config, plan, results), plan.kind.value_counts()
    made = ", ".join(
        f"{kinds[kind]} {what}"
        for kind, what in (
            ("today", "as it is today"),
            ("one", "with one input changed"),
            ("together", "with every input varied"),
            ("check", "to check what those say"),
        )
        if kind in kinds
    )
    answers = "".join(map(_answer, found.answers)) if found else ""
    if answers:
        answers = f"<h2>What leads to the results you asked about</h2>{answers}"
    name, about, meta_model, files = escape(config.scope.name), "", "", ""
    says = "This report shows what the model does with these inputs. Whether that is right is for the reader to judge."
    if calibrated:
        if name == SensitivityScope().name:
            name = "Calibration and sensitivity tests"
        about = "The model was calibrated to its targets, and then tested with the new coefficients. "
        says = "Below, today means the calibrated model, with nothing else changed."
        if calibrated.stopped:
            about, says = "", ""
        files = calibrated.files_behind
    if (plan.kind == "together").any() or not calibrated:
        meta_model = _meta_model(config, outputs, found)
    return page(
        name,
        f"<p>{escape(config.scope.desc)}</p>"
        f'<p class="sub">{about}{len(plan)} runs of the model: {made}. '
        f"{_sample(households or [], all_households)} {says}</p>"
        f"{calibrated.html(config, expected or []) if calibrated else ''}"
        f"{_expected(config, expected or [], calibrated and not calibrated.stopped and calibrated.before)}"
        f"{_facts(curves, outputs)}{answers}{meta_model}"
        f"{_one_at_a_time(curves, outputs)}{_together(plan, results, outputs)}"
        f"{_what_changes(config)}{_runs(config, plan, results, outputs)}{files}",
    )
