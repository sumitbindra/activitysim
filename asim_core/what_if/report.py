"""The report: one HTML page that needs nothing else, from the plan and the results."""

from html import escape

import numpy as np
import pandas as pd

from scope import Input, Scope

W, H, L, R, T, B = 176, 84, 6, 6, 12, 20  # one small chart, and its margins


def number(v) -> str:
    """Three figures, enough to compare and short enough for a table."""
    if isinstance(v, bool | str) or v is None:
        return str(v)
    if v != v:
        return "–"
    if v == 0:
        return "0"
    digits = max(0, 2 - int(np.floor(np.log10(abs(v)))))
    text = f"{v:,.{min(digits, 6)}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def movement(y: np.ndarray) -> str:
    """What an output does as an input goes from lowest to highest. A step back smaller than a
    tenth of the whole move is left out: random draws alone can cause that."""
    size = np.ptp(y)
    if size <= 1e-3 * np.abs(y).max():
        return "no change"
    steps, ways, at = [], [], y[0]
    for v in y[1:]:  # turning points at least a tenth of the move apart
        if abs(v - at) >= size / 10:
            steps.append(np.sign(v - at))
            at = v
        elif steps and np.sign(v - at) == steps[-1]:
            at = v
    for s in steps:
        if not ways or ways[-1] != s:
            ways.append(s)
    return ", then ".join("rises" if s > 0 else "falls" for s in ways)


def _span(values) -> tuple[float, float]:
    """Lowest and highest, leaving out runs with no value."""
    values = [float(v) for v in values if v == v]
    return (min(values), max(values)) if values else (0.0, 0.0)


def _one(plan: pd.DataFrame, results: pd.DataFrame, i: Input, output: str) -> tuple[list, np.ndarray]:
    """An input's values from lowest to highest, today's among them, and the output at each."""
    mine = plan.index[(plan.kind == "today") | ((plan.kind == "one") & (plan.input == i.name))]
    x, y = plan.loc[mine, i.name].tolist(), results.loc[mine, output].to_numpy(float)
    order = (
        sorted(range(len(x)), key=lambda k: i.values.index(x[k]) if x[k] in i.values else -1)
        if i.values
        else np.argsort(x)
    )
    order = [k for k in order if np.isfinite(y[k])]
    return [x[k] for k in order], y[order]


def _chart(i: Input, output: str, x: list, y: np.ndarray, low: float, high: float) -> str:
    px = (
        np.linspace(L, W - R, len(x))
        if i.values
        else L + (np.array(x, float) - min(x)) / ((max(x) - min(x)) or 1) * (W - L - R)
    )
    py = H - B - (y - low) / ((high - low) or 1) * (H - T - B) if high > low else np.full(len(y), (H - B + T) / 2)
    now = x.index(i.default) if i.default in x else None
    points = "".join(
        f'<circle class="p{" now" if k == now else ""}" cx="{a:.1f}" cy="{b:.1f}" r="{4 if k == now else 2.5}"/>'
        f'<circle class="hit" cx="{a:.1f}" cy="{b:.1f}" r="11" data-t="{escape(i.name)} = {escape(number(x[k]))}'
        f'{" (today)" if k == now else ""}: {escape(output)} {escape(number(y[k]))}"/>'
        for k, (a, b) in enumerate(zip(px, py))
    )
    line = "" if i.values else f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in zip(px, py))}"/>'
    return (
        f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{escape(output)} against {escape(i.name)}: '
        f'{movement(y)}, from {number(y[0])} to {number(y[-1])}"><line class="base" x1="{L}" x2="{W - R}" y1="{H - B + 6}" y2="{H - B + 6}"/>'
        f'{line}{points}<text x="0" y="{H - 2}">{escape(number(y[0]))}</text>'
        f'<text x="{W}" y="{H - 2}" text-anchor="end">{escape(number(y[-1]))}</text></svg>'
    )


def _tiny(results: pd.DataFrame, output: str) -> bool:
    """Whether it's one group of several with less than 1% of the total in every run: too few people to read anything into."""
    group = output.rpartition(": ")[0]
    mine = [c for c in results if group and c.startswith(f"{group}: ")]
    return len(mine) > 1 and results[output].abs().max() < 0.01 * results[mine].abs().sum(axis=1).max()


def _facts(scope: Scope, plan: pd.DataFrame, results: pd.DataFrame, outputs: list[str]) -> list[str]:
    """What stands out, as facts: failed runs, then for each input the outputs that at least double or
    halve or end near everyone or no one, those that turn around, and inputs that do nothing."""
    facts, today = [], results.loc[0]
    if failed := int((results.problem != "").sum()):
        facts.append(
            f"<b>{failed} of {len(plan)} runs failed.</b> They are left out here, and listed at the end with the reason."
        )
    for i in scope.inputs if (plan.kind == "one").any() else []:
        name, large, turns = escape(i.name), {}, []
        moves = {o: _one(plan, results, i, o) for o in outputs}
        for o, (x, y) in moves.items():
            now = today[o]
            if len(y) < 2 or not np.isfinite(now) or _tiny(results, o):
                continue
            at = int(np.argmax(np.abs(y - now)))
            share = results[o].min() >= 0 and results[o].max() <= 1
            if now and (
                abs(y[at]) >= 2 * abs(now)
                or abs(y[at]) <= abs(now) / 2
                or (share and not 0.01 < y[at] < 0.95 and 0.01 < now < 0.95)
            ):
                large.setdefault(number(x[at]), []).append(f"{escape(o)} from {number(now)} to {number(y[at])}")
            # a turn counts when it is a good part of today's value, and of all this output does
            enough = 0.1 * max(abs(now), results[o].max() - results[o].min())
            if not i.values and "then" in (what := movement(y)) and np.ptp(y) > enough:
                turns.append(f"{escape(o)} {what} (between {number(y.min())} and {number(y.max())})")
        facts += [
            f"<b>{name}</b> at {escape(at)} (today {escape(number(i.default))}) takes {'; '.join(what)}."
            for at, what in large.items()
        ]
        if turns:
            facts.append(f"As <b>{name}</b> goes up, {'; '.join(turns)}.")
        if any(len(y) > 1 for _, y in moves.values()) and all(
            len(y) < 2 or movement(y) == "no change" for _, y in moves.values()
        ):
            facts.append(f"<b>{name}</b> made no difference to any output.")
    return facts


def _together(scope: Scope, plan: pd.DataFrame, results: pd.DataFrame, outputs: list[str]) -> str:
    mine = plan.index[(plan.kind == "together") & (results.problem == "")]
    inputs = [i for i in scope.inputs if i.dtype != "cat"]
    if len(mine) < 5 or not inputs:
        return ""
    x = pd.DataFrame({i.name: plan.loc[mine, i.name].astype(float) for i in inputs})
    chance = 2 / np.sqrt(len(mine) - 1)
    rows = []
    for o in outputs:
        v, now = results.loc[mine, o].astype(float).dropna(), float(results.at[0, o])
        low, high = _span([*v, now])
        px = lambda a: 8 + (a - low) / ((high - low) or 1) * 184  # noqa: E731
        dots = "".join(
            f'<circle class="dot" cx="{px(a):.1f}" cy="12" r="4" data-t="run {r}: {escape(o)} {number(a)}"/>'
            for r, a in v.items()
        )
        mark = f'<line class="nowline" x1="{px(now):.1f}" x2="{px(now):.1f}" y1="2" y2="22"/>' if now == now else ""
        strip = (
            f'<svg viewBox="0 0 200 24" width="200" height="24" role="img" aria-label="{escape(o)} from {number(v.min())} to {number(v.max())}">'
            f"{dots}{mark}</svg>"
        )
        cells = []
        for i in inputs:
            varied = x.loc[v.index, i.name]
            r = np.corrcoef(varied.rank(), v.rank())[0, 1] if v.nunique() > 1 and varied.nunique() > 1 else 0.0
            tint = "" if abs(r) < chance else f' style="--s:{abs(r) * 60:.0f}%" class="{"up" if r > 0 else "down"}"'
            cells.append(f"<td{tint or ' class=faint'}>{'−' if r < 0 else '+'}{abs(r):.2f}</td>")
        rows.append(
            f"<tr><th>{escape(o)}</th><td>{number(now)}</td><td>{number(v.min())}</td><td>{number(v.max())}</td><td>{strip}</td>{''.join(cells)}</tr>"
        )
    head = "".join(f"<th>{escape(i.name)}</th>" for i in inputs)
    return (
        f"<h2>All inputs varied at once</h2><p>{len(mine)} runs, each with every input somewhere in its range. Each dot is a run, and the upright line is today. "
        f"The last columns say how closely an output follows each input: +1, they always rise together; −1, one falls as the other rises; "
        f"near 0, no link. Grey values are small enough to be chance with this many runs.</p>"
        f'<div class="wide"><table class="num"><thead><tr><th>Output</th><th>Today</th><th>Lowest</th><th>Highest</th><th>All runs</th>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _grid(scope: Scope, plan: pd.DataFrame, results: pd.DataFrame, outputs: list[str]) -> str:
    if not (plan.kind == "one").any():
        return ""
    ok = plan.index[plan.kind != "together"]
    head = "".join(
        f"<th><b>{escape(i.name)}</b><span>{escape(', '.join(map(number, i.values)) if i.values else f'{number(i.min)} to {number(i.max)}')}"
        f"; today {escape(number(i.default))}</span></th>"
        for i in scope.inputs
    )
    rows = []
    for o in outputs:
        curves = [_one(plan, results, i, o) for i in scope.inputs]
        low, high = _span(results.loc[ok, o])
        cells = []
        for i, (x, y) in zip(scope.inputs, curves):
            if len(y) < 2:
                cells.append("<td>no runs</td>")
                continue
            what = movement(y)
            share = 0 if what == "no change" else np.ptp(y) / (high - low)
            cells.append(f'<td style="--s:{share * 26:.0f}%">{_chart(i, o, x, y, low, high)}<span>{what}</span></td>')
        rows.append(
            f"<tr><th><b>{escape(o)}</b><span>today {number(results.at[0, o])}</span></th>{''.join(cells)}</tr>"
        )
    return (
        "<h2>One input at a time</h2><p>Each chart moves one input across its range, left to right, and leaves the others as they are today. "
        "The ringed point is today. The numbers under a chart are the output at the input's lowest and highest value. "
        "Charts in a row share one scale, and a darker cell means a bigger effect on that output.</p>"
        f'<div class="wide"><table class="grid"><thead><tr><th></th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def _runs(scope: Scope, plan: pd.DataFrame, results: pd.DataFrame, outputs: list[str]) -> str:
    names = [i.name for i in scope.inputs]
    head = "".join(f"<th>{escape(n)}</th>" for n in ["Run", *names, *outputs])
    rows = []
    for n, r in plan.iterrows():
        problem = results.at[n, "problem"]
        cells = (
            f'<td colspan="{len(outputs)}">{escape(problem)}</td>'
            if problem
            else "".join(f"<td>{number(results.at[n, o])}</td>" for o in outputs)
        )
        changed = lambda i: ' class="changed"' if r[i.name] != i.default else ""  # noqa: E731
        rows.append(
            f"<tr><th>{n}</th>{''.join(f'<td{changed(i)}>{escape(number(r[i.name]))}</td>' for i in scope.inputs)}{cells}</tr>"
        )
    return (
        f"<details><summary>Every run ({len(plan)})</summary><p>Run 0 is the model as it is today. Inputs that differ from today are in bold. "
        f'The same numbers, unrounded, are in results.csv.</p><div class="wide"><table class="num"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div></details>'
    )


def _what_changes(scope: Scope) -> str:
    from changes import change_of

    def place(a: dict) -> str:
        what = next(a[k] for k in ("setting", "row", "matrix", "column") if k in a)
        what = ", ".join(what) if isinstance(what, list) else str(what)
        some = f" where {a['where']}" if a.get("where") else ""
        return f"<code>{escape(a['file'])}</code> {escape(what)}{escape(some)} ({change_of(a)})"

    rows = "".join(
        f"<tr><th>{escape(i.name)}</th><td>{'policy' if i.ptype == 'lever' else 'uncertainty'}</td><td>{escape(i.desc)}</td>"
        f"<td>{'<br>'.join(map(place, i.address))}</td></tr>"
        for i in scope.inputs
    )
    outs = "".join(
        f"<tr><th>{escape(n)}</th><td>{escape(str(o.get('desc') or ''))}</td><td><code>{escape(o['address'])}</code></td></tr>"
        for n, o in scope.outputs.items()
    )
    return (
        f"<details><summary>What each input changes, and how each output is worked out</summary><div class='wide'><table><thead><tr><th>Input</th><th>Kind</th><th>Description</th>"
        f"<th>Where it is in the model</th></tr></thead><tbody>{rows}</tbody></table></div><div class='wide'><table><thead><tr><th>Output</th><th>Description</th><th>From the model's tables</th></tr></thead>"
        f"<tbody>{outs}</tbody></table></div></details>"
    )


CSS = """
:root{--bg:#fbfbfa;--fg:#1c2024;--soft:#5b636b;--faint:#9aa1a8;--rule:#dfe2e5;--card:#fff;--line:#2a6fb8;--tint:#2a6fb8;--up:#2a6fb8;--down:#c2552d}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#15181b;--fg:#e8eaec;--soft:#a5adb5;--faint:#737b83;--rule:#30363c;--card:#1b1f23;--line:#6aa9e9;--tint:#4b8fd3;--up:#4b8fd3;--down:#d9734d;color-scheme:dark}}
:root[data-theme=dark]{--bg:#15181b;--fg:#e8eaec;--soft:#a5adb5;--faint:#737b83;--rule:#30363c;--card:#1b1f23;--line:#6aa9e9;--tint:#4b8fd3;--up:#4b8fd3;--down:#d9734d;color-scheme:dark}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1240px;margin:0 auto;padding-block:32px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
h1{font-size:28px;line-height:1.2;margin:0 0 8px;text-wrap:balance}h2{font-size:20px;margin:40px 0 6px}p,ul{max-width:72ch;margin:6px 0 14px}.sub{color:var(--soft)}
li{margin:4px 0}.wide{overflow-x:auto;margin:12px 0}table{border-collapse:collapse;font-size:13px}th,td{padding:8px 10px;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}
thead th{color:var(--soft);font-weight:600;vertical-align:bottom}tbody th{font-weight:600}
.num td{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;vertical-align:middle}.num thead th:not(:first-child){text-align:right;min-width:56px}.num tbody th{vertical-align:middle;min-width:150px}
.num td[colspan]{text-align:left;white-space:normal;color:var(--down)}.num .changed{font-weight:700}.num .faint{color:var(--faint)}
.up{background:color-mix(in srgb,var(--up) var(--s),transparent)}.down{background:color-mix(in srgb,var(--down) var(--s),transparent)}
.grid th span,.grid td span{display:block;font-weight:400;color:var(--soft);font-size:12px}.grid tbody th{position:sticky;left:0;background:var(--bg);min-width:130px;max-width:190px;z-index:1}
.grid thead th{max-width:176px;min-width:176px}.grid thead th:first-child{min-width:130px;position:sticky;left:0;background:var(--bg)}
.grid td{background:color-mix(in srgb,var(--tint) var(--s),transparent);border-left:2px solid var(--bg)}
svg{display:block}svg text{font-size:11px;fill:var(--soft);font-variant-numeric:tabular-nums}polyline{fill:none;stroke:var(--line);stroke-width:2;stroke-linejoin:round}
.p{fill:var(--line)}.p.now{fill:var(--bg);stroke:var(--line);stroke-width:2}.base{stroke:var(--rule)}.hit{fill:transparent}.dot{fill:var(--line);fill-opacity:.5}.nowline{stroke:var(--fg);stroke-width:2}
code{font:12px ui-monospace,Consolas,monospace}details{margin:28px 0}summary{cursor:pointer;font-size:17px;font-weight:600}
#tip{position:fixed;pointer-events:none;background:var(--fg);color:var(--bg);font-size:12px;padding:4px 8px;border-radius:4px;max-width:280px;z-index:5}
"""
JS = """
const tip=document.getElementById('tip');
document.addEventListener('pointermove',e=>{const t=e.target.dataset&&e.target.dataset.t;tip.hidden=!t;if(!t)return;tip.textContent=t;
const w=tip.offsetWidth,x=Math.min(e.clientX+12,innerWidth-w-8);tip.style.left=x+'px';tip.style.top=(e.clientY+16)+'px'});
"""


def html(scope: Scope, plan: pd.DataFrame, results: pd.DataFrame) -> str:
    outputs = [c for c in results if c not in ("folder", "problem")]
    facts = _facts(scope, plan, results, outputs)
    kinds = plan.kind.value_counts()
    made = ", ".join(
        t
        for t in (
            "1 as it is today",
            f"{kinds.get('one', 0)} with one input changed" if kinds.get("one") else "",
            f"{kinds.get('together', 0)} with all inputs varied" if kinds.get("together") else "",
        )
        if t
    )
    look = f"<h2>Worth a look</h2><ul>{''.join(f'<li>{f}</li>' for f in facts)}</ul>" if facts else ""
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(scope.name)}</title><style>{CSS}</style></head><body><main><h1>{escape(scope.name)}</h1>"
        f"{f'<p>{escape(scope.desc)}</p>' if scope.desc else ''}<p class='sub'>{len(plan)} runs of the model: {made}. "
        f"This report shows what the model does with these inputs. Whether that is right is for the reader to judge.</p>"
        f"{look}{_grid(scope, plan, results, outputs)}{_together(scope, plan, results, outputs)}{_what_changes(scope)}{_runs(scope, plan, results, outputs)}"
        f'</main><div id="tip" hidden></div><script>{JS}</script></body></html>'
    )
