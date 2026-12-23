"""Starts a scope file, finds inputs and outputs by a word, and writes the chosen ones into the file.

An input is found by its name in the model's files, or by what a formula says it is for: "parking"
finds the column PRKCST, because a formula described as a parking cost uses it.
"""

import csv
import fnmatch
import re
import shlex
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from . import changes
from .scope import Command, ScopeError, _option, load_yaml

MOST = 30  # matches to list
WORD = re.compile(r"[A-Za-z_]\w*")
QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")

USUAL = {  # outputs offered: every ActivitySim model has these tables
    "cars per household": "households.auto_ownership.mean()",
    "households by number of cars": "households.auto_ownership.value_counts(normalize=True)",
    "tours per person": "len(tours) / len(persons)",
    "tours by mode": "tours.tour_mode.value_counts(normalize=True)",
    "tours by purpose": "tours.primary_purpose.value_counts() / len(persons)",
    "trips per person": "len(trips) / len(persons)",
    "trips by mode": "trips.trip_mode.value_counts(normalize=True)",
}
START = ["cars per household", "tours per person", "tours by mode"]  # in a new file


def _settings(part, path: str = "") -> Iterator[tuple[str, object]]:
    for k, v in part.items() if isinstance(part, dict) else []:
        if isinstance(v, dict):
            yield from _settings(v, f"{path}{k}.")
        elif isinstance(v, (int, float, bool)):
            yield f"{path}{k}", v


def _rows(path: Path) -> list[list[str]]:
    """A CSV's rows, without those commented out."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.reader(f) if r and not r[0].lstrip().startswith("#")]


@dataclass
class Match:
    address: dict
    now: str = ""  # today's value, in words
    why: str = ""  # the formula it was found by, if not by its name
    also: list[dict] = field(default_factory=list)  # where else the model has the same one, with the same value
    title: str = ""  # its name, if it isn't the address's

    @property
    def name(self) -> str:
        return self.title or str(
            next(self.address[k] for k in ("setting", "row", "matrix", "column") if k in self.address)
        )

    @property
    def files(self) -> str:
        return ", ".join(dict.fromkeys(a["file"] for a in [self.address, *self.also]))


class Model:
    """What the model's files have that can be an input, and the formulas that use it."""

    def __init__(self, command: Command):
        self.command, self.files = command, changes.Files(command.configs, command.data)
        self.configs: dict[str, Path] = {}  # the file the model reads for each name
        for p in (p for c in command.configs for p in sorted(c.iterdir()) if p.suffix in (".yaml", ".csv")):
            if p.suffix == ".csv" or changes.readable(p):
                self.configs.setdefault(p.name, p)
        self.data: dict[str, Path] = {}
        for p in (p for d in command.data for p in sorted(d.iterdir()) if p.suffix in (".csv", ".omx")):
            if self.files.reads(p):
                self.data.setdefault(p.name, p)
        self.sheets = {n: _rows(p) for n, p in self.configs.items() if p.suffix == ".csv"}
        # another settings_file, for another way to run the model, is there but this command doesn't read it
        self.chain = self.files.chain(command.settings_file)
        self.not_read = {
            n
            for n, p in self.configs.items()
            if p.suffix == ".yaml" and n not in self.chain and set(self.files.chain(n)) & set(self.chain)
        }
        self.settings = {
            n: dict(_settings(self.files.own_settings(n)))
            for n, p in self.configs.items()
            if p.suffix == ".yaml" and n not in self.not_read
        }
        self.renamed = {  # a column's name in a data file: its name in the model
            (str(t.get("filename")), old): new
            for t in self.files.settings_of(command.settings_file).get("input_table_list") or []
            for old, new in (t.get("rename_columns") or {}).items()
        }

        # a coefficient that differs by purpose has a row for each. One with a constant's name is used in its place
        self.by_purpose: dict[tuple[str, str], list[dict]] = {}
        for n in self.settings:
            whole = self.files.settings_of(n)
            for r in self.sheets.get(str(whole.get("COEFFICIENT_TEMPLATE")), [])[1:]:
                rows = [
                    {"file": str(whole.get("COEFFICIENTS")), "row": c}
                    for c in dict.fromkeys(map(str.strip, r[1:]))
                    if c
                ]
                self.by_purpose[n, r[0].strip()] = rows

    def constant(self, file: str, setting: str, why: str = "") -> Match:
        """A constant, or the coefficients that the model uses in its place."""
        name = setting.split(".")[-1]
        if not (rows := self.by_purpose.get((file, name))):
            return Match({"file": file, "setting": setting}, str(self.settings[file][setting]), why)
        value = {(n, r): v for n, r, v in self.coefficients()}
        now = dict.fromkeys(value.get((a["file"], a["row"]), "") for a in rows)
        return Match(rows[0], ", ".join(now), why, rows[1:], name)

    def coefficients(self) -> Iterator[tuple[str, str, str]]:
        for n, rows in self.sheets.items():
            if rows and rows[0][:2] == ["coefficient_name", "value"]:
                yield from ((n, r[0].strip(), r[1]) for r in rows[1:] if len(r) > 1)

    def columns(self) -> Iterator[tuple[str, str]]:
        for n, p in self.data.items():
            if p.suffix == ".csv":
                yield from ((n, c) for c in pd.read_csv(p, nrows=0))

    def matrices(self) -> Iterator[tuple[str, str, int]]:
        """SOV_TIME__AM, SOV_TIME__MD...: one line for all periods."""
        for n, p in self.data.items():
            if p.suffix == ".omx":
                groups: dict[str, int] = {}
                with changes._tables().open_file(str(p)) as f:
                    for m in f.root.data._v_children:
                        g = re.sub(r"__.*", "__*", m)
                        groups[g] = groups.get(g, 0) + 1
                yield from ((n, g, k) for g, k in groups.items())

    def formulas(self) -> Iterator[tuple[str, str]]:
        """What each formula says it is, and the formula."""
        for rows in self.sheets.values():
            head = [h.strip().lower() for h in rows[0]] if rows else []
            if "expression" in head:
                at, said = (
                    head.index("expression"),
                    [head.index(h) for h in ("description", "target", "label") if h in head],
                )
                for r in (r for r in rows[1:] if len(r) > at):
                    yield "; ".join(r[k].strip() for k in said if k < len(r) and r[k].strip()), r[at]

    def find(self, words: str) -> list[Match]:
        """Every number whose name has the words, or that a formula with them in its description uses."""
        wanted = words.lower().split()
        has = lambda s: all(w in str(s).lower() for w in wanted)  # noqa: E731
        # a name in a formula: what the formula is for. Matrices are named in quotes, and the rest are not
        used: dict[str, str] = {}
        skims: dict[str, str] = {}
        for said, formula in self.formulas():
            if has(said):
                for w in WORD.findall(QUOTED.sub("", formula)):
                    used.setdefault(w, said.split("; ")[0])
                for w in WORD.findall(" ".join(QUOTED.findall(formula))):
                    skims.setdefault(w, said.split("; ")[0])
        found = []
        columns: dict[str, list[tuple[str, str]]] = {}
        for n, c in self.columns():
            name = self.renamed.get((n, c), c)
            if has(c) or has(name) or (name in used and not name.endswith("_id")):
                columns.setdefault(n, []).append((c, "" if has(c) or has(name) else used[name]))
        for n, some in columns.items():
            table = pd.read_csv(self.data[n], usecols=[c for c, _ in some]).select_dtypes("number")
            for c, why in (x for x in some if x[0] in table):
                now = f"average {table[c].mean():.4g}, from {table[c].min():.4g} to {table[c].max():.4g}"
                found.append(Match({"file": n, "column": c}, now, why))
        found += self._matrices_found(words, has, skims)
        same: dict[tuple, Match] = {}  # one line for a constant that several files have, with one value
        for n, some in self.settings.items():
            for k in some:
                last = k.split(".")[-1]
                if has(k) or ("." in k and last in used):
                    m = self.constant(n, k, "" if has(k) else used[last])
                    if (was := same.setdefault((k, m.now), m)) is not m:
                        was.also += [m.address, *m.also]
        for n, r, v in self.coefficients():
            if has(r):
                m = Match({"file": n, "row": r}, v)
                if (was := same.setdefault((r, v), m)) is not m:
                    was.also.append(m.address)
        # the very name first. Then data and settings: they are what a policy or a forecast changes, and
        # coefficients can be hundreds
        order = ["column", "matrix", "setting", "column why", "setting why", "matrix why", "row"]
        place = lambda m: order.index(
            ("setting" if m.title else changes.kind_of(m.address, "")) + (" why" if m.why else "")
        )  # noqa: E731
        named = lambda m: words.lower() in (m.name.lower(), m.name.lower().split(".")[-1])  # noqa: E731
        return sorted([*found, *same.values()], key=lambda m: (not named(m), place(m)))

    def _matrices_found(self, words: str, has, skims: dict[str, str]) -> list[Match]:
        found, by_name = [], {}
        for n, g, k in self.matrices():
            core = g.removesuffix("__*")
            if has(g):
                by_name.setdefault(n, []).append((g, k))
            if has(g) or core in skims:
                now = f"{k} matri{'x' if k == 1 else 'ces'}"
                found.append(Match({"file": n, "matrix": g}, now, "" if has(g) else skims[core]))
        for n, some in by_name.items():  # one line for all of them, when a pattern can say it
            at = some[0][0].lower().find(words.lower())
            pattern = f"*{some[0][0][at : at + len(words)]}*"
            if len(some) > 1 and at >= 0 and all(fnmatch.fnmatchcase(g, pattern) for g, _ in some):
                found.insert(
                    0, Match({"file": n, "matrix": pattern}, f"{sum(k for _, k in some)} matrices, all those below")
                )
        return found

    def copies(self, address: dict) -> list[Match]:
        """Everywhere the model has and uses the same constant, or the same coefficient with the same value."""
        name = str(address.get("setting", ""))
        if "row" in address:
            name = next((f"CONSTANTS.{k}" for (_, k), rows in self.by_purpose.items() if address in rows), "")
        # ActivitySim's own options have the same names in many files, for one step each
        files = self.settings if "." in name else self.chain if address["file"] in self.chain else []
        same = [self.constant(n, name) for n in files if name in self.settings.get(n, {})]
        if same or "row" not in address:
            return same
        rows = list(self.coefficients())
        mine = {v for n, r, v in rows if (n, r) == (address["file"], str(address["row"]))}
        return [Match({"file": n, "row": r}, v) for n, r, v in rows if r == str(address["row"]) and v in mine]

    def uses(self, address: dict) -> bool:
        """Whether anything in the model's formulas and settings names it. (Code can too, so no is only a hint.)"""
        if "setting" in address:
            if "." not in str(address["setting"]):
                return True  # one of ActivitySim's own settings, which its code reads
            names = [next(k for k in reversed(str(address["setting"]).split(".")) if not k.isdigit())]
        elif "row" in address:
            names = [str(address["row"])]
        elif "column" in address:
            c = address["column"]
            names = [c, self.renamed.get((address["file"], c), c)]
        else:
            wanted = [address["matrix"]] if isinstance(address["matrix"], str) else address["matrix"]
            names = [
                g.removesuffix("__*")
                for _, g, _ in self.matrices()
                if any(fnmatch.fnmatchcase(g, w) or fnmatch.fnmatchcase(w, g) for w in wanted)
            ]
        return any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", self._text()) for n in names)

    def _text(self) -> str:
        """Everything the model's files say, except where a coefficient gets its value and lists of columns to keep."""
        if not hasattr(self, "_said"):
            parts = [
                " ".join(r[1:] if rows[0][0] == "coefficient_name" else r)
                for rows in self.sheets.values()
                if rows
                for r in rows[1:]
            ]
            for n in self.settings:
                whole = self.files.settings_of(n)
                for t in whole.get("input_table_list") or []:
                    for k in ("keep_columns", "drop_columns", "rename_columns", "recode_columns"):
                        t.pop(k, None)
                parts += changes._texts(whole)
            folders = self.command.start
            for w, after in zip(folders, folders[1:]):  # a region's own steps, in Python
                if w in ("-e", "--ext"):
                    parts += [p.read_text(encoding="utf-8") for p in (self.command.folder / after).rglob("*.py")]
            self._said = "\n".join(parts)
        return self._said

    def processes(self) -> int:
        """How many processes one run starts."""
        s, given = (
            self.files.settings_of(self.command.settings_file),
            _option(self.command.start, "-m", "--multiprocess"),
        )
        if given and given.isdigit():
            return int(given)
        if given is None and not s.get("multiprocess"):
            return 1
        steps = [t.get("num_processes") for t in s.get("multiprocess_steps") or [] if isinstance(t, dict)]
        return max([n for n in [s.get("num_processes"), *steps] if isinstance(n, int)], default=1) or 1


# --- writing the file ---------------------------------------------------------------------------


def _line(address: dict) -> str:
    return yaml.safe_dump(address, default_flow_style=True, sort_keys=False, width=10**6).strip()


def _ask(question: str, default: str = "") -> str:
    try:
        return input(f"{question}{f' [{default}]' if default else ''}: ").strip() or default
    except EOFError:
        raise ScopeError(f"no answer to: {question}") from None


def _plain(v: float) -> float:
    return int(v) if v == int(v) else v


def _number(question: str, default: str) -> float:
    while True:
        try:
            return _plain(float(_ask(question, default)))
        except ValueError:
            print("  a number, please")


def picks(said: str, most: int) -> list[int] | None:
    """Numbers from a list: "1 3", or "1-4" for all from 1 to 4. None if it says anything else."""
    parts = re.findall(r"(\d+)\s*-\s*(\d+)|(\d+)|([^\s,])", said)
    found = [n for a, b, one, _ in parts for n in (range(int(a), int(b) + 1) if a else [int(one or 0)])]
    if any(other for *_, other in parts) or max(found, default=0) > most:
        return None
    return [n for n in dict.fromkeys(found) if n]


STARTER = """\
# {title}. What each part means: asim_core/what_if/README.md
scope:
    name: {title}
model:
    command: {command}
    # settings: {{households_sample_size: 10000}}   # settings for these runs only
runs:
    one_at_a_time: 4      # values to try for each input, with the others as they are today
    # together: 30        # runs with every input varied at once (without this line: 10 for each input)
    checks: 6             # more runs, to check what the runs above seem to say
    at_once: 1            # runs at the same time: each needs the memory of one model run
random_seed: 1234

# To add one: what_if add {file} parking
inputs:

outputs:
{outputs}

# What leads to a result that would worry you?
# what_leads_to:
#     - cars per household > 2
"""


def _entry(name: str, given: dict, pad: str = "    ", notes: dict | None = None) -> str:
    """One input's or output's lines in the file."""
    lines = [f"{pad}{_line({name: 0})[1:-4]}:"]
    for k, v in given.items():
        if k == "address" and isinstance(v, list):
            lines += [f"{pad * 2}address:", *(f"{pad * 3}- {_line(a)}" for a in v)]
        else:
            text = _line(v) if isinstance(v, dict) else yaml.safe_dump({k: v}, width=10**6)[len(k) + 1 :].strip()
            lines.append(f"{pad * 2}{k}: {text}{f'   # {notes[k]}' if notes and k in notes else ''}")
    return "\n".join(lines) + "\n"


def insert(path: Path, section: str, entry: str) -> None:
    """Put an entry at the end of a section, and leave the rest of the file as it is, comments too."""
    old = path.read_text(encoding="utf-8")
    lines = old.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    empty = rf"{section}:\s*(null|~|\{{\}})?\s*(#.*)?$"  # or with entries on the lines below
    start = next((n for n, x in enumerate(lines) if re.match(empty, x)), None)
    if start is None:
        raise ScopeError(f"{path} has no line '{section}:' to add this under:\n\n{entry}")
    lines[start] = re.sub(r":\s*(null|~|\{\})", ":", lines[start])
    end = last = start + 1
    while end < len(lines) and not re.match(r"[^\s#]", lines[end]):
        end += 1
        if re.match(r"\s+[^\s#]", lines[end - 1]):
            last = end  # after the last entry, before the blank lines and comments that follow it
    pad = next((m[1] for x in lines[start + 1 : end] if (m := re.match(r"(\s+)[^\s#]", x))), "    ")
    entry = re.sub(r"^( {4})+", lambda m: pad * (len(m[0]) // 4), entry, flags=re.M)
    new = "".join([*lines[:last], entry, *lines[last:]])
    before, after = yaml.safe_load(old), yaml.safe_load(new)
    added = yaml.safe_load(entry)
    if after != {**before, section: {**(before.get(section) or {}), **added}}:
        raise ScopeError(f"{path} isn't laid out in a way this can add to. Paste this under '{section}:'\n\n{entry}")
    path.write_text(new, encoding="utf-8")


def init(path: Path, command: str) -> int:
    """Write a starter file for a model, given the line it is run with."""
    if path.exists():
        raise ScopeError(f"{path} exists already: give another name")
    command = command or _ask("The line you run the model with, such as activitysim run -c configs -d data")
    Command.parse(command, path.resolve().parent)
    path.write_text(
        STARTER.format(
            title=path.stem.replace("_", " "),
            command=yaml.safe_dump(command, width=10**6).removesuffix("...\n").strip(),
            file=shlex.quote(path.name),
            outputs="".join(_entry(o, {"kind": "info", "address": USUAL[o]}) for o in START).rstrip(),
        ),
        encoding="utf-8",
    )
    print(f"Wrote {path}. Next, add what to vary: what_if add {shlex.quote(str(path))} parking")
    return 0


def add(path: Path, words: str, pick: str | None = None, name: str | None = None, low=None, high=None) -> int:
    """List the inputs and outputs that fit the words, ask which one, and write it into the file."""
    text = load_yaml(path)
    given = ((text or {}).get("model") or {}).get("command")
    if not given:
        raise ScopeError(f"{path}: model: needs command, the line you run the model with")
    model = Model(Command.parse(given, path.resolve().parent))
    found = model.find(words)
    have = {**(text.get("inputs") or {}), **(text.get("outputs") or {})}
    outputs = [o for o in USUAL if o not in have and all(w in o for w in words.lower().split())]
    shown = found[: MOST - len(outputs)]
    if not shown and not outputs:
        print("Nothing in the model's files or formulas has that in its name or description. Try one word of it.")
        return 1
    if shown:
        print("Inputs")
    for n, m in enumerate(shown, 1):
        print(f"{n:3}  {m.name}  in {m.files}, today {m.now}{f'  (used for: {m.why[:70]})' if m.why else ''}")
    if len(found) > len(shown):
        print(f"     and {len(found) - len(shown)} more: add a word")
    if outputs:
        print("Outputs")
    for n, o in enumerate(outputs, len(shown) + 1):
        print(f"{n:3}  {o}")
    most, chosen = len(shown) + len(outputs), None
    while chosen is None:
        said = pick if pick is not None else _ask("Which number (1 3 or 1-4 for several; Enter for none)")
        chosen = picks(said, most)
        if chosen is None:
            if pick is not None:
                raise ScopeError(f"--pick {pick}: numbers from 1 to {most}, please")
            print(f"  numbers from 1 to {most}, please")
    for o in (outputs[n - 1 - len(shown)] for n in chosen if n > len(shown)):
        insert(path, "outputs", _entry(o, {"kind": "info", "address": USUAL[o]}))
        print(f"Added the output {o}")
    if inputs := [shown[n - 1] for n in chosen if n <= len(shown)]:
        _add_input(path, model, inputs, have, words, name, low, high, asks=pick is None)
    return 0


def _add_input(
    path: Path, model: Model, chosen: list[Match], have: dict, words: str, name, low, high, asks: bool
) -> None:
    addresses: list[dict] = []
    for m in chosen:
        together = next((a for a in addresses if "matrix" in a and a["file"] == m.address["file"]), None)
        if together and "matrix" in m.address:  # one address for several matrices of a file
            before = together["matrix"]
            together["matrix"] = [*(before if isinstance(before, list) else [before]), m.address["matrix"]]
            continue
        addresses += map(dict, [m.address, *m.also])
        if m.also:
            print(f"  changes all {len(m.also) + 1} places that have it, in {m.files}")
    first = addresses[0]
    where = f"inputs: {words}"
    today = [model.files.today(a, where) for a in addresses]
    multiplied = changes.change_of(first) == "multiply"
    if not multiplied and any(v != today[0] for v in today):
        multiplied, addresses = True, [{**a, "change": "multiply"} for a in addresses]
        print(f"  they differ today ({', '.join(map(str, today))}), so the input multiplies them")
    added = all(changes.stuck_at_zero(a, v) for a, v in zip(addresses, today))
    if added:
        multiplied, addresses = False, [{**a, "change": "add"} for a in addresses]
        print("  it is 0 everywhere today, so the input adds to it")
    entry: dict = {"ptype": "lever"}
    if not multiplied and isinstance(today[0], bool):
        entry["dtype"] = "bool"
    else:
        now = 1 if multiplied else 0 if added else today[0]
        ends = sorted([now / 2, now * 2]) if now else [0, 1]
        ends = [float(f"{e:.4g}") for e in ends]
        what = "times today's" if multiplied else "added to today's 0" if added else f"today {now}"
        if asks and low is None:
            low = _number(f"Lowest ({what})", f"{ends[0]:g}")
        if asks and high is None:
            high = _number("Highest", f"{ends[1]:g}")
        low, high = (ends[0] if low is None else low), (ends[1] if high is None else high)
        if not low < high:
            raise ScopeError(f"the lowest, {low:g}, has to be below the highest, {high:g}")
        if not low <= now <= high:
            raise ScopeError(f"{low:g} to {high:g} has to include today's, {now:g}, as every run is compared with it")
        entry |= {"min": _plain(low), "max": _plain(high)}
    default = words if len(words.split()) > 1 or chosen[0].why else chosen[0].name.split(".")[-1].strip("*_")
    name = name or (_ask("Name for the report", default) if asks else default)
    if name in have:
        raise ScopeError(f"{path} has an input or output called {name} already: give another name")
    entry["address"] = addresses if len(addresses) > 1 else addresses[0]
    notes = {"ptype": "something policy sets; or uncertainty"}
    if "min" in entry:
        notes["min"] = what
    insert(path, "inputs", _entry(name, entry, notes=notes))
    print(
        f"Added the input {name}"
        + (f": {entry['min']:g} to {entry['max']:g}, {what}" if "min" in entry else ": yes or no")
    )
