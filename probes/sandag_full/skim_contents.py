#!/usr/bin/env python
"""
What's inside SANDAG's skims: which are exact copies of others, and how
they're copies (all zeros, the same in every period, the same for every
value-of-time class or access mode, or different measures with the same
values, which needs explaining); how many values are zero; and how small
the skims compress without losing anything (zstd and lz4, from PyArrow).

Reads the skim file probe.py built (<work>/skims) and changes nothing.
model_skims.txt lists the 215 skims SANDAG's resident model reads.

    python probes/sandag_full/skim_contents.py
    python probes/sandag_full/skim_contents.py --work D:/sandag_full

Writes <work>/skim_contents.md (paste it back), <work>/duplicates.csv (every
group of identical skims) and <work>/skim_contents.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "asim_core" / "src"))

from asim_core.skim_access import _read_copy  # noqa: E402  (one skim read whole from the file)
from asim_core.skims import SkimStore  # noqa: E402

GB = 1e9
CODECS = {"zstd": pa.Codec("zstd"), "lz4": pa.Codec("lz4")}  # zstd at Arrow's default level (1)
# what the parts of SANDAG's skim names mean
PARTS = {
    "time period": {"EA", "AM", "MD", "PM", "EV"},
    "value-of-time class": {"L", "M", "H"},
    "vehicle class": {"SOV", "HOV2", "HOV3", "TRK"},
    "toll choice": {"NT", "TR"},
    "transit access": {"WALK", "PNROUT", "PNRIN", "KNROUT", "KNRIN", "TNCOUT", "TNCIN"},
    "transit service": {"LOC", "PRM", "MIX"},
}
KINDS = {
    "zero": "all zero",
    "constant": "one value everywhere",
    "classes": "one measure, the same for several periods or classes",
    "measures": "different measures with the same values",
}


def say(*a):
    print(*a, flush=True)


def model_skims() -> set[str]:
    lines = (HERE / "model_skims.txt").read_text(encoding="utf-8").splitlines()
    return {ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")}


def part_of(token: str) -> str:
    return next((label for label, values in PARTS.items() if token in values), "measure")


def parts(name: str) -> dict[str, str]:
    """A skim name's parts by what they mean: HOV2_H_TOLLCOST__AM -> vehicle class HOV2, value-of-time
    class H, measure TOLLCOST, time period AM; a part a name doesn't have is '-'."""
    base, _, period = name.partition("__")
    out = {label: "-" for label in PARTS}
    measure = []
    for token in base.split("_"):
        label = part_of(token)
        if label == "measure" or label == "time period":
            measure.append(token)
        else:
            out[label] = token
    out["time period"] = period or "-"
    out["measure"] = "_".join(measure)
    return out


def classify(names: list[str], zero: bool, constant: bool) -> tuple[str, str]:
    """(kind, how the names differ) for a group of identical skims."""
    if zero:
        return "zero", ""
    parsed = [parts(n) for n in names]
    differ = {label: sorted({p[label] for p in parsed}) for label in parsed[0]}
    differ = {label: v for label, v in differ.items() if len(v) > 1}
    how = "; ".join(f"{label} ({', '.join(v)})" for label, v in sorted(differ.items()))
    if constant:
        return "constant", how
    return ("measures" if "measure" in differ else "classes"), how


def reason(how: str) -> str:
    """What a group's names differ in, without the values: 'time period; vehicle class'."""
    return "; ".join(part.split(" (")[0] for part in how.split("; ")) if how else "-"


def scan(store: SkimStore, threads: int):
    """Every matrix read once: its hash, zeros, range; each distinct one compressed with each codec."""
    seen, lock = {}, threading.Lock()
    done = [0]
    t0 = time.perf_counter()

    def one(name):
        m = _read_copy(store, name)
        h = hashlib.sha1(m.data).hexdigest()
        finite = m[np.isfinite(m)]
        info = {"name": name, "hash": h, "zeros": int(m.size - np.count_nonzero(m)),
                "nan": int(m.size - finite.size),
                "min": float(finite.min()) if finite.size else None,
                "max": float(finite.max()) if finite.size else None}
        with lock:
            first = h not in seen
            seen.setdefault(h, name)
        if first:
            info["compressed"] = {c: codec.compress(m, asbytes=False).size for c, codec in CODECS.items()}
        with lock:
            done[0] += 1
            if done[0] % 100 == 0:
                say(f"  {done[0]} of {len(store.names)} matrices, {(time.perf_counter() - t0) / 60:.1f} min")
        return info

    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(one, store.names))


def decompress_speed(store: SkimStore, names: list[str]) -> dict:
    """GB per second of skim values given back, one thread, on a sample of skims."""
    out = {}
    sample = [_read_copy(store, n) for n in names]
    for c, codec in CODECS.items():
        packed = [codec.compress(m, asbytes=False) for m in sample]
        t0 = time.perf_counter()
        for m, p in zip(sample, packed, strict=True):
            codec.decompress(p, decompressed_size=m.nbytes)
        out[c] = round(sum(m.nbytes for m in sample) / GB / (time.perf_counter() - t0), 2)
    return out


# road skims compared, to tell congested skims from free-flow (starting) ones: (label, a, b)
CONGESTION = [
    ("drive alone, AM against midday", "SOV_NT_M_TIME__AM", "SOV_NT_M_TIME__MD"),
    ("drive alone, PM against midday", "SOV_NT_M_TIME__PM", "SOV_NT_M_TIME__MD"),
    ("drive alone AM, toll path against no toll", "SOV_TR_M_TIME__AM", "SOV_NT_M_TIME__AM"),
    ("AM, shared ride (HOV2) against drive alone", "HOV2_M_TIME__AM", "SOV_NT_M_TIME__AM"),
]


def congestion(store: SkimStore) -> list[dict]:
    """For each pair of road time skims: identical or not, and how the first compares with the second."""
    out = []
    for label, a, b in CONGESTION:
        if a not in store or b not in store:
            continue
        x, y = _read_copy(store, a), _read_copy(store, b)
        ok = (y > 0) & np.isfinite(x) & np.isfinite(y)
        r = x[ok] / y[ok]
        out.append({"label": label, "a": a, "b": b, "identical": bool(np.array_equal(x, y)),
                    "different_share": round(float((x != y).mean()), 3),
                    "median": round(float(np.median(r)), 3), "p95": round(float(np.percentile(r, 95)), 3),
                    "max": round(float(r.max()), 2), "min": round(float(r.min()), 2)})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--work", type=Path, default=HERE / "work", help="the folder with probe.py's skim file")
    p.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    args = p.parse_args(argv)
    store = SkimStore(args.work / "skims")
    n, z, _ = store.shape
    per = z * z * store.dtype.itemsize
    wanted = model_skims()
    say(f"{store}: reading every matrix once, {args.threads} threads")
    t0 = time.perf_counter()
    rows = scan(store, args.threads)
    minutes = (time.perf_counter() - t0) / 60

    by_hash = defaultdict(list)
    for r in rows:
        r["needed"] = r["name"].split("__")[0] in wanted
        by_hash[r["hash"]].append(r)
    first = {h: next(r for r in rs if "compressed" in r) for h, rs in by_hash.items()}

    def totals(rs):
        """Size of these matrices: as stored, distinct only, distinct and compressed."""
        hashes = {r["hash"] for r in rs}
        return {"matrices": len(rs), "gb": round(len(rs) * per / GB, 1), "distinct": len(hashes),
                "distinct_gb": round(len(hashes) * per / GB, 1),
                **{f"{c}_gb": round(sum(first[h]["compressed"][c] for h in hashes) / GB, 1) for c in CODECS},
                "zero_share": round(sum(r["zeros"] for r in rs) / (len(rs) * z * z), 3) if rs else 0.0,
                "nan_values": sum(r["nan"] for r in rs)}

    needed = [r for r in rows if r["needed"]]
    summary = {"zones": z, "minutes": round(minutes, 1), "all": totals(rows), "needed": totals(needed)}
    transit = PARTS["transit access"]
    for fam, test in (("transit", lambda r: r["name"].split("_")[0] in transit),
                      ("roads and other", lambda r: r["name"].split("_")[0] not in transit)):
        summary[f"needed {fam}"] = totals([r for r in needed if test(r)])

    groups = []
    for rs in by_hash.values():
        if len(rs) < 2:
            continue
        r0 = rs[0]
        zero = r0["zeros"] == z * z
        constant = r0["min"] is not None and r0["min"] == r0["max"] and not r0["nan"]
        kind, how = classify([r["name"] for r in rs], zero, constant)
        groups.append({"kind": kind, "differ": how, "matrices": len(rs), "needed": sum(r["needed"] for r in rs),
                       "value": r0["min"] if constant else "", "names": [r["name"] for r in rs]})
    groups.sort(key=lambda g: (list(KINDS).index(g["kind"]), -g["matrices"]))

    sample = [r["name"] for r in needed if "compressed" in r][:: max(1, len(needed) // 12)][:12]
    summary["decompress_gb_per_s"] = decompress_speed(store, sample) if sample else {}
    summary["congestion"] = congestion(store)

    with open(args.work / "duplicates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "kind", "names differ in", "matrices", "read by the model", "value", "names"])
        for i, g in enumerate(groups, 1):
            w.writerow([i, KINDS[g["kind"]], g["differ"], g["matrices"], g["needed"], g["value"], "; ".join(g["names"])])
    summary["groups"] = groups
    (args.work / "skim_contents.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    a, nd = summary["all"], summary["needed"]
    lines = ["# SANDAG skims: copies, zeros and compression", "",
             f"{n:,} matrices of {z:,} x {z:,} zones (float32, {per / 1e6:.0f} MB each), read in {minutes:.1f} min. "
             f"The model reads {nd['matrices']:,} of them (model_skims.txt).", "",
             "| | Matrices | As stored | Distinct (copies once) | Distinct, zstd | Distinct, lz4 | Values zero |",
             "|---|---|---|---|---|---|---|"]
    for label, t in (("all in the file", a), ("read by the model", nd),
                     ("read by the model: transit", summary["needed transit"]),
                     ("read by the model: roads and other", summary["needed roads and other"])):
        lines.append(f"| {label} | {t['matrices']:,} ({t['distinct']:,} distinct) | {t['gb']} GB | "
                     f"{t['distinct_gb']} GB | {t['zstd_gb']} GB | {t['lz4_gb']} GB | {t['zero_share']:.0%} |")
    ds = summary["decompress_gb_per_s"]
    lines += ["", f"Decompressing (one thread, {len(sample)} skims): zstd {ds.get('zstd')} GB/s, lz4 {ds.get('lz4')} GB/s "
                  "of skim values." + (f" Missing values (NaN): {a['nan_values']:,}." if a["nan_values"] else ""), "",
              "## Do the road skims show congestion?", "",
              "Free-flow (starting) skims would have the same times in every period. Ratio of the first time "
              "to the second, over zone pairs with a time:", "",
              "| Compared | Identical | Pairs that differ | Median | 95th percentile | Lowest | Highest |",
              "|---|---|---|---|---|---|---|",
              *[f"| {c['label']} (`{c['a']}` / `{c['b']}`) | {'yes' if c['identical'] else 'no'} | "
                f"{c['different_share']:.1%} | {c['median']} | {c['p95']} | {c['min']} | {c['max']} |"
                for c in summary["congestion"]], "",
              "## Groups of identical skims", "",
              "| Kind | Groups | Matrices | Read by the model |", "|---|---|---|---|"]
    for kind, label in KINDS.items():
        gs = [g for g in groups if g["kind"] == kind]
        if gs:
            lines.append(f"| {label} | {len(gs)} | {sum(g['matrices'] for g in gs):,} | {sum(g['needed'] for g in gs):,} |")
    lines += ["", "What the copies' names differ in (each needs a reason):", "",
              "| Kind | Names differ in | Groups | Matrices | Read by the model | Example |", "|---|---|---|---|---|---|"]
    combos = defaultdict(list)
    for g in groups:
        if g["kind"] != "zero":
            combos[(g["kind"], reason(g["differ"]))].append(g)
    for (kind, why), gs in sorted(combos.items(), key=lambda kv: -sum(g["matrices"] for g in kv[1])):
        ex = max(gs, key=lambda g: g["matrices"])
        lines.append(f"| {KINDS[kind]} | {why} | {len(gs)} | {sum(g['matrices'] for g in gs):,} | "
                     f"{sum(g['needed'] for g in gs):,} | {', '.join(ex['names'][:3])}{' ...' if len(ex['names']) > 3 else ''} |")
    lines += ["", "Largest groups of each kind but all zeros (every group: duplicates.csv):", ""]
    for kind in ("measures", "classes", "constant"):
        for g in [g for g in groups if g["kind"] == kind][:5]:
            names = ", ".join(g["names"][:4]) + (f" and {len(g['names']) - 4} more" if len(g["names"]) > 4 else "")
            lines.append(f"- **{KINDS[kind]}** ({g['matrices']}; differ in {g['differ'] or '-'}"
                         f"{'; value ' + str(g['value']) if g['value'] != '' else ''}): {names}")
    (args.work / "skim_contents.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    say("\n".join(lines))
    say(f"\nReport: {args.work / 'skim_contents.md'}; every group: {args.work / 'duplicates.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
