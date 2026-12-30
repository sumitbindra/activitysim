"""
Build the park-and-ride test model on the MTC example (no 1.x example uses 1.x's park_and_ride_lot_choice).

From the MTC example's own files and asim_core/configs/park_and_ride/mtc, writes to --out:

- configs/: settings.yaml (inherits MTC's; keeps the land use lot columns; park_and_ride_lot_choice before
  tour_mode_choice_simulate), tour_mode_choice.yaml (lot choice in logsums and at-work subtours too),
  tour_mode_choice.csv (MTC's spec, DRIVE_LOC also through the chosen lot), and the lot choice model files;
- configs_mp/settings.yaml: the same in 2 processes, as MTC's configs_mp;
- data/: MTC's data, land use with lots in six zones (pnr_spaces) and a destination screen
  (pnr_eligible_destination).

Runs, in this order of configs folders (1.x; asim_core the same with asim_core run or run_multiprocess.py):

    python asim_core/harness/make_pnr_example.py
    python asim_core/harness/run_asim1.py --configs $PWD/asim_core/work/pnr/configs configs \
        --data $PWD/asim_core/work/pnr/data --households 0 --out asim_core/work/pnr/asim1_latest

The asim_core runs and the 2-process and random-strategy variants are listed in asim_core/tests/README.md.

``--example placeholder_psrc``: the same on the PSRC example, a two-zone model (lots in every 60th of its small zones).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "activitysim" / "examples"
OURS = REPO / "asim_core" / "configs" / "park_and_ride" / "mtc"

LOTS = {5: 20, 9: 36, 12: 10, 16: 30, 20: 28, 23: 13}
NOT_ELIGIBLE = {1, 13, 25}  # destinations without park-and-ride (TAZ)
STEP, BEFORE = "park_and_ride_lot_choice", "tour_mode_choice_simulate"


def with_step(models: list[str]) -> list[str]:
    i = models.index(BEFORE)
    return models[:i] + [STEP] + models[i:]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(REPO / "asim_core" / "work" / "pnr"))
    p.add_argument("--example", default="prototype_mtc", choices=["prototype_mtc", "placeholder_psrc"])
    args = p.parse_args(argv)
    out, example = Path(args.out), EXAMPLES / args.example
    configs, configs_mp, data = out / "configs", out / "configs_mp", out / "data"
    for d in (configs, configs_mp, data):
        d.mkdir(parents=True, exist_ok=True)

    settings = yaml.safe_load((example / "configs" / "settings.yaml").read_text(encoding="utf-8"))
    tables = settings["input_table_list"]
    for t in tables:
        if t["tablename"] == "land_use":
            t["keep_columns"] = list(t["keep_columns"]) + ["pnr_spaces", "pnr_eligible_destination"]
    ours = {"inherit_settings": True, "input_table_list": tables, "models": with_step(settings["models"])}
    (configs / "settings.yaml").write_text(
        "# The example with park-and-ride lot choice (asim_core/harness/make_pnr_example.py)\n"
        + yaml.safe_dump(ours, sort_keys=False), encoding="utf-8")

    if (example / "configs_mp").exists():
        mp = yaml.safe_load((example / "configs_mp" / "settings.yaml").read_text(encoding="utf-8"))
        mp_ours = {"inherit_settings": True, "fail_fast": mp["fail_fast"], "multiprocess": True,
                   "num_processes": mp["num_processes"],
                   "models": with_step(mp["models"]), "multiprocess_steps": mp["multiprocess_steps"]}
        (configs_mp / "settings.yaml").write_text(
            "# The example with park-and-ride lot choice in 2 processes, as its configs_mp; list before ../configs\n"
            + yaml.safe_dump(mp_ours, sort_keys=False), encoding="utf-8")

    text = (example / "configs" / "tour_mode_choice.yaml").read_text(encoding="utf-8")
    text += ("\n# park-and-ride (asim_core's test model): choose a lot for each logsum chooser and for at-work\n"
             "# subtours too, so their DRIVE_LOC utilities go through a lot as tours' do\n"
             "include_pnr_for_logsums: True\nrun_atwork_pnr_lot_choice: True\n")
    (configs / "tour_mode_choice.yaml").write_text(text, encoding="utf-8")

    spec = pd.read_csv(example / "configs" / "tour_mode_choice.csv", dtype=str, keep_default_na=False)
    rows = pd.read_csv(OURS / "tour_mode_choice_pnr_rows.csv", dtype=str, keep_default_na=False)
    rows = rows.reindex(columns=spec.columns, fill_value="")
    pd.concat([spec, rows], ignore_index=True).to_csv(configs / "tour_mode_choice.csv", index=False)

    if args.example == "placeholder_psrc":  # it has no distances to transit: no tour could go by transit
        name = "tour_mode_choice_annotate_choosers_preprocessor.csv"
        rows = (example / "configs" / name).read_text(encoding="utf-8").rstrip("\n")
        (configs / name).write_text(f"{rows}\n,drive_local_available,df.auto_ownership > 0\n", encoding="utf-8")

    for f in OURS.iterdir():
        if f.name != "tour_mode_choice_pnr_rows.csv":
            shutil.copyfile(f, configs / f.name)

    for f in (example / "data").iterdir():
        if f.suffix in (".csv", ".omx") and f.name != "land_use.csv":
            shutil.copyfile(f, data / f.name)
    land_use = pd.read_csv(example / "data" / "land_use.csv")
    if "MAZ" in land_use:  # two zones: the lots are in small ones
        zone, lots = land_use.MAZ, dict(zip(land_use.MAZ[::60], [20, 36, 10, 30, 28, 13, 25, 40, 15], strict=True))
        not_eligible = set(land_use.MAZ[7::50])
    else:
        zone, lots, not_eligible = land_use.TAZ, LOTS, NOT_ELIGIBLE
    land_use["pnr_spaces"] = zone.map(lots).fillna(0).astype(int)
    land_use["pnr_eligible_destination"] = ~zone.isin(not_eligible)
    land_use.to_csv(data / "land_use.csv", index=False)
    print(f"wrote {configs}, {configs_mp} and {data}: lots {lots} ({zone.name}: spaces)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
