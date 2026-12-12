"""
1.x's ``skip_failed_choices`` (its default): a household one of whose choices
fails (no alternative with a usable probability) is set aside instead of
stopping the run.

* A step that finds failed choices records their households
  (``StepContext.failed_choices``, 1.x's ``report_bad_choices``) and goes on;
  the failed rows' values don't matter, as their rows are about to go.
* After the step, the runner drops every row of those households from every
  table with a ``household_id`` (index or column), as 1.x's ``add_table``
  does when the step saves its tables. Their households rows are added to
  ``households_skipped`` (the columns both tables have, as 1.x's inner join).
* If the skipped households are more than ``fraction_of_failed_choices_allowed``
  of the households (weighted by ``1 / sample_rate`` when the households have
  one), the run stops, with 1.x's message.

The households recorded belong to one process, as 1.x's: in a multiprocess
run each group starts again with none (1.x runs each group in a new process),
which decides, for one, whether ``write_trip_matrices`` adjusts the sample
rate for them.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .store import Store, Table

logger = logging.getLogger("asim_core")

SKIPPED_TABLE = "households_skipped"


class SkippedHouseholds:
    """The households set aside in this process, by the step that failed them (1.x's
    ``skipped_household_ids``), and how many of them the tables no longer have."""

    def __init__(self, enabled: bool = False, fraction_allowed: float = 0.001):
        self.enabled = bool(enabled)
        self.fraction_allowed = float(fraction_allowed)
        self.by_step: dict[str, list] = {}
        self.ids: set = set()
        self.dropped = 0  # households recorded whose rows are gone from the tables

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def pending(self) -> bool:
        return len(self.ids) > self.dropped

    def record(self, household_ids, step: str) -> int:
        """Record households (missing values and households already recorded are ignored); returns how
        many there are now."""
        new = [h for h in pd.unique(pd.Series(np.asarray(household_ids)).dropna()) if h not in self.ids]
        if new:
            self.by_step.setdefault(step, []).extend(new)
            self.ids.update(new)
        return len(self.ids)

    def summary(self) -> str:
        return f"{len(self.ids)} households skipped" + (
            ": " + ", ".join(f"{step} {len(ids)}" for step, ids in self.by_step.items()) if self.ids else "")


def take_rows(table: Table, rows: np.ndarray) -> Table:
    """The table with only these rows (positions), in this order."""
    cols = {}
    for c in table.column_names:
        v = table[c]
        cols[c] = v.take(rows) if isinstance(v, pd.Categorical) else np.asarray(v)[rows]
    return Table(table.name, table.index[rows], table.index_name, cols)


def _household_ids(table: Table) -> np.ndarray | None:
    if table.index_name == "household_id":
        return np.asarray(table.index)
    if "household_id" in table.column_names:
        return np.asarray(table["household_id"])
    return None


def drop_skipped(store: Store, skipped: SkippedHouseholds) -> list[str]:
    """
    1.x's ``State.update_table``: every row of the skipped households dropped from
    every table that has a ``household_id`` (``households_skipped`` aside), in the
    store's table order; the households' rows added to ``households_skipped``, and
    the share of skipped households checked. Returns the tables changed.
    """
    if not skipped.pending:
        return []
    ids = np.array(list(skipped.ids))
    changed = []
    for name in list(store.tables):
        if name == SKIPPED_TABLE:
            continue
        table = store[name]
        hh = _household_ids(table)
        if hh is None:
            continue
        mask = np.isin(hh, ids)
        if not mask.any():
            continue
        if name == "households":
            _set_aside(store, table, mask, skipped)
            changed.append(SKIPPED_TABLE)
        store.add(take_rows(table, np.flatnonzero(~mask)))
        changed.append(name)
        logger.info("%s: %d rows of skipped households dropped", name, int(mask.sum()))
    skipped.dropped = len(skipped.ids)
    return list(dict.fromkeys(changed))


def _set_aside(store: Store, households: Table, mask: np.ndarray, skipped: SkippedHouseholds) -> None:
    """The households' rows into households_skipped (1.x: pd.concat(..., join="inner")), then 1.x's check of
    the share skipped."""
    newly = households.to_pandas()[mask]
    before = store[SKIPPED_TABLE].to_pandas() if SKIPPED_TABLE in store else pd.DataFrame()
    both = pd.concat([before, newly], join="inner")
    if "household_id" in both.index.names:
        assert both.index.is_unique, "household_id is not unique in households_skipped"
    store.add(Table.from_pandas(SKIPPED_TABLE, both))

    skipped_count = len(both)
    remaining = ~mask
    fraction = skipped_count / (skipped_count + int(remaining.sum()))
    metric = "households"
    if "sample_rate" in households.column_names:
        rate = np.asarray(households["sample_rate"], dtype=float)
        if not (rate == 0).all():
            skipped_rate = both["sample_rate"].to_numpy(dtype=float) if "sample_rate" in both else np.array([])
            skipped_w = (1 / skipped_rate[skipped_rate > 0]).sum()
            remaining_w = (1 / rate[remaining & (rate > 0)]).sum()
            total = skipped_w + remaining_w
            if total > 0:
                fraction = skipped_w / total
                metric = "weighted households"
    if fraction > skipped.fraction_allowed:
        raise RuntimeError(
            f"Too many {metric} skipped: {fraction:.2%} exceeds the allowed threshold of "
            f"{skipped.fraction_allowed:.2%}. This indicates a systematic problem with the model "
            f"simulation. Adjust 'fraction_of_failed_choices_allowed' setting "
            f"if this is expected."
        )
