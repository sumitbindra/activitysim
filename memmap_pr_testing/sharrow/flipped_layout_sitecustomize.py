# Test only (exploration, not for a pull request): give sharrow its skims the way pull request 2's flipped files
# hold them, memory-mapped, instead of loading them into shared memory.
#
# With SHARROW_FLIPPED=<folder>, sharrow's skim dataset (after unused skims are dropped) is written once to
#   flip-<digest>.npy   (origin, destination, time period, skim): a zone pair's skims for all periods side by side
#   whole-<name>-<digest>.npy   one array per skim named in SHARROW_WHOLE (skims read for every zone pair, as
#                               accessibility and destination sampling do), and per skim without a time period
# and every variable of the dataset sharrow uses becomes a read-only view of those files: no copy, no shared
# memory, pages the operating system can drop and read again. The patch is applied when
# activitysim.core.skim_dataset is first imported; the variables are removed so subprocesses don't apply it again.
import os
import sys

_folder = os.environ.pop("SHARROW_FLIPPED", None)
_whole = set(filter(None, os.environ.pop("SHARROW_WHOLE", "").split(",")))
_advice = os.environ.pop("SHARROW_FLIPPED_ADVICE", "")  # "random": no read-around on page faults in the flipped file
if _folder:
    import importlib.abc
    import importlib.util

    def _views(d, land_use_zone_id=None):
        import hashlib
        import logging
        import time
        from pathlib import Path

        import numpy as np
        import xarray as xr

        log = logging.getLogger("flipx")
        dims3, dims2 = ("otaz", "dtaz", "time_period"), ("otaz", "dtaz")
        names = list(d.data_vars)
        if not names or any(d[n].dims not in (dims3, dims2) for n in names):
            return d  # not a one-zone TAZ dataset: leave it to sharrow
        flip = [n for n in names if d[n].dims == dims3 and n not in _whole]
        whole = [n for n in names if n not in flip]
        z, p = d.sizes["otaz"], d.sizes.get("time_period", 0)
        key = "\n".join([str(d.attrs.get("ZARR_WRITE_TIME")), str(z), str(p), *flip, "|", *whole])
        digest = hashlib.sha1(key.encode()).hexdigest()[:12]
        folder = Path(_folder)
        folder.mkdir(parents=True, exist_ok=True)

        def build(path, shape, fill):
            if path.exists():
                return
            t0 = time.time()
            tmp = path.with_suffix(".tmp.npy")
            mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
            fill(mm)
            mm.flush()
            del mm
            os.replace(tmp, path)
            log.warning(f"flipx: wrote {path.name} {shape} in {time.time() - t0:.0f} s")

        # The land use's zones, if not all the skims' zones, must be their first ones: a slice keeps the views views
        # (sharrow's own realignment, a reindex, would copy every skim into memory).
        zones = np.asarray(d["otaz"].values)
        keep = slice(None)
        if land_use_zone_id is not None and not np.array_equal(np.asarray(land_use_zone_id), zones):
            lu = np.asarray(land_use_zone_id)
            if not np.array_equal(zones[: len(lu)], lu):
                log.warning("flipx: land use zones aren't the skims' first zones; leaving the skims to sharrow")
                return d
            keep = slice(0, len(lu))
            zones = lu

        out = {}
        if flip:
            path = folder / f"flip-{digest}.npy"

            def fill(mm):
                for k, n in enumerate(flip):
                    mm[:, :, :, k] = np.asarray(d[n].transpose(*dims3).values, dtype=np.float32)

            build(path, (z, z, p, len(flip)), fill)
            mm = np.load(path, mmap_mode="r")
            if _advice == "random":
                import mmap

                mm._mmap.madvise(mmap.MADV_RANDOM)
            for k, n in enumerate(flip):
                out[n] = (dims3, mm[keep, keep, :, k], d[n].attrs)
        for n in whole:
            path = folder / f"whole-{n}-{digest}.npy"
            dims = d[n].dims
            build(path, tuple(d.sizes[x] for x in dims),
                  lambda mm, n=n, dims=dims: mm.__setitem__(Ellipsis, d[n].transpose(*dims).values))
            out[n] = (dims, np.load(path, mmap_mode="r")[keep, keep], d[n].attrs)
        coords = {c: d.coords[c] for c in d.coords if c not in ("otaz", "dtaz")}
        coords.update(otaz=("otaz", zones, d["otaz"].attrs), dtaz=("dtaz", zones, d["dtaz"].attrs))
        new = xr.Dataset(out, coords=coords, attrs=dict(d.attrs))
        log.warning(f"flipx: {len(flip)} skims as views of the flipped file, {len(whole)} whole ({digest}), "
                    f"{len(zones)} of {z} zones")
        return new

    def _patch(module):
        orig = module._finalize_skim_dataset

        def _finalize_skim_dataset(d, *args, **kwargs):
            d = _views(d, kwargs.get("land_use_zone_id"))
            kwargs["store_skims_in_shm"] = False  # keep the views: no shared memory, no copy
            return orig(d, *args, **kwargs)

        module._finalize_skim_dataset = _finalize_skim_dataset

    class _PatchSkimDataset(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "activitysim.core.skim_dataset":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                _patch(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _PatchSkimDataset())
