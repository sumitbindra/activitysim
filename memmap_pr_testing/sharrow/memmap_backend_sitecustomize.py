# Test only: 1.x's TAZ_Settings has no `backend` field, so `taz_skims.backend` is dropped and sharrow always uses
# shared memory. With SHARROW_MEMMAP set, send sharrow's skims to that memory-mapped file instead. The patch is
# applied when activitysim.core.los is first imported (nothing is imported here), and the variable is removed so
# that subprocesses don't apply it again.
import os
import sys

_path = os.environ.pop("SHARROW_MEMMAP", None)
if _path:
    import importlib.abc
    import importlib.util

    class _PatchLos(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "activitysim.core.los":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                module.Network_LOS.skim_backing_store = lambda self, skim_tag: f"memmap:{_path}"

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _PatchLos())
