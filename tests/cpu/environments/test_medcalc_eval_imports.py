#!/usr/bin/env python
"""The MedCalc eval and the self-distillation sampler import without the Halo training environments or the packages
they need (the judges run the eval in the public vLLM image, which has neither)."""

import importlib
import importlib.abc
import sys

import pytest

BLOCKED = ("halo.environments", "ddgs")
MODULES = (
    "scripts.environments.inference.medcalc_eval",
    "scripts.before_training.medcalc.sample_own_vllm",
)


class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if any(name == blocked or name.startswith(f"{blocked}.") for blocked in BLOCKED):
            raise ImportError(f"{name} is blocked: the image does not have it")
        return None


@pytest.mark.parametrize("module", MODULES)
def test_the_module_imports_with_the_training_environments_blocked(module):
    snapshot = dict(sys.modules)
    try:
        for name in list(sys.modules):
            if name.startswith(("scripts.", *BLOCKED)):
                del sys.modules[name]
        sys.meta_path.insert(0, _Blocker())
        importlib.import_module(module)
    finally:
        sys.meta_path[:] = [finder for finder in sys.meta_path if not isinstance(finder, _Blocker)]
        sys.modules.clear()
        sys.modules.update(snapshot)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
