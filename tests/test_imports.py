"""Every module of the package imports (a moved name must not break a script nobody ran)."""

import importlib
import pkgutil

import pytest

import intraday_vol

MODULES = [m.name for m in pkgutil.walk_packages(intraday_vol.__path__, "intraday_vol.")]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)
