"""The reference comparison must notice a changed number: a silent pass would hide a regression."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "compare_reference", Path(__file__).resolve().parents[1] / "tools" / "compare_reference.py"
)
cr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cr)

BASE = b"horizon,model,rmse\n5,a,0.4847211105\n15,a,0.2690\n"


def test_identical_and_tiny_numeric_noise_pass():
    assert cr.csv_difference(BASE, BASE) is None
    noisy = b"horizon,model,rmse\n5,a,0.48472111051\n15,a,0.2690\n"
    assert cr.csv_difference(BASE, noisy) is None


@pytest.mark.parametrize(
    "changed",
    [
        b"horizon,model,rmse\n5,a,0.4848\n15,a,0.2690\n",  # a number moved in the fourth digit
        b"horizon,model,rmse\n5,b,0.4847211105\n15,a,0.2690\n",  # a label changed
        b"horizon,model,rmse\n5,a,0.4847211105\n",  # a row is missing
        b"horizon,model,mae\n5,a,0.4847211105\n15,a,0.2690\n",  # a column was renamed
    ],
)
def test_any_real_change_is_reported(changed):
    assert cr.csv_difference(BASE, changed) is not None


def test_nan_equal_nan():
    nan = b"x,y\n1,\n2,3\n"
    assert cr.csv_difference(nan, nan) is None
