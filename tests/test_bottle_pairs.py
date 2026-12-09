"""collect_bottle_pairs on the committed fixture cast (MIXSED2_000, five bottles)."""

import shutil
import sys
from pathlib import Path

import gsw
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(ROOT / "src"))

from ctdproc.bottle_pairs import collect_bottle_pairs
from ctdproc.load import convert_data, load_raw_data
from ctdproc.processing import bottle_avg
from ctdproc.utilities import bl_reader

CAST = "MIXSED2_000"
SAMPLE_DT = 1 / 24
OFFSET, DURATION = 2, 2


@pytest.fixture(scope="module")
def cast_dir(tmp_path_factory):
    """The fixture cast under the file names the finders read (.XMLCON upper case)."""
    folder = tmp_path_factory.mktemp("cast")
    raw = FIXTURES / "raw"
    shutil.copy(raw / f"{CAST}.hex", folder / f"{CAST}.hex")
    shutil.copy(raw / f"{CAST}.xmlcon", folder / f"{CAST}.XMLCON")
    shutil.copy(raw / f"{CAST}.bl", folder / f"{CAST}.bl")
    return folder


def _salt(sal):
    return pd.DataFrame(
        {"Station": CAST, "No_bottle": [1, 2, 3, 4, 5], "Sal_avg": sal}
    )


def _pairs(cast_dir, sal, features=None, cond="conductivity", temp="temperature"):
    config = {"features": features}
    return collect_bottle_pairs(
        config, _salt(sal), cast_dir, SAMPLE_DT, OFFSET, DURATION, temp, cond
    )


def test_ctd_values_match_bottle_avg_on_the_converted_cast(cast_dir):
    """With no steps, the CTD side is bottle_avg of the converted cast, bottle by bottle."""
    raw = load_raw_data(cast_dir / f"{CAST}.hex")
    data = convert_data(
        raw, cast_dir / f"{CAST}.XMLCON", SAMPLE_DT, convert_optional=False
    )
    data["scan"] = data.index
    expected = bottle_avg(
        data, bl_reader(cast_dir / f"{CAST}.bl"), OFFSET, DURATION, SAMPLE_DT
    ).set_index("bottle")

    pairs = _pairs(cast_dir, np.full(5, 35.0))

    assert list(pairs["No_bottle"]) == [1, 2, 3, 4, 5]
    for column in ("pressure", "temperature", "conductivity"):
        np.testing.assert_allclose(
            pairs[column].to_numpy(), expected.loc[[1, 2, 3, 4, 5], column], rtol=0, atol=0
        )


def test_secondary_sensors_are_selected_by_name(cast_dir):
    primary = _pairs(cast_dir, np.full(5, 35.0))
    secondary = _pairs(
        cast_dir, np.full(5, 35.0), cond="conductivity2", temp="temperature2"
    )
    assert not np.array_equal(primary["conductivity"], secondary["conductivity"])
    assert not np.array_equal(primary["temperature"], secondary["temperature"])
    np.testing.assert_array_equal(primary["pressure"], secondary["pressure"])


def test_bottle_conductivity_is_the_ctd_conductivity_when_salinity_comes_from_it(cast_dir):
    """A bottle salinity equal to the CTD's own salinity must give back the CTD conductivity."""
    first = _pairs(cast_dir, np.full(5, 35.0))
    own_salinity = gsw.SP_from_C(
        10 * first["conductivity"].to_numpy(),
        first["temperature"].to_numpy(),
        first["pressure"].to_numpy(),
    )
    pairs = _pairs(cast_dir, own_salinity)
    np.testing.assert_allclose(
        pairs["conductivity_bottle"], pairs["conductivity"], rtol=1e-9
    )


def test_configured_steps_change_the_ctd_values(cast_dir):
    """A celltm step in the features list must act on the values taken at the bottles."""
    plain = _pairs(cast_dir, np.full(5, 35.0))
    steps = [
        {
            "name": "celltm",
            "variables": ["conductivity", "conductivity2"],
            "amplitude": [0.03, 0.03],
            "time_constant": [7.0, 7.0],
        }
    ]
    corrected = _pairs(cast_dir, np.full(5, 35.0), features=steps)
    assert not np.allclose(plain["conductivity"], corrected["conductivity"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(plain["pressure"], corrected["pressure"])
