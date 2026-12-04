import os
import tempfile

import numpy as np
import pytest
import xarray as xr

from bris.outputs import Verif
from bris.predict_metadata import PredictMetadata
from bris.sources import Verif as VerifInput


@pytest.fixture
def setup():
    stuff = 1
    yield stuff


def test_1():
    filename = (
        os.path.dirname(os.path.abspath(__file__)) + "/files/verif_input_with_units.nc"
    )
    sources = [VerifInput(filename)]

    variables = ["u_800", "u_600", "2t", "v_500", "10u"]
    lats = np.arange(50, 70)
    lons = np.arange(5, 15)
    leadtimes = np.arange(0, 3600 * 4, 3600)
    num_members = 2
    thresholds = [0.2, 0.5]
    quantile_levels = [0.1, 0.9]

    field_shape = [len(lats), len(lons)]

    lats, lons = np.meshgrid(lats, lons)
    lats = lats.flatten()
    lons = lons.flatten()

    with tempfile.TemporaryDirectory() as temp_dir:
        ofilename = os.path.join(temp_dir, "otest.nc")
        workdir = os.path.join(temp_dir, "verif_workdir")
        frt = 1672552800
        for altitudes in [np.arange(len(lats)), None]:
            pm = PredictMetadata(
                variables, lats, lons, altitudes, leadtimes, num_members, field_shape
            )
            elev_gradient = None
            for max_distance in [None, 100000]:
                output = Verif(
                    predict_metadata=pm,
                    workdir=workdir,
                    filename=ofilename,
                    variable="2t",
                    obs_sources=sources,
                    units="K",
                    thresholds=thresholds,
                    quantile_levels=quantile_levels,
                    elev_gradient=elev_gradient,
                    max_distance=max_distance,
                )

                times = frt + leadtimes
                for member in range(num_members):
                    pred = np.random.rand(*pm.shape)
                    output.add_forecast(times, member, pred)

                output.finalize()
                check_expected_variable(ofilename)

        altitudes = np.arange(len(lats))
        pm = PredictMetadata(
            variables, lats, lons, altitudes, leadtimes, num_members, field_shape
        )
        elev_gradient = 0
        for max_distance in [None, 100000]:
            output = Verif(
                predict_metadata=pm,
                workdir=workdir,
                filename=ofilename,
                variable="2t",
                obs_sources=sources,
                units="C",
                thresholds=thresholds,
                quantile_levels=quantile_levels,
                elev_gradient=elev_gradient,
                max_distance=max_distance,
            )

            times = frt + leadtimes
            for member in range(num_members):
                pred = np.random.rand(*pm.shape)
                output.add_forecast(times, member, pred)

            output.finalize()
            check_expected_variable(ofilename)


def test_forecast_added_in_blocks():
    """A forecast added in blocks of lead times, as when it is written while it is running,
    gives the same file as one added whole"""
    filename = (
        os.path.dirname(os.path.abspath(__file__)) + "/files/verif_input_with_units.nc"
    )
    variables = ["2t", "10u"]
    lats, lons = np.meshgrid(np.arange(50, 70), np.arange(5, 15))
    leadtimes = np.arange(0, 3600 * 4, 3600)
    num_members = 2
    frt = 1672552800
    times = frt + leadtimes
    rng = np.random.default_rng(0)

    for field_shape in [[10, 20], None]:
        pm = PredictMetadata(
            variables,
            lats.flatten(),
            lons.flatten(),
            np.arange(lats.size),
            leadtimes,
            num_members,
            field_shape,
        )
        pred = rng.random(pm.shape + [num_members])
        files = {}
        with tempfile.TemporaryDirectory() as temp_dir:
            for name, blocks in {
                "whole": [(0, 4)],
                "blocks": [(0, 1), (1, 3), (3, 4)],
            }.items():
                output = Verif(
                    predict_metadata=pm,
                    workdir=os.path.join(temp_dir, f"work_{name}"),
                    filename=os.path.join(temp_dir, f"{name}.nc"),
                    variable="2t",
                    obs_sources=[VerifInput(filename)],
                    units="K",
                    elev_gradient=-0.0065,
                )
                for start, end in blocks:
                    for member in range(num_members):
                        output.add_forecast(
                            times[start:end],
                            member,
                            pred[start:end, ..., member],
                            start,
                            last=end == 4,
                        )
                output.finalize()
                with xr.open_dataset(os.path.join(temp_dir, f"{name}.nc")) as file:
                    files[name] = file.load()
        assert np.any(np.isfinite(files["whole"]["fcst"].values))
        xr.testing.assert_identical(files["whole"], files["blocks"])


def check_expected_variable(filename):
    expected_variables = [
        "analysis",
        "fcst",
        "obs",
        "ensemble",
        "ensemble_mean",
        "ensemble_sample_variance",
        "ensemble_crps",
    ]

    with xr.open_dataset(filename) as file:
        for variable in expected_variables:
            assert variable in file, variable
        # the spread field is the sample variance (ddof=1) of the members, as verif >= 1.5 expects
        expected = file["ensemble"].var(dim="ensemble_member", ddof=1)
        assert np.allclose(
            file["ensemble_sample_variance"].values, expected.values, equal_nan=True
        )


def test_2():
    """Test verif output with logits and probability variables."""
    filename = (
        os.path.dirname(os.path.abspath(__file__)) + "/files/verif_input_logits.nc"
    )
    sources = [VerifInput(filename)]

    variables = ["te"]
    lats = np.arange(50, 70)
    lons = np.arange(5, 15)
    leadtimes = np.arange(0, 3600 * 4, 3600)
    num_members = 2
    thresholds = [0.2, 0.5]
    quantile_levels = [0.1, 0.9]

    field_shape = [len(lats), len(lons)]

    lats, lons = np.meshgrid(lats, lons)
    lats = lats.flatten()
    lons = lons.flatten()

    with tempfile.TemporaryDirectory() as temp_dir:
        ofilename = os.path.join(temp_dir, "otest.nc")
        workdir = os.path.join(temp_dir, "verif_workdir")
        altitudes = np.arange(len(lats))
        pm = PredictMetadata(
            variables, lats, lons, altitudes, leadtimes, num_members, field_shape
        )
        elev_gradient = 0
        # Test for logits:
        for max_distance in [None, 100000]:
            output = Verif(
                predict_metadata=pm,
                workdir=workdir,
                filename=ofilename,
                variable="te",
                variable_type="logit",
                obs_sources=sources,
                units="probability",
                thresholds=thresholds,
                quantile_levels=quantile_levels,
                elev_gradient=elev_gradient,
                max_distance=max_distance,
            )

            output.finalize()

        # Test for threshold_probability:
        for max_distance in [None, 100000]:
            output = Verif(
                predict_metadata=pm,
                workdir=workdir,
                filename=ofilename,
                variable="te",
                variable_type="threshold_probability",
                obs_sources=sources,
                units="probability",
                thresholds=thresholds,
                quantile_levels=quantile_levels,
                elev_gradient=elev_gradient,
                max_distance=max_distance,
            )

            output.finalize()


if __name__ == "__main__":
    test_1()
    test_2()
