"""The interleaving of forecaster and interpolator outputs in Interpolator.forecast, with fake models."""

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from test_model_inputs import (
    DATASET_VARIABLES,
    DIAGNOSTIC,
    FORCING,
    NAMES,
    _Checkpoint,
    _Dataset,
)

from bris.model.interpolator import Interpolator
from bris.model.model_utils import (
    check_interpolator_geometry,
    check_predictor_checkpoints,
    resolve_reforecast_last,
)
from bris.model.runner import ModelRunner

POINTS = 3
T0 = np.datetime64("2022-06-21T00")
H = np.timedelta64(1, "h")


def _fake_forecaster(runner):
    """2t of the output is 100 + the forecast step the model was called with, tp (a
    diagnostic) 200 + the forecast step."""

    def forward(x, model_comm_group=None, fcstep=None, **kwargs):
        out = runner.model_index["data"].output.name_to_index
        y = torch.zeros(x["data"].shape[0], x["data"].shape[2], POINTS, len(out))
        y[..., out["2t"]] = 100 + fcstep
        y[..., out["tp"]] = 200 + fcstep
        return {"data": y}

    return forward


def _fake_interpolator(runner, inputs=None):
    """2t of output step k is 1000 + k, counted from 1. Appends each model input to ``inputs``."""

    def forward(x, model_comm_group=None, fcstep=None, **kwargs):
        if inputs is not None:
            inputs.append(x["data"].clone())
        n_out = len(runner.model_index["data"].output.name_to_index)
        y = torch.zeros(
            x["data"].shape[0],
            len(runner.output_steps),
            x["data"].shape[2],
            POINTS,
            n_out,
        )
        for k in range(len(runner.output_steps)):
            y[:, k, ..., 1] = 1000 + k + 1
        return {"data": y}

    return forward


def make_interpolator(
    interp_output_steps,
    forecast_length=4,
    interpolation_length=2,
    reforecast_last=None,
    forecaster_multistep=2,
    interpolator_variables=(NAMES, FORCING, DIAGNOSTIC),
    dataset_variables=DATASET_VARIABLES,
    static_forcings_variables=("lsm", "z", "cos_latitude"),
):
    """An Interpolator with fake 6 h forecaster and 1 h interpolator, built without checkpoints.

    interpolator_variables: (names, forcing, diagnostic) of the interpolator; the forecaster has
    NAMES, FORCING, DIAGNOSTIC. The interpolator's model inputs are kept in
    ``predictor.interpolator_inputs``, one tensor per call.
    """
    predictor = Interpolator.__new__(Interpolator)
    pl.LightningModule.__init__(predictor)
    predictor.num_members_in_parallel = 1
    predictor.release_cache = False
    predictor.fcstep_const = False
    predictor.batch_info = {}
    predictor.model_comm_group = None
    predictor.model_comm_group_rank = 0
    predictor.member_id = 0

    predictor.forecaster = ModelRunner(
        _Checkpoint(NAMES, FORCING, DIAGNOSTIC, multistep=forecaster_multistep),
        timestep=6 * H,
    )
    predictor.interpolator = ModelRunner(
        _Checkpoint(*interpolator_variables),
        timestep=H,
        input_steps=[0, 6],
        output_steps=interp_output_steps,
    )
    predictor.interpolator_inputs = []
    predictor.forecaster.model.forward = _fake_forecaster(predictor.forecaster)
    predictor.interpolator.model.forward = _fake_interpolator(
        predictor.interpolator, predictor.interpolator_inputs
    )
    predictor.ds_name_fc = predictor.ds_name_interp = "data"
    predictor.forecast_length = forecast_length
    predictor.interpolation_length = interpolation_length

    lats = np.full(POINTS, 60.0)
    lons = np.full(POINTS, 10.0)
    predictor.add_datasets({"data": ["2t"]}, list(dataset_variables), lats, lons)
    predictor.forcing_dataset_interp = _Dataset(
        [T0 - np.timedelta64(1, "D")], list(static_forcings_variables), POINTS
    )
    predictor.reforecast_last = resolve_reforecast_last(
        [0, 6], interp_output_steps, reforecast_last
    )
    return predictor


def run(predictor, batch=None):
    """Runs a forecast from a batch of ones (default); returns lead times (h) and 2t."""
    if batch is None:
        multistep = predictor.forecaster.multistep
        batch = torch.ones((1, multistep, 1, POINTS, len(DATASET_VARIABLES)))
    out = predictor.predict_step(({"data": batch}, [str(T0)]), 0)
    times = [(t - T0) / H for t in out["times"]]
    values = out["pred"]["data"][0, :, 0, 0]
    return times, values


def test_interpolator_does_not_reforecast_last():
    """Output steps 1..5: the interpolator fills in between, the forecaster provides every 6 h."""
    times, values = run(make_interpolator([1, 2, 3, 4, 5]))
    assert times == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18]
    # lead time 0 is the input state (2t = 1 from the batch)
    assert values[0] == 1
    # hours 1-5 and 7-11 from the interpolator (two calls), 6 and 12 from the forecaster
    assert list(values[1:6]) == [1001, 1002, 1003, 1004, 1005]
    assert values[6] == 100
    assert list(values[7:12]) == [1001, 1002, 1003, 1004, 1005]
    assert values[12] == 101
    # beyond the interpolation length the forecaster output is written as is
    assert values[13] == 102


def test_interpolator_reforecasts_last():
    """Output steps 1..6: the interpolator also outputs the right boundary, replacing the
    forecaster's value there; later lead times still come from the forecaster."""
    times, values = run(make_interpolator([1, 2, 3, 4, 5, 6]))
    assert times == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18]
    assert values[0] == 1
    assert list(values[1:7]) == [1001, 1002, 1003, 1004, 1005, 1006]
    assert list(values[7:13]) == [1001, 1002, 1003, 1004, 1005, 1006]
    assert values[13] == 102


def test_reforecast_last_off_writes_the_forecaster():
    """Output steps 1..6 with reforecast_last False: the forecaster provides the right
    boundary, the interpolator's output there is dropped."""
    times, values = run(make_interpolator([1, 2, 3, 4, 5, 6], reforecast_last=False))
    assert times == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18]
    assert list(values[1:6]) == [1001, 1002, 1003, 1004, 1005]
    assert values[6] == 100
    assert list(values[7:12]) == [1001, 1002, 1003, 1004, 1005]
    assert values[12] == 101
    assert values[13] == 102


def test_interpolator_outputs_both_boundaries():
    """Output steps 0..6: the left-boundary output is dropped (lead time 0 is the input state,
    later left boundaries the previous interval's right one), the right boundary is the
    interpolator's by default and the forecaster's with reforecast_last False."""
    times, values = run(make_interpolator([0, 1, 2, 3, 4, 5, 6]))
    assert times == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18]
    assert values[0] == 1
    # the fake model numbers its outputs from 1, so step k is 1000 + k + 1
    assert list(values[1:7]) == [1002, 1003, 1004, 1005, 1006, 1007]
    assert list(values[7:13]) == [1002, 1003, 1004, 1005, 1006, 1007]
    assert values[13] == 102

    times, values = run(make_interpolator([0, 1, 2, 3, 4, 5, 6], reforecast_last=False))
    assert times == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18]
    assert values[0] == 1
    assert list(values[1:6]) == [1002, 1003, 1004, 1005, 1006]
    assert values[6] == 100
    assert list(values[7:12]) == [1002, 1003, 1004, 1005, 1006]
    assert values[12] == 101


def test_check_interpolator_geometry():
    check_interpolator_geometry([0, 6], [1, 2, 3, 4, 5])
    check_interpolator_geometry([0, 6], [0, 1, 2, 3, 4, 5, 6])
    with pytest.raises(ValueError, match="two input steps"):
        check_interpolator_geometry([0, 6, 12], [1, 2, 3, 4, 5])
    with pytest.raises(ValueError, match="two input steps"):
        check_interpolator_geometry([-6, 0], [-5, -4, -3, -2, -1])
    with pytest.raises(ValueError, match=r"\[7\] do not"):
        check_interpolator_geometry([0, 6], [1, 2, 3, 4, 5, 6, 7])


def test_check_predictor_checkpoints():
    check_predictor_checkpoints(
        {"forecaster": 1, "interpolator": 2},
        ["forecaster", "interpolator"],
        [],
        "A",
        "x",
    )
    check_predictor_checkpoints(
        {"interpolator": 2}, ["interpolator"], ["forecaster"], "A", "x"
    )
    with pytest.raises(ValueError, match="needs the checkpoints.*use B instead"):
        check_predictor_checkpoints(
            {"interpolator": 2},
            ["forecaster", "interpolator"],
            [],
            "A",
            "use B instead",
        )
    with pytest.raises(ValueError, match=r"takes no \['forecaster'\] checkpoint"):
        check_predictor_checkpoints(
            {"forecaster": 1, "interpolator": 2},
            ["interpolator"],
            ["forecaster"],
            "A",
            "x",
        )


def test_interpolator_requires_static_forcings_dataset_variables():
    predictor = make_interpolator([1, 2, 3, 4, 5])
    predictor.forcing_dataset_interp = _Dataset([T0], ["lsm", "z"], POINTS)
    with pytest.raises(ValueError, match="Missing the following static forcings"):
        run(predictor)


def test_resolve_reforecast_last():
    # default: whether the interpolator outputs the right boundary
    assert resolve_reforecast_last([0, 6], [1, 2, 3, 4, 5, 6]) is True
    assert resolve_reforecast_last([0, 6], [1, 2, 3, 4, 5]) is False
    # the model option can switch it off, or insist on it when the interpolator outputs it
    assert resolve_reforecast_last([0, 6], [1, 2, 3, 4, 5, 6], False) is False
    assert resolve_reforecast_last([0, 6], [1, 2, 3, 4, 5, 6], True) is True
    with pytest.raises(ValueError, match="reforecast_last=True"):
        resolve_reforecast_last([0, 6], [1, 2, 3, 4, 5], True)


# The interpolator's inputs come from full forecaster states: the variables of these
# interpolators that the forecaster (NAMES, FORCING, DIAGNOSTIC) lacks or treats differently
INTERP_WITH_TP_INPUT = (NAMES, FORCING, [])  # tp is a forecaster diagnostic
INTERP_WITH_SDOR = (
    NAMES + ["sdor"],
    FORCING + ["sdor"],
    DIAGNOSTIC,
)  # extra static forcing


def boundary_inputs(predictor, name):
    """Per interpolator call, the value of input variable ``name`` at both boundaries."""
    index = predictor.interpolator.model_index["data"].input.name_to_index[name]
    return [x[0, :, 0, 0, index].tolist() for x in predictor.interpolator_inputs]


@pytest.mark.parametrize("multistep", [1, 2, 3])
def test_boundaries_are_forecaster_states(multistep):
    """The boundaries are the dataset state at the start and the forecaster's output after
    that, for forecasters with fewer, as many and more input steps than the interpolator has
    boundaries; the outputs are the same."""
    predictor = make_interpolator([1, 2, 3, 4, 5], forecaster_multistep=multistep)
    times, values = run(predictor)
    assert times == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18]
    assert list(values[1:6]) == [1001, 1002, 1003, 1004, 1005]
    assert values[6] == 100 and values[12] == 101 and values[13] == 102
    # 2t at the boundaries: the dataset at the start, then the forecaster (100 + step)
    assert boundary_inputs(predictor, "2t") == [[1.0, 100.0], [100.0, 101.0]]


def test_interpolator_input_from_forecaster_diagnostic():
    """A diagnostic variable of the forecaster (tp) that the interpolator takes as input comes
    from the dataset at the start and from the forecaster's output after that."""
    predictor = make_interpolator(
        [1, 2, 3, 4, 5], interpolator_variables=INTERP_WITH_TP_INPUT
    )
    batch = torch.ones((1, 2, 1, POINTS, len(DATASET_VARIABLES)))
    batch[..., DATASET_VARIABLES.index("tp")] = 7.0
    times, values = run(predictor, batch)
    assert len(predictor.interpolator_inputs) == 2
    assert boundary_inputs(predictor, "tp") == [[7.0, 200.0], [200.0, 201.0]]
    assert boundary_inputs(predictor, "2t") == [[1.0, 100.0], [100.0, 101.0]]
    # the lead time 0 output keeps the forecaster's convention: only the model inputs of the
    # dataset state, so a diagnostic required there is NaN
    assert values[0] == 1


def test_interpolator_input_missing_from_the_forecaster():
    # a forecaster diagnostic the dataset does not hold for the start of the forecast
    with pytest.raises(
        ValueError, match=r"\['tp'\].*diagnostic variables of the forecaster"
    ):
        make_interpolator(
            [1, 2, 3, 4, 5],
            interpolator_variables=INTERP_WITH_TP_INPUT,
            dataset_variables=[v for v in DATASET_VARIABLES if v != "tp"],
        )
    # a variable the forecaster does not have at all, even if the dataset holds it
    with pytest.raises(
        ValueError, match=r"\['extra'\].*neither predicts them nor takes"
    ):
        make_interpolator(
            [1, 2, 3, 4, 5],
            interpolator_variables=(NAMES + ["extra"], FORCING, DIAGNOSTIC),
        )


def test_interpolator_static_forcing_not_in_forecaster():
    """A static forcing of the interpolator that neither the forecaster nor the dataset has
    comes from the static forcings dataset."""
    with pytest.raises(ValueError, match="Missing the following static forcings"):
        run(make_interpolator([1, 2, 3, 4, 5], interpolator_variables=INTERP_WITH_SDOR))
    predictor = make_interpolator(
        [1, 2, 3, 4, 5],
        interpolator_variables=INTERP_WITH_SDOR,
        static_forcings_variables=("lsm", "z", "cos_latitude", "sdor"),
    )
    times, values = run(predictor)
    assert list(values[1:6]) == [1001, 1002, 1003, 1004, 1005]
    # _Dataset: variable i of time step 0 is 10 i + point index
    assert boundary_inputs(predictor, "sdor") == [[30.0, 30.0], [30.0, 30.0]]
