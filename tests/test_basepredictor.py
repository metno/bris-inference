"""The predict_step contract of BasePredictor: a subclass only implements forecast()."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from anemoi.utils.config import DotDict

from bris.model.basepredictor import BasePredictor
from bris.writer import CustomWriter


class _Checkpoint:
    metadata = DotDict(
        {"provenance_training": {"module_versions": {"anemoi.training": "0.0"}}}
    )


class _Predictor(BasePredictor):
    """The input state, the input state + 1, + 2, ... for one variable, 6 h apart."""

    def __init__(self, num_leadtimes=2, **kwargs):
        super().__init__(
            checkpoints={"forecaster": _Checkpoint()},
            hardware_config={},
            num_members_in_parallel=1,
            **kwargs,
        )
        self.member_id = 0
        self.num_leadtimes = num_leadtimes
        self.seen = []
        # What happens, in order: ("forecast", lead time) and ("write", start of the block)
        self.events = []

    def forecast(self, batch, time):
        self.seen.append((set(batch), time))
        x = batch["data"][:, -1, 0, :, :1]  # (batch, points, 1)
        for step in range(self.num_leadtimes):
            self.events.append(("forecast", step))
            yield time + step * np.timedelta64(6, "h"), {"data": x + step}

    def write_block(self, prediction):
        self.events.append(("write", prediction["start"]))
        self.written.append(prediction)


def test_predict_step_wraps_forecast():
    predictor = _Predictor()
    states = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(1, 2, 1, 3, 2)
    batch = ({"data": states}, ["2022-01-01T06:00:00"])

    out = predictor.predict_step(batch, 0)

    time = np.datetime64("2022-01-01T06")
    assert predictor.seen == [({"data"}, time)]
    assert out["times"] == [time, np.datetime64("2022-01-01T12")]
    # lead times stacked on axis 1, float32 numpy
    assert out["pred"]["data"].shape == (1, 2, 3, 1)
    assert out["pred"]["data"].dtype == np.float32
    np.testing.assert_array_equal(
        out["pred"]["data"][0, 0, :, 0], states[0, -1, 0, :, 0].numpy()
    )
    np.testing.assert_array_equal(
        out["pred"]["data"][0, 1, :, 0], states[0, -1, 0, :, 0].numpy() + 1
    )
    assert out["group_rank"] == 0
    assert out["start"] == 0
    assert out["last"]

    # ensemble members run in sequence are numbered per initialisation time
    assert out["ensemble_member"] == 0
    assert predictor.predict_step(batch, 1)["ensemble_member"] == 1
    other = ({"data": states}, ["2022-01-02T06:00:00"])
    assert predictor.predict_step(other, 2)["ensemble_member"] == 0


def test_predict_step_writes_blocks():
    """With leadtimes_per_write a forecast is handed to the writer block by block, each block
    before the lead times after it are computed; the last block is returned"""
    predictor = _Predictor(num_leadtimes=5, leadtimes_per_write=2)
    predictor.written = []
    states = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(1, 2, 1, 3, 2)
    batch = ({"data": states}, ["2022-01-01T06:00:00"])

    last = predictor.predict_step(batch, 0)

    # A block is written when the forecast has moved one lead time past it: only then is it
    # known not to be the last block, which Lightning writes
    assert predictor.events == [
        ("forecast", 0),
        ("forecast", 1),
        ("forecast", 2),
        ("write", 0),
        ("forecast", 3),
        ("forecast", 4),
        ("write", 2),
    ]
    blocks = predictor.written + [last]
    assert [block["start"] for block in blocks] == [0, 2, 4]
    assert [block["last"] for block in blocks] == [False, False, True]
    time = np.datetime64("2022-01-01T06")
    times = [time + step * np.timedelta64(6, "h") for step in range(5)]
    assert [block["times"] for block in blocks] == [times[:2], times[2:4], times[4:]]
    pred = np.concatenate([block["pred"]["data"] for block in blocks], axis=1)
    first = states[0, -1, 0, :, 0].numpy()
    np.testing.assert_array_equal(pred[0, :, :, 0], first + np.arange(5)[:, None])

    # The blocks of a forecast belong to one member; the next forecast from the same time
    # is the next member
    assert {block["ensemble_member"] for block in blocks} == {0}
    predictor.written = []
    assert predictor.predict_step(batch, 1)["ensemble_member"] == 1
    assert {block["ensemble_member"] for block in predictor.written} == {1}

    # Blocks that hold the whole forecast: nothing is written before the end
    for leadtimes_per_write in [5, 7, None]:
        predictor = _Predictor(num_leadtimes=5, leadtimes_per_write=leadtimes_per_write)
        predictor.written = []
        out = predictor.predict_step(batch, 0)
        assert predictor.written == []
        assert out["start"] == 0
        assert out["pred"]["data"].shape == (1, 5, 3, 1)

    with pytest.raises(ValueError, match="leadtimes_per_write"):
        _Predictor(leadtimes_per_write=0)


class _Writer(CustomWriter):
    def __init__(self):
        self.blocks = []

    def write(self, prediction):
        self.blocks.append(prediction)


def test_write_block_needs_a_writer():
    """The blocks of a forecast go to the CustomWriter of the trainer. Without one they would
    be lost, so that is an error"""
    predictor = _Predictor()
    writer = _Writer()
    predictor.trainer = SimpleNamespace(callbacks=[object(), writer])
    BasePredictor.write_block(predictor, {"start": 0})
    assert writer.blocks == [{"start": 0}]

    predictor.trainer = SimpleNamespace(callbacks=[object()])
    with pytest.raises(RuntimeError, match="CustomWriter"):
        BasePredictor.write_block(predictor, {"start": 0})
