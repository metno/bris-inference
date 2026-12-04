import copy
import time
from abc import abstractmethod

import numpy as np

from bris import derived, sources, utils
from bris.predict_metadata import PredictMetadata
from bris.utils import LOGGER


def instantiate(name: str, predict_metadata: PredictMetadata, workdir: str, init_args):
    """Creates an object of type name with config

    Args:
        predict_metadata: Contains metadata about the bathc the output will recive
        init_args: Arguments to pass to Output constructor
    """
    if name == "verif":
        # Parse obs sources
        obs_sources = []

        # Convert to dict, since overriding obs_sources doesn't seem to work with OmegaConf
        args = {**init_args}
        for source in init_args["obs_sources"]:
            for source_name, opts in source.items():
                obs_sources += [sources.instantiate(source_name, opts)]
        args["obs_sources"] = obs_sources
        return Verif(predict_metadata, workdir, **args)

    if name == "netcdf":
        return Netcdf(predict_metadata, workdir, **init_args)

    if name == "grib":
        return Grib(predict_metadata, workdir, **init_args)

    if name == "zarr":
        return Zarr(predict_metadata, workdir, **init_args)

    if name == "powerspectrum_global":
        return SHPowerSpectrum(predict_metadata, workdir, **init_args)

    if name == "powerspectrum_gridded":
        return DCTPowerSpectrum(predict_metadata, workdir, **init_args)

    raise ValueError(f"Invalid output: {name}")


def get_required_variables(name, init_args):
    """What variables does this output require? Return None if it will process all variables
    provided
    """

    if name in ["netcdf", "zarr"]:
        if "variables" in init_args:
            variables = list(init_args["variables"])
            variables += _required_inputs(init_args.get("extra_variables", []))
            if "accumulated_variables" in init_args:
                for var_name in init_args["accumulated_variables"]:
                    if var_name not in variables:
                        variables += [var_name]
            variables = sorted(set(variables))
            return variables
        return [None]

    if name in ["verif", "powerspectrum_gridded", "powerspectrum_global"]:
        variable = init_args["variable"]
        if derived.is_derived(variable):
            return derived.get_required_inputs(variable)
        return [variable]

    if name == "grib":
        if "variables" in init_args:
            variables = list(init_args["variables"])
            variables += _required_inputs(init_args.get("extra_variables", []))
            variables = sorted(set(variables))
            return variables
        return [None]

    raise ValueError(f"Invalid output: {name}")


def _required_inputs(extra_variables) -> list[str]:
    """The model variables needed to compute a list of extra (derived) variables"""
    variables = []
    for name in extra_variables:
        inputs = derived.get_required_inputs(name)
        if inputs is None:
            raise ValueError(f"No recipe to compute extra variable '{name}'")
        variables += inputs
    return variables


class Output:
    """This class writes output for a specific part of the domain"""

    def __init__(
        self, predict_metadata: PredictMetadata, extra_variables: list | None = None
    ):
        """Creates an object of type name with config

        Args:
            predict_metadata: Contains metadata about the batch the output will recieve
        """
        if extra_variables is None:
            extra_variables = []

        predict_metadata = copy.deepcopy(predict_metadata)
        for name in extra_variables:
            if name not in predict_metadata.variables:
                predict_metadata.variables += [name]

        self.pm = predict_metadata
        self.extra_variables = extra_variables
        # The lead time that the next block must start at, per forecast (reference time and
        # member) that has been added in part
        self._next_start: dict[tuple[int, int], int] = {}

    def add_forecast(
        self,
        times: list,
        ensemble_member: int,
        pred: np.ndarray,
        start: int = 0,
        last: bool = True,
    ):
        """Registers a forecast from a single ensemble member in the output

        A forecast can be added in several calls, each with a block of consecutive lead times:
        the blocks of a member must be added in order.

        Args:
            times: List of np.datetime64 objects, the times of the lead times in pred
            ensemble_member: Which ensemble member is this?
            pred: 3D numpy array with dimensions (leadtime, location, variable)
            start: Index of the first lead time in pred, in the lead times of the forecast
            last: Whether the forecast ends with this block: it must then be complete
        """

        # Append extra variables to prediction
        for name in self.extra_variables:
            if name not in self.pm.variables:
                self.pm.variables.append(name)

        # only do this once. For multiple members, intermediate calls this several times
        t0 = time.perf_counter()
        if pred.shape[2] != len(self.pm.variables):
            # Append extra variables to prediction

            def get(variable: str) -> np.ndarray:
                if variable not in self.pm.variables:
                    raise ValueError(
                        f"Cannot compute extra variable: '{variable}' is not available"
                    )
                return pred[..., [self.pm.variables.index(variable)]]

            extra_pred = [derived.compute(name, get) for name in self.extra_variables]
            pred = np.concatenate([pred] + extra_pred, axis=2)
        LOGGER.debug(
            f"outputs.add_forecast Calculate extra variables {self.extra_variables} in {time.perf_counter() - t0:.1f}s"
        )

        assert start >= 0
        assert start + pred.shape[0] <= self.pm.num_leadtimes
        if last and start + pred.shape[0] < self.pm.num_leadtimes:
            raise ValueError(
                f"The forecast ends after {start + pred.shape[0]} lead times, but the "
                f"output has {self.pm.num_leadtimes}"
            )
        assert pred.shape[1] == len(self.pm.lats)
        assert pred.shape[2] == len(self.pm.variables), (
            pred.shape[2],
            len(self.pm.variables),
        )
        assert ensemble_member >= 0
        assert ensemble_member < self.pm.num_members

        frt = self.forecast_reference_time(times, start)
        key = (frt, ensemble_member)
        if start > 0 and self._next_start.get(key) != start:
            expected = self._next_start.get(key)
            raise ValueError(
                f"A block that starts at lead time {start} of the forecast from "
                f"{utils.unixtime_to_datetime(frt)}, member {ensemble_member}, does not "
                "continue it: "
                + (
                    "no block of it is waiting for more"
                    if expected is None
                    else f"the blocks before it end at lead time {expected}"
                )
            )
        if start + pred.shape[0] < self.pm.num_leadtimes:
            self._next_start[key] = start + pred.shape[0]
        else:
            self._next_start.pop(key, None)

        t1 = time.perf_counter()
        self._add_forecast(times, ensemble_member, pred, start)
        LOGGER.debug(
            f"outputs.add_forecast called _add_forecast in {time.perf_counter() - t1:.1f}s"
        )

    def forecast_reference_time(self, times: list, start: int = 0) -> int:
        """The reference time (unixtime) of the forecast that a block belongs to

        Args:
            times: The times of the lead times in the block
            start: Index of the first of them in the lead times of the forecast
        """
        return int(utils.datetime_to_unixtime(times[0])) - int(
            np.round(self.pm.leadtimes[start])
        )

    def forecast_times(self, times: list, start: int = 0) -> list[np.datetime64]:
        """The times of all the lead times of a forecast, given a block of them

        Args:
            times: The times of consecutive lead times of the forecast
            start: Index of the first of them in the lead times of the forecast
        """
        leadtimes = np.round(np.asarray(self.pm.leadtimes, dtype=float)).astype(
            "timedelta64[s]"
        )
        forecast_times = times[0] - leadtimes[start] + leadtimes
        block = forecast_times[start : start + len(times)]
        if not np.array_equal(np.asarray(times, dtype=block.dtype), block):
            raise ValueError(
                f"The times {times[0]} to {times[-1]} are not the lead times {start} to "
                f"{start + len(times) - 1} of a forecast, which are {block[0]} to {block[-1]}"
            )
        return list(forecast_times)

    @abstractmethod
    def _add_forecast(
        self, times: list, ensemble_member: int, pred: np.ndarray, start: int = 0
    ):
        """Subclasses should implement this: see add_forecast, which has added the extra
        variables to pred and checked that the block continues its forecast"""
        raise NotImplementedError()

    def finalize(self):
        """Finalizes the output. This gets called after all add_forecast calls are done. Subclasses
        can override this, if necessary."""

    def reshape_pred(self, pred):
        """Reshape predictor matrix from points to x,y based on field_shape

        Args:
            pred: 3D numpy array with dimensions (leadtime, location, variable)

        Returns:
            4D numy array with dimensions (leadtime, y, x, variable)
        """
        assert self.pm.field_shape is not None

        T, _L, V = pred.shape
        shape = [T, self.pm.field_shape[0], self.pm.field_shape[1], V]
        pred = np.reshape(pred, shape)
        return pred

    def flatten_pred(self, pred):
        """Reshape predictor matrix on 2D points back to the original 1D set of points

        Args:
            pred: 4D numy array with dimensions (leadtime, y, x, variable)

        Returns:
            3D numpy array with dimensions (leadtime, location, variable)
        """
        assert len(pred.shape) == 4
        T, _Y, _X, V = pred.shape

        shape = [T, self.pm.field_shape[0] * self.pm.field_shape[1], V]
        pred = np.reshape(pred, shape)
        return pred


from .grib import Grib
from .intermediate import Intermediate
from .netcdf import Netcdf
from .spatial import DCTPowerSpectrum, SHPowerSpectrum
from .verif import Verif
from .zarr import Zarr
