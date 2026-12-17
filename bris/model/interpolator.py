import numpy as np
import torch
from anemoi.datasets import open_dataset

from ..checkpoint import Checkpoint
from ..data.datamodule import DataModule
from .basepredictor import BasePredictor, ForecastOutputs
from .model_utils import (
    check_interpolator_geometry,
    check_interpolator_inputs,
    check_predictor_checkpoints,
    get_interpolator_boundary_times,
    get_interpolator_interp_times,
    resolve_reforecast_last,
)
from .runner import ModelRunner


class Interpolator(BasePredictor):
    """
    Combined forecaster and temporal interpolator.

    The forecaster is rolled out as in BrisPredictor; after each of the first
    ``interpolation_length`` forecaster steps the interpolator fills in the lead times between
    the boundary states: the last two full states of the forecaster in physical units, i.e. its
    prognostic variables, forcings and diagnostic variables (InputBuilder.full_state). At the
    start of the forecast that is the dataset state, after that the forecaster's output. So the
    interpolator can take as input any variable the forecaster predicts, also one that is only a
    diagnostic of the forecaster (then the dataset must hold it for the start of the forecast,
    see model_utils.check_interpolator_inputs), and its static forcings need not be variables
    of the forecaster (they come from static_forcings_dataset). An interpolator that
    also outputs the right boundary provides that lead time instead of the forecaster, unless
    the model option ``reforecast_last`` is False; its output at the left boundary is never
    written (that state is already provided, by the initial state or the previous interval).

    The checkpoints' properties (time steps, input/output steps, dataset names, indices,
    processors) live on ``self.forecaster`` and ``self.interpolator`` (ModelRunners); this
    class holds the run configuration (forecast and interpolation length, release_cache,
    fcstep_const) and the combined rollout.

    Methods
    -------

    __init__

    add_datasets: Set up the input builders of both models.

    update_static_forcings: Set the static forcings of both models for a forecast.

    forecast: The forecaster rollout with the interpolator filling in between its steps.
    """

    def __init__(
        self,
        *args,
        checkpoints: dict[str, Checkpoint],
        datamodule: DataModule,
        checkpoints_config: dict,
        required_variables: dict,
        release_cache: bool = False,
        fcstep_const: bool = False,
        reforecast_last: bool | None = None,
        **kwargs,
    ) -> None:
        """
        Initialize Interpolator.

        Args:
            checkpoints: Dictionary containing 'forecaster' and 'interpolator' Checkpoint objects.
            datamodule: DataModule object for data handling.
            checkpoints_config: config.checkpoints; both models need "timestep_seconds" and "leadtimes",
                the interpolator also "static_forcings_dataset".
            required_variables: Variables the outputs require, per dataset.
            release_cache: Boolean flag to release cache (default: False).
            fcstep_const: Boolean flag for constant forecast step (default: False).
            reforecast_last: Whether the interpolator provides the right boundary of each
                interval (model_utils.resolve_reforecast_last); default: when it outputs it.
        """

        check_predictor_checkpoints(
            checkpoints,
            required=["forecaster", "interpolator"],
            forbidden=[],
            predictor="Interpolator",
            alternative="to run the interpolator between states read from the dataset, "
            "without a forecaster, use bris.model.InterpolatorOnly",
        )
        super().__init__(
            *args,
            checkpoints=checkpoints,
            release_cache=release_cache,
            fcstep_const=fcstep_const,
            **kwargs,
        )
        self.forecaster = ModelRunner(
            checkpoints["forecaster"],
            timestep=np.timedelta64(
                checkpoints_config["forecaster"]["timestep_seconds"], "s"
            ),
        )
        self.interpolator = ModelRunner(
            checkpoints["interpolator"],
            timestep=np.timedelta64(
                checkpoints_config["interpolator"]["timestep_seconds"], "s"
            ),
            input_steps=get_interpolator_boundary_times(checkpoints["interpolator"]),
            output_steps=get_interpolator_interp_times(checkpoints["interpolator"]),
        )
        assert len(self.forecaster.dataset_names) == 1, (
            "Interpolator is currently only compatible with single dataset checkpoints"
        )
        assert len(self.interpolator.dataset_names) == 1, (
            "Interpolator is currently only compatible with single dataset checkpoints"
        )
        self.ds_name_fc = self.forecaster.dataset_names[0]
        self.ds_name_interp = self.interpolator.dataset_names[0]

        self.forecast_length = checkpoints_config["forecaster"]["leadtimes"]
        self.interpolation_length = checkpoints_config["interpolator"]["leadtimes"]

        data_reader = datamodule.data_readers[self.ds_name_fc]
        self.add_datasets(
            required_variables,
            data_reader.variables,
            data_reader.latitudes,
            data_reader.longitudes,
        )

        # The interpolator's static forcings come from the time step valid at the start of each
        # forecast of the static forcings dataset, by default the run's dataset (see
        # update_static_forcings)
        forcings_config = checkpoints_config["interpolator"].get(
            "static_forcings_dataset"
        )
        self.forcing_dataset_interp = (
            data_reader if forcings_config is None else open_dataset(forcings_config)
        )

        check_interpolator_geometry(
            self.interpolator.input_steps, self.interpolator.output_steps
        )
        # Whether the interpolator provides the right boundary of each interval (then the
        # forecaster's output at that time is not written)
        self.reforecast_last = resolve_reforecast_last(
            self.interpolator.input_steps,
            self.interpolator.output_steps,
            reforecast_last,
        )

    def add_datasets(
        self,
        required_variables: dict,
        dataset_variables: list,
        latitudes: np.ndarray,
        longitudes: np.ndarray,
    ) -> None:
        """
        Set up the input builders: the forecaster's input is built from the dataset, the
        interpolator's from the forecaster's full states (data order, physical units; see
        forecast). The interpolator's static forcings come from static_forcings_dataset, so
        they need not be variables of the forecaster.

        Args:
            required_variables: Variables the outputs require, per dataset.
            dataset_variables: Variables of the dataset the forecasts start from.
            latitudes, longitudes: Grid coordinates of the dataset.
        """
        self.forecaster_builder = self.forecaster.add_dataset(
            self.ds_name_fc,
            output_variables=required_variables[self.ds_name_fc],
            dataset_variables=dataset_variables,
            latitudes=latitudes,
            longitudes=longitudes,
        )
        check_interpolator_inputs(
            self.interpolator.model_index[self.ds_name_interp],
            self.forecaster.model_index[self.ds_name_fc],
            dataset_variables,
        )
        self.interpolator_builder = self.interpolator.add_dataset(
            self.ds_name_interp,
            output_variables=required_variables[self.ds_name_interp],
            dataset_variables=self.forecaster_builder.mapping.all,
            latitudes=latitudes,
            longitudes=longitudes,
            require_static_forcings=False,
        )

    @staticmethod
    def initial_boundaries(state: torch.Tensor, n_boundary: int) -> torch.Tensor:
        """
        The boundary states at the start of a forecast: the full forecaster state, with NaN
        time steps in front if the forecaster has fewer input steps than the interpolator has
        boundaries (the earlier steps are dropped as the forecast advances).

        Args:
            state: Full forecaster state (InputBuilder.full_state), shape (batch, time,
                ensemble, points, variables).
            n_boundary: Number of boundary states of the interpolator.
        """
        missing = n_boundary - state.shape[1]
        if missing <= 0:
            return state
        pad = state.new_full((state.shape[0], missing, *state.shape[2:]), float("nan"))
        return torch.cat([pad, state], dim=1)

    def update_static_forcings(
        self, time: np.datetime64, state_normalized: torch.Tensor
    ) -> None:
        """
        Set the static forcings of both models for a forecast starting at ``time``: the
        forecaster's from the normalized starting state of the forecast, the interpolator's
        from the time step of static_forcings_dataset valid at ``time``.

        Args:
            time: Start time of the forecast.
            state_normalized: Normalized forecaster input in data order,
                shape (batch, multistep, ensemble, points, variables).
        """
        self.forecaster_builder.set_static_forcings_from_state(state_normalized[:, -1])
        self.interpolator_builder.set_static_forcings_from_dataset(
            self.forcing_dataset_interp, time
        )

    def forecast(
        self, batch: dict[str, torch.Tensor], time: np.datetime64
    ) -> ForecastOutputs:
        """
        The forecaster rollout with the interpolator filling in between its first
        ``interpolation_length`` steps, see BasePredictor.forecast.
        """
        assert len(batch) == 1, (
            "Interpolator is currently only compatible with single dataset checkpoints"
        )
        batch = batch[self.ds_name_fc]

        builder = self.forecaster_builder
        ds = self.ds_name_fc
        n_boundary = len(self.interpolator.input_steps)

        state = builder.build_state(batch, self.forecaster.input_times(time))
        initial = builder.initial_output(state, -1)

        # Full forecaster states in physical units (all variables, also the diagnostic ones
        # the dataset holds): the boundary states of the interpolator
        boundaries = self.initial_boundaries(
            builder.full_state(state, batch), n_boundary
        )

        state = self.forecaster.pre_process(
            state, ds, in_place=True, times=self.forecaster.input_times(time)
        )
        self.update_static_forcings(time, state)
        x = builder.to_model_order(state)
        yield time, {ds: initial}
        del initial

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for forecast_step in range(self.forecast_length - 1):
                y_pred = self.forecaster(
                    {ds: x},
                    model_comm_group=self.model_comm_group,
                    fcstep=self.fcstep(forecast_step),
                )[ds]
                y_physical = self.forecaster.post_process(y_pred, ds, in_place=False)

                next_time = time + self.forecaster.timestep
                x = builder.advance(x, y_pred, next_time)
                boundaries = builder.advance_full_state(
                    boundaries, y_physical, next_time
                )

                interpolated = forecast_step < self.interpolation_length
                if interpolated:
                    # The interpolator's output at the left boundary is always dropped (the
                    # state is already written), the one at the right boundary when the
                    # forecaster provides it
                    for output_time, output in self.interpolator.predict_from_states(
                        self.ds_name_interp,
                        boundaries[:, -n_boundary:],
                        time,
                        model_comm_group=self.model_comm_group,
                    ):
                        if output_time != time and (
                            self.reforecast_last or output_time != next_time
                        ):
                            yield output_time, {ds: output}
                if not (interpolated and self.reforecast_last):
                    yield next_time, {ds: builder.output(y_physical)}
                time = next_time

                if self.release_cache:
                    del y_pred, y_physical
                    torch.cuda.empty_cache()
