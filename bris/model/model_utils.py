from dataclasses import dataclass

import numpy as np
import torch
from anemoi.models.data_indices.index import DataIndex, ModelIndex

from ..checkpoint import Checkpoint
from ..forcings import anemoi_dynamic_forcings
from ..utils import (  # noqa: F401  (re-exported for the predictors)
    get_interpolator_boundary_times,
    get_interpolator_interp_times,
)


def get_model_static_forcings(
    selection: list,
    data_normalized: torch.Tensor,
    internal_data: DataIndex,
) -> dict:
    """Static forcings of a model, taken from a state.

    Every forcing in ``selection`` that is not computed on the fly (see
    :func:`bris.forcings.anemoi_dynamic_forcings`) is read from ``data_normalized`` as it is:
    cos/sin of latitude/longitude, lsm, z and any other time-constant input of the model (e.g.
    physiography fields). ``data_normalized`` should be the starting state of the forecast, not
    the first time step of the dataset: z (and in principle the other fields) change with model
    updates in long datasets.

    Args:
        selection (list): Forcing names of the model (the dynamic ones are skipped).

        data_normalized (torch.Tensor): Normalized state in the data-index variable order,
            shape (..., points, variables); leading dimensions (e.g. batch, ensemble) are kept.

        internal_data (DataIndex): Data index object, from checkpoint.data_indices

    Returns:
        dict: forcing name -> tensor of shape (..., points), a compact copy of the state values
    """
    if selection is None:
        return None
    dynamic = anemoi_dynamic_forcings()
    return {
        name: data_normalized[..., internal_data.input.name_to_index[name]]
        .contiguous()
        .float()
        for name in selection
        if name not in dynamic
    }


def static_forcing_time_index(dates: np.ndarray, time: np.datetime64) -> int:
    """Index of the time step of a dataset whose static forcings are valid at ``time``.

    That is the latest date <= time (static fields change at model updates and stay valid
    until the next one), or 0 if time is before the first date.

    Args:
        dates (np.ndarray): The dataset dates (datetime64), sorted.
        time (np.datetime64): Start time of the forecast.
    """
    dates = np.asarray(dates, dtype="datetime64[s]")
    index = int(np.searchsorted(dates, np.datetime64(time, "s"), side="right")) - 1
    return max(index, 0)


@dataclass
class VariableMapping:
    """How the variables of a dataset (or any ordered variable list) map onto a model.

    Built by :meth:`VariableMapping.build`. ``dataset_variables`` is the variable order of the
    source the model input is assembled from: a data reader for a forecaster or an interpolator
    run from the dataset, or the forecaster's full state (``all`` of the forecaster's mapping)
    for an interpolator run between forecaster states.

    Attributes:
        all: All variables of the model in data-index order (the variable order of a state in
            data order: the model inputs, i.e. prognostic variables and forcings, and the
            diagnostic variables; ``data_index.input.full`` selects the inputs).
        dynamic_forcings: Model forcings computed on the fly (see bris.forcings).
        static_forcings: The other model forcings, taken from a state or a dataset.
        variables_input: Data-index positions of the required output variables (lead time 0).
        variables_output: Model-output positions of the required output variables.
        prognostic_dataset / prognostic_input: Positions of the prognostic variables in the
            dataset order and in ``all``.
        static_forcings_dataset / static_forcings_input: The same for the static forcings
            (those the dataset holds, see ``build``'s ``require_static_forcings``).
        dynamic_forcings_input: Positions of the dynamic forcings in ``all``.
        diagnostic_dataset / diagnostic_input: Positions of the diagnostic variables (outputs
            that are not inputs) that the dataset holds, in the dataset order and in ``all``.
        outputs_model / outputs_input: Positions of every model output variable (prognostic
            and diagnostic) in the model output and in ``all``.
    """

    all: list[str]
    dynamic_forcings: list[str]
    static_forcings: list[str]
    variables_input: list[int]
    variables_output: list[int]
    prognostic_dataset: torch.Tensor
    static_forcings_dataset: torch.Tensor
    prognostic_input: torch.Tensor
    static_forcings_input: torch.Tensor
    dynamic_forcings_input: torch.Tensor
    diagnostic_dataset: torch.Tensor
    diagnostic_input: torch.Tensor
    outputs_model: torch.Tensor
    outputs_input: torch.Tensor

    @classmethod
    def build(
        cls,
        output_variables: list,
        dataset_variables: list,
        internal_data: DataIndex,
        internal_model: ModelIndex,
        decoder_name: str,
        require_static_forcings: bool = True,
    ) -> "VariableMapping":
        """
        Args:
            output_variables (list): Variables to output, i.e. those the outputs require (must exist in the model output).
            dataset_variables (list): Variable order of the source the model input is built from.
            internal_data (DataIndex): Data index object, from checkpoint.data_indices
            internal_model (ModelIndex): Model index object, from checkpoint.data_indices.model
            decoder_name (str): Name of the dataset, for error messages.
            require_static_forcings (bool): Whether the static forcings must be in
                ``dataset_variables``; False for a model that takes them from a static forcings
                dataset instead of the source (see InputBuilder.set_static_forcings_from_dataset).
        """
        variables_input = [
            internal_data.input.name_to_index[name] for name in output_variables
        ]
        variables_output = [
            internal_model.output.name_to_index[name] for name in output_variables
        ]

        all_variables = [
            var
            for var, _ in sorted(
                internal_data.input.name_to_index.items(), key=lambda item: item[1]
            )
        ]

        prognostic = prognostic_inputs(internal_model)
        forcings = [
            name
            for name, index in internal_model.input.name_to_index.items()
            if index in internal_model.input.forcing
        ]
        dynamic = anemoi_dynamic_forcings()
        dynamic_forcings = [f for f in dynamic if f in forcings]
        static_forcings = [f for f in forcings if f not in dynamic]
        diagnostic = [
            var
            for var in all_variables
            if var not in internal_model.input.name_to_index
        ]
        outputs = sorted(
            internal_model.output.name_to_index.items(), key=lambda x: x[1]
        )

        required = prognostic + (static_forcings if require_static_forcings else [])
        missing = [var for var in required if var not in dataset_variables]
        if len(missing) > 0:
            raise ValueError(
                f"Missing the following required variables in dataset {decoder_name}: {missing}"
            )

        def dataset_positions(names):
            return torch.tensor(
                [i for i, var in enumerate(dataset_variables) if var in names],
                dtype=torch.int64,
            )

        def input_positions(names):
            return torch.tensor(
                [all_variables.index(var) for var in dataset_variables if var in names],
                dtype=torch.int64,
            )

        return cls(
            all=all_variables,
            dynamic_forcings=dynamic_forcings,
            static_forcings=static_forcings,
            variables_input=variables_input,
            variables_output=variables_output,
            prognostic_dataset=dataset_positions(prognostic),
            static_forcings_dataset=dataset_positions(static_forcings),
            prognostic_input=input_positions(prognostic),
            static_forcings_input=input_positions(static_forcings),
            dynamic_forcings_input=input_positions(dynamic_forcings),
            diagnostic_dataset=dataset_positions(diagnostic),
            diagnostic_input=input_positions(diagnostic),
            outputs_model=torch.tensor(
                [index for _, index in outputs], dtype=torch.int64
            ),
            outputs_input=torch.tensor(
                [all_variables.index(name) for name, _ in outputs], dtype=torch.int64
            ),
        )


def prognostic_inputs(internal_model: ModelIndex) -> list[str]:
    """Names of a model's prognostic input variables, in model-input order."""
    return [
        name
        for name, index in internal_model.input.name_to_index.items()
        if index in internal_model.input.prognostic
    ]


def check_interpolator_inputs(
    interpolator_model: ModelIndex,
    forecaster_model: ModelIndex,
    dataset_variables: list,
) -> None:
    """
    Check that the forecaster's states provide every variable an interpolator run between them
    reads from its boundary states (its prognostic variables; the interpolator computes its
    dynamic forcings and takes its static forcings from a dataset).

    The boundary states are full states of the forecaster (see InputBuilder.full_state): at
    the start of the forecast the dataset state, after that the forecaster's output (prognostic
    and diagnostic variables) with its forcings. A variable the interpolator reads must therefore
    be a variable of the forecaster, and if it is one of the forecaster's diagnostic variables,
    which are not inputs of the forecaster, the dataset must hold it as well for the start of the
    forecast.

    Args:
        interpolator_model (ModelIndex): Model index of the interpolator for the dataset.
        forecaster_model (ModelIndex): Model index of the forecaster for the dataset.
        dataset_variables (list): Variables of the dataset the forecast starts from.
    """
    needed = prognostic_inputs(interpolator_model)
    inputs = forecaster_model.input.name_to_index
    outputs = forecaster_model.output.name_to_index
    not_provided = [v for v in needed if v not in inputs and v not in outputs]
    if not_provided:
        raise ValueError(
            f"The interpolator takes {not_provided} as input, but the forecaster neither "
            "predicts them nor takes them as input, so the forecast states cannot provide them"
        )
    not_at_start = [
        v
        for v in needed
        if v in outputs and v not in inputs and v not in dataset_variables
    ]
    if not_at_start:
        raise ValueError(
            f"The interpolator takes {not_at_start} as input. They are diagnostic variables "
            "of the forecaster: after the start of the forecast they come from the "
            "forecaster's output, at the start from the dataset, which does not hold them"
        )


def insert_forcings(
    x: torch.Tensor, forcings: dict, name_to_index: dict, time_index: int
) -> torch.Tensor:
    """Write forcing fields into one time step of a model input tensor, in place.

    Args:
        x (torch.Tensor): Input tensor of shape (batch, time, ensemble, points, variables).
        forcings (dict): Forcing name -> value: a scalar, a (points,) array, or a tensor
            broadcastable to (batch, ensemble, points), e.g. from get_dynamic_forcings and
            get_model_static_forcings.
        name_to_index (dict): Variable name -> position in the last dimension of ``x``.
        time_index (int): Time step of ``x`` to write to.
    """
    for name, value in forcings.items():
        if isinstance(value, np.ndarray):
            value = torch.from_numpy(value)
        if isinstance(value, torch.Tensor):
            value = value.to(dtype=x.dtype, device=x.device)
        x[:, time_index, :, :, name_to_index[name]] = value
    return x


def get_dataset_names(checkpoint: Checkpoint) -> list[str]:
    """Names of the datasets (encoders/decoders) of a checkpoint's model."""
    model = checkpoint.model.model
    if hasattr(model, "inputs"):
        return list(model.inputs)
    if hasattr(model, "dataset_names"):  # Compatibility with anemoi core main
        return list(model.dataset_names)
    return ["data"]  # Legacy compatibility


def get_internal_indices(data_indices) -> tuple[DataIndex, ModelIndex]:
    """The (data, model) index objects of one dataset of a checkpoint.

    Checkpoints with a remapper carry ``internal_data``/``internal_model`` (the indices of the
    pre-processed state); older checkpoints only ``data``/``model``.
    """
    if hasattr(data_indices, "internal_data") and hasattr(
        data_indices, "internal_model"
    ):
        return data_indices.internal_data, data_indices.internal_model
    return data_indices.data, data_indices.model


def check_predictor_checkpoints(
    checkpoints: dict,
    required: list[str],
    forbidden: list[str],
    predictor: str,
    alternative: str,
) -> None:
    """
    Check that config.checkpoints holds the checkpoints a predictor runs (and none it cannot
    use), with a message naming the predictor to use otherwise.

    Args:
        checkpoints: The checkpoints of the run, by name.
        required, forbidden: Checkpoint names the predictor needs / cannot take.
        predictor: The predictor's name, for the message.
        alternative: What to do instead, for the message.
    """
    missing = [name for name in required if name not in checkpoints]
    unexpected = [name for name in forbidden if name in checkpoints]
    if missing:
        raise ValueError(
            f"{predictor} needs the checkpoints {required} but config.checkpoints has "
            f"{list(checkpoints)}; {alternative}"
        )
    if unexpected:
        raise ValueError(
            f"{predictor} takes no {unexpected} checkpoint but config.checkpoints has "
            f"{list(checkpoints)}; {alternative}"
        )


def check_interpolator_geometry(
    input_steps: list[int], output_steps: list[int]
) -> None:
    """
    Check that an interpolator has the geometry the predictors run it with: two input steps,
    0 and the right boundary of one interval, and output steps within that interval. Outputs at
    the boundaries are allowed: the one at the left boundary is dropped (that state is always
    already provided), the one at the right boundary follows ``reforecast_last``.

    Args:
        input_steps, output_steps: The interpolator's input and output steps (ModelRunner).
    """
    if len(input_steps) != 2 or input_steps[0] != 0:
        raise ValueError(
            "The interpolator must have two input steps, 0 and the right boundary of the "
            f"interval, but its input steps are {list(input_steps)}"
        )
    outside = [s for s in output_steps if not 0 <= s <= input_steps[-1]]
    if outside:
        raise ValueError(
            f"The interpolator's output steps {list(output_steps)} must lie within its input "
            f"steps {list(input_steps)}, but {outside} do not"
        )


def resolve_reforecast_last(
    input_steps: list[int], output_steps: list[int], override: bool | None = None
) -> bool:
    """
    Whether an interpolator provides the right boundary of each interval: by default when it
    outputs it (its last input and output steps coincide), which the model option
    ``reforecast_last`` can switch off (the forecaster or the dataset provides the boundary) or
    insist on.

    Args:
        input_steps, output_steps: The interpolator's input and output steps (ModelRunner).
        override: The ``reforecast_last`` model option; None follows the checkpoint.
    """
    outputs_boundary = input_steps[-1] == output_steps[-1]
    if override is None:
        return outputs_boundary
    if override and not outputs_boundary:
        raise ValueError(
            "reforecast_last=True requires an interpolator that outputs the right boundary, "
            f"but its input steps are {list(input_steps)} and its output steps {list(output_steps)}"
        )
    return bool(override)
