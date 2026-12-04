import logging
import math
import os
from abc import abstractmethod
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch
from torch.distributed.distributed_c10d import ProcessGroup

from ..checkpoint import Checkpoint
from ..utils import check_anemoi_training
from ..writer import CustomWriter

LOGGER = logging.getLogger(__name__)

# What a predictor's forecast yields: (valid time, {dataset name: output}) per lead time, in
# order, each output of shape (batch, points, variables) as InputBuilder.output.
ForecastOutputs = Iterator[tuple[np.datetime64, dict[str, torch.Tensor]]]


class BasePredictor(pl.LightningModule):
    """
    An abstract class for implementing custom predictors.

    Holds the communication groups (set by the DDP strategy) and what every predictor shares:
    predict_step (the Lightning entry point: unpacks the batch, runs ``forecast`` and builds the
    prediction dicts that the writer consumes) and the ensemble member bookkeeping. Subclasses
    implement ``forecast``, a generator of ForecastOutputs.

    Methods
    -------

    __init__

    set_model_comm_group, set_ens_comm_group, set_reader_groups

    fcstep: The forecast step passed to the model.

    forecast (abstract): The forecast of one batch, one lead time at a time.

    predict_step: Run ``forecast`` on a batch; write it in blocks of lead times, or return it whole.

    write_block: Hand a block of a forecast to the writer while the forecast is running.
    """

    # The number of lead times in a block (see __init__); None: the forecast is one block
    leadtimes_per_write: int | None = None

    def __init__(
        self,
        *args: Any,
        checkpoints: dict[str, Checkpoint],
        hardware_config: dict,
        num_members_in_parallel: int,
        release_cache: bool = False,
        fcstep_const: bool = False,
        leadtimes_per_write: int | None = None,
        **kwargs: Any,
    ):
        """
        Set up the communication group variables (filled in by the DDP strategy) and the run options.

        Args:
            checkpoints {"forecaster": checkpoint_object, ...}: The checkpoints of the run; the
                forecaster, or the first one when there is no forecaster, decides whether the
                legacy communication-group handling (pre anemoi-training checkpoints) applies.
            hardware_config {"num_gpus_per_model": int, "num_gpus_per_node": int, "num_nodes": int}
            num_members_in_parallel: int
                Number of ensemble members in parallel. Used to track ensemble_id of each model when running
                ensemble members in sequence.
            release_cache
                Release cache (torch.cuda.empty_cache()) after each prediction step. This is useful for large
                models, but may slow down the prediction.
            fcstep_const
                For inference on non-rollout trained ensemble models. Keep fcstep constant at 0 as in training
                if True.
            leadtimes_per_write
                Write the forecast in blocks of this many lead times while it is running, so that
                only a few blocks are in memory at a time. Default: the whole forecast is written
                when it is complete.
        """

        super().__init__(*args, **kwargs)
        if leadtimes_per_write is not None and leadtimes_per_write < 1:
            raise ValueError(
                f"leadtimes_per_write must be at least 1, got {leadtimes_per_write}"
            )
        self.leadtimes_per_write = leadtimes_per_write
        self.num_members_in_parallel = num_members_in_parallel
        self.release_cache = release_cache
        self.fcstep_const = fcstep_const
        self.batch_info = {}

        primary = checkpoints.get("forecaster", next(iter(checkpoints.values())))
        if check_anemoi_training(primary.metadata):
            self.legacy = False

            self.model_comm_group = None
            self.model_comm_group_id = 0
            self.model_comm_group_rank = 0
            self.model_comm_num_groups = 1

            self.ens_comm_group = None
            self.ens_comm_group_id = 0
            self.ens_comm_group_rank = 0
            self.ens_comm_num_groups = 1

        else:
            self.legacy = True

            self.model_comm_group = None
            self.model_comm_group_id = (
                int(os.environ.get("SLURM_PROCID", "0"))
                // hardware_config["num_gpus_per_model"]
            )
            self.model_comm_group_rank = (
                int(os.environ.get("SLURM_PROCID", "0"))
                % hardware_config["num_gpus_per_model"]
            )
            self.model_comm_num_groups = math.ceil(
                hardware_config["num_gpus_per_node"]
                * hardware_config["num_nodes"]
                / hardware_config["num_gpus_per_model"],
            )

            self.ens_comm_group = None
            try:
                self.ens_comm_num_groups = int(hardware_config["members_in_parallel"])
            except KeyError:
                self.ens_comm_num_groups = 1
            self.ens_comm_group_id = (
                int(os.environ.get("SLURM_PROCID", "0")) // self.ens_comm_num_groups
            )
            self.ens_comm_group_rank = (
                int(os.environ.get("SLURM_PROCID", "0")) % self.ens_comm_num_groups
            )

    def set_model_comm_group(
        self,
        model_comm_group: ProcessGroup,
        model_comm_group_id: int,
        model_comm_group_rank: int,
        model_comm_num_groups: int,
        model_comm_group_size: int,
    ) -> None:
        self.model_comm_group = model_comm_group
        if not self.legacy:
            self.model_comm_group_id = model_comm_group_id
            self.model_comm_group_rank = model_comm_group_rank
            self.model_comm_num_groups = model_comm_num_groups
            self.model_comm_group_size = model_comm_group_size

    def set_ens_comm_group(
        self,
        ens_comm_group: ProcessGroup,
        ens_comm_group_id: int,
        ens_comm_group_rank: int,
        ens_comm_num_groups: int,
        member_id: int,
        ens_comm_group_size: int,
    ) -> None:
        self.ens_comm_group = ens_comm_group
        if not self.legacy:
            self.ens_comm_group_id = ens_comm_group_id
            self.ens_comm_group_rank = ens_comm_group_rank
            self.ens_comm_num_groups = ens_comm_num_groups
            self.ens_comm_group_size = ens_comm_group_size
            self.member_id = member_id

    def set_reader_groups(
        self,
        reader_groups: list[ProcessGroup],
        reader_group_id: int,
        reader_group_rank: int,
        reader_group_size: int,
    ) -> None:
        self.reader_groups = reader_groups
        self.reader_group_id = reader_group_id
        self.reader_group_rank = reader_group_rank
        self.reader_group_size = reader_group_size

    def fcstep(self, forecast_step: int) -> int:
        """The forecast step passed to the model: 0 for all steps if fcstep_const."""
        return 0 if self.fcstep_const else forecast_step

    def allgather_batch(self, batch: tuple) -> tuple:
        """
        Allgather the batch-shards across the reader group.
        """
        return batch  # Not implemented properly, https://github.com/metno/bris-inference/issues/123

    def _update_batch_info(self, time: np.datetime64) -> None:
        """Count the forecasts initialised at ``time`` seen so far, to number the ensemble members run in sequence."""
        self.batch_info[time] = self.batch_info.get(time, 0) + 1

    @abstractmethod
    def forecast(
        self, batch: dict[str, torch.Tensor], time: np.datetime64
    ) -> ForecastOutputs:
        """
        The forecast of one batch, one lead time at a time (a generator): a lead time that has
        been yielded can then be written and released before the next one is computed.

        Args:
            batch (dict): Input states per dataset, shape (batch, time, ensemble, points, variables).
            time (np.datetime64): Time of the last input state (the start of the forecast).
        Yields:
            (valid time, {dataset name: output}) per lead time, in order; each output of shape
            (batch, points, variables) as InputBuilder.output.
        """

    @torch.inference_mode
    def predict_step(self, batch: tuple, batch_idx: int) -> dict:
        """
        Perform a prediction step: run ``forecast`` on the batch and build its prediction dict.

        With ``leadtimes_per_write`` the forecast is cut into blocks of that many lead times.
        Each block is handed to the writer as soon as the forecast has moved past it
        (``write_block``); the last block is returned, and written by Lightning like a whole
        forecast.

        Args:
            batch (tuple): (input states per dataset, time stamps) from the dataloader.
            batch_idx (int): Index of the batch.
        Returns:
            dict: The predictions (of the last block), times, group rank and ensemble member, as
                the writer expects.
        """
        batch = self.allgather_batch(batch)
        batch, time_stamp = batch
        time = np.datetime64(time_stamp[0])

        block: list = []
        start = 0
        for output in self.forecast(batch, time):
            if len(block) == self.leadtimes_per_write:
                # Not the last block, since a lead time follows it
                self.write_block(self._prediction(block, start, last=False))
                start += len(block)
                block = []
            block.append(output)
        return self._prediction(block, start)

    def write_block(self, prediction: dict) -> None:
        """
        Hand a block of a forecast to the writer while the forecast is running.

        Args:
            prediction (dict): As ``predict_step`` returns it.
        """
        writers = [c for c in self.trainer.callbacks if isinstance(c, CustomWriter)]
        if not writers:
            # The block would be lost
            raise RuntimeError(
                "leadtimes_per_write needs a CustomWriter among the callbacks of the "
                "trainer, to take the blocks of a forecast while it is running"
            )
        for writer in writers:
            writer.write(prediction)

    def _prediction(self, outputs: list, start: int = 0, last: bool = True) -> dict:
        """
        A block of consecutive lead times of a forecast, as the writer expects it.

        Args:
            outputs (list): The (valid time, {dataset name: output}) of the lead times in the
                block, see ``forecast``.
            start (int): Index of the first of them in the lead times of the forecast.
            last (bool): Whether the forecast ends with this block.
        """
        times = [time for time, _ in outputs]
        dataset_names = list(outputs[0][1].keys())
        pred = {
            ds: torch.stack([output[ds] for _, output in outputs], dim=1)
            .to(torch.float32)
            .numpy()
            for ds in dataset_names
        }
        if start == 0:
            # A new forecast
            self._init_time = times[0]
            self._update_batch_info(self._init_time)
        return {
            "pred": pred,
            "times": times,
            "start": start,
            "last": last,
            "group_rank": self.model_comm_group_rank,
            "ensemble_member": self.member_id
            + self.num_members_in_parallel * (self.batch_info[self._init_time] - 1),
        }
