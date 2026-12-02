import os
import time
from concurrent.futures import Future

from hydra.utils import instantiate

import bris.routes
from bris.data.datamodule import DataModule

from .checkpoint import Checkpoint
from .inference import Inference
from .utils import (
    LOGGER,
    create_config,
    get_dataset_config,
    get_run_window,
    parse_args,
    set_base_seed,
    set_dataset_dates,
    set_encoder_decoder_num_chunks,
    setup_logging,
)
from .writer import CustomWriter


def use_background_write(config, decoder_outputs: list, num_members: int) -> bool:
    """
    Whether the outputs are written from the writer's thread pool (True) or synchronously in the
    main thread (False). An explicit ``background_write`` in the config wins. The default is True,
    except for a single member with more than one output on a decoder: with one member the Netcdf
    output writes its file from the writer thread, as soon as the forecast is in its Zarr store
    (with more members the file is written at finalize), so two outputs on a decoder mean two
    threads inside netCDF4/HDF5 at the same time, which segfaults with the usual non-thread-safe
    HDF5 builds. Synchronous writing serializes them.
    """
    if "background_write" in config and config["background_write"] is not None:
        return bool(config["background_write"])
    multi_output_decoders = [
        d["decoder_name"] for d in decoder_outputs if len(d["outputs"]) > 1
    ]
    if num_members == 1 and multi_output_decoders:
        LOGGER.info(
            "background_write defaults to False: one member and several outputs on decoder(s) %s "
            "(the outputs are written synchronously; set background_write: True to override)",
            ", ".join(multi_output_decoders),
        )
        return False
    return True


def main(arg_list: list[str] | None = None):
    t0 = time.perf_counter()
    args = parse_args(arg_list)
    config = create_config(args["config"], args)

    setup_logging(config)

    models = list(config.checkpoints.keys())

    checkpoints = {
        model: Checkpoint(
            config.checkpoints[model].checkpoint_path,
            getattr(config.checkpoints[model], "switch_graph", None),
        )
        for model in models
    }

    set_encoder_decoder_num_chunks(getattr(config, "inference_num_chunks", 1))
    if "release_cache" not in config or not isinstance(config["release_cache"], bool):
        config["release_cache"] = False

    set_base_seed()

    window = get_run_window(config, checkpoints)

    num_members = config["hardware"].get("num_members", 1)

    # Distribute ensemble members across GPUs, run in sequence if not enough GPUs
    num_gpus = config["hardware"]["num_gpus_per_node"] * config["hardware"]["num_nodes"]
    num_gpus_per_model = config["hardware"].get("num_gpus_per_model", 1)
    num_gpus_per_ensemble = num_gpus_per_model * num_members

    if num_gpus_per_ensemble > num_gpus:
        assert num_gpus_per_ensemble % num_gpus == 0, (
            f"Number of gpus per ensemble ({num_gpus_per_ensemble}) needs to be divisible by num_gpus ({num_gpus}). "
            f"num_gpus_per_ensemble = num_gpus_per_model * num_members"
        )
        num_members_in_sequence = int(num_gpus_per_ensemble / num_gpus)
        num_members_in_parallel = int(num_gpus / num_gpus_per_model)
        num_gpus_per_ensemble = num_gpus
    else:
        num_members_in_sequence = 1
        num_members_in_parallel = num_members

    set_dataset_dates(config, window)
    # Get dataset config with backwards comapatibility for single dataset config setup
    config.datasets = get_dataset_config(config)

    datamodule = DataModule(
        config=config,
        checkpoint_object=window.checkpoint,
        timestep=window.timestep,
        frequency=config.frequency,
        num_members_in_sequence=num_members_in_sequence,
        multistep=window.multistep,
        rollout=window.rollout,
    )
    # Get outputs and required_variables of each decoder
    decoder_outputs = bris.routes.get(
        config["routing"],
        window.leadtimes,
        num_members,
        datamodule,
        checkpoints,
        config.workdir,
    )
    required_variables = bris.routes.get_required_variables_all_checkpoints(
        config["routing"], checkpoints
    )

    # List of background write processes (None: synchronous writes in the main thread)
    write_process_list: list[Future] | None = []
    if not use_background_write(config, decoder_outputs, num_members):
        write_process_list = None

    max_processes = os.cpu_count() - config["dataloader"].get("num_workers", 1) - 1
    LOGGER.debug(
        f"cpus available {os.cpu_count()}, max writer processes {max_processes}"
    )
    writer = CustomWriter(
        decoder_outputs,
        process_list=write_process_list,
        max_processes=max_processes,
    )

    model = instantiate(
        config.model,
        checkpoints=checkpoints,
        hardware_config=config.hardware,
        datamodule=datamodule,
        checkpoints_config=config.checkpoints,
        required_variables=required_variables,
        release_cache=config.release_cache,
        num_members_in_parallel=num_members_in_parallel,
        leadtimes_per_write=config.get("leadtimes_per_write"),
    )

    callbacks = [writer]

    inference = Inference(
        config=config,
        model=model,
        callbacks=callbacks,
        datamodule=datamodule,
        num_gpus_per_ensemble=num_gpus_per_ensemble,
    )
    inference.run()

    # Wait for all writer processes to finish
    if write_process_list is not None:
        while len(write_process_list) > 0:
            t2 = time.perf_counter()
            p = write_process_list.pop()
            p.result()
            LOGGER.debug(f"Waited {time.perf_counter() - t2:.1f}s for {p} to complete.")

    # Every rank's intermediates must be on disk before the main rank assembles the outputs
    # (no-op outside a distributed run).
    inference.trainer.strategy.barrier()

    # Finalize all outputs, so they can flush to disk if needed
    is_main_thread = ("SLURM_PROCID" not in os.environ) or (
        os.environ["SLURM_PROCID"] == "0"
    )
    if is_main_thread:
        LOGGER.debug("Starting finalizing all outputs.")
        t1 = time.perf_counter()
        for decoder_output in decoder_outputs:
            for output in decoder_output["outputs"]:
                output.finalize()
        LOGGER.debug(f"Finalized all outputs in {time.perf_counter() - t1:.1f}s.")
        LOGGER.info(f"Bris main completed in {time.perf_counter() - t0:.1f}s. 🤖")
    else:
        LOGGER.info(f"Bris instance completed in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
