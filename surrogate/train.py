import argparse
import csv
import faulthandler
from time import perf_counter
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.loggers.csv_logs import ExperimentWriter
from lightning.pytorch.plugins.environments import LightningEnvironment, TorchElasticEnvironment
from surrogate.data import FIELD_SPECS, Normalization, LocalChunkDataModule
from surrogate.evaluation import write_report
from surrogate.model import SurrogateModel


class TrainingProgress(L.Callback):
    def on_train_start(self, trainer, pl_module):
        faulthandler.cancel_dump_traceback_later()
        self.started = perf_counter()
        self.first_batch = None

    def on_train_epoch_start(self, trainer, pl_module):
        self.started = perf_counter()
        self.first_batch = None
        print(f'Training epoch {trainer.current_epoch + 1}: {trainer.num_training_batches} batches', flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        completed, total = batch_idx + 1, trainer.num_training_batches
        if self.first_batch is None:
            self.first_batch = batch_idx
        processed = completed - self.first_batch
        if processed == 1 or completed % 100 == 0 or completed == total:
            seconds = (perf_counter() - self.started) / processed
            print(f'Epoch {trainer.current_epoch + 1} | batch {completed}/{total} | '
                  f'{seconds:.2f} s/batch | training ETA {(total - completed) * seconds / 60:.1f} min', flush=True)


class ResumeLearningRate(L.Callback):
    def __init__(self, learning_rate):
        self.learning_rate = learning_rate

    def on_train_start(self, trainer, pl_module):
        for optimizer in trainer.optimizers:
            for group in optimizer.param_groups:
                group['lr'] = self.learning_rate
        pl_module.hparams.learning_rate = self.learning_rate
        print(f'Resumed optimizer learning rate: {self.learning_rate:g}', flush=True)


class LateLearningRate(L.Callback):
    def __init__(self, learning_rate=1e-4):
        self.learning_rate = learning_rate

    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.current_epoch < 750:
            return
        changed = False
        for optimizer in trainer.optimizers:
            for group in optimizer.param_groups:
                if group['lr'] != self.learning_rate:
                    group['lr'] = self.learning_rate
                    changed = True
        if changed:
            pl_module.hparams.learning_rate = self.learning_rate
            print(f'Epoch {trainer.current_epoch + 1}: optimizer learning rate set to {self.learning_rate:g}', flush=True)


class PlateauLearningRate(L.Callback):
    def __init__(self, initial_learning_rate=None, stop_learning_rate=None, start_epoch=0):
        self.initial_learning_rate = initial_learning_rate
        self.stop_learning_rate = stop_learning_rate
        self.start_epoch = start_epoch
        self.stopped_at_floor = False
        self.scheduler = None
        self.saved_state = None

    def state_dict(self):
        return {'scheduler': self.scheduler.state_dict() if self.scheduler else self.saved_state,
                'stopped_at_floor': self.stopped_at_floor,
                'stop_learning_rate': self.stop_learning_rate}

    def load_state_dict(self, state_dict):
        self.saved_state = state_dict['scheduler']
        self.stopped_at_floor = state_dict.get('stopped_at_floor', False)

    def on_train_start(self, trainer, pl_module):
        optimizer = trainer.optimizers[0]
        if self.saved_state is None and self.initial_learning_rate is not None:
            for group in optimizer.param_groups:
                group['lr'] = self.initial_learning_rate
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.9, patience=9, min_lr=1e-5)
        if self.saved_state is not None:
            self.scheduler.load_state_dict(self.saved_state)
        if self.stop_learning_rate is not None:
            self.scheduler.min_lrs = [self.stop_learning_rate] * len(optimizer.param_groups)
        print(f'Plateau scheduler: starting optimizer learning rate {optimizer.param_groups[0]["lr"]:g}', flush=True)

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        optimizer = trainer.optimizers[0]
        before = optimizer.param_groups[0]['lr']
        loss = trainer.callback_metrics['val_loss']
        if trainer.current_epoch + 1 <= self.start_epoch:
            print(f'Epoch {trainer.current_epoch + 1}: val_loss={float(loss):.8g}, '
                  f'learning_rate={before:g}, fixed through epoch {self.start_epoch}', flush=True)
            return
        at_floor = (self.stop_learning_rate is not None and
                    all(group['lr'] <= self.stop_learning_rate for group in optimizer.param_groups))
        previous_best = self.scheduler.best
        previous_bad = self.scheduler.num_bad_epochs
        self.scheduler.step(loss)
        after = optimizer.param_groups[0]['lr']
        print(f'Epoch {trainer.current_epoch + 1}: val_loss={float(loss):.8g}, '
              f'learning_rate={after:g}, plateau_bad_validations={self.scheduler.num_bad_epochs}', flush=True)
        if after != before:
            print(f'Validation plateau: learning rate {before:g} -> {after:g}', flush=True)
        if (at_floor and previous_bad >= self.scheduler.patience and
                self.scheduler.num_bad_epochs == 0 and self.scheduler.best == previous_best):
            self.stopped_at_floor = True
            trainer.should_stop = True
            print(f'Stopping: validation plateau at learning-rate floor {after:g}', flush=True)


class LatestValidationCheckpoint(L.Callback):
    def __init__(self, run_dir):
        self.path = Path(run_dir) / 'last.ckpt'
        self.validated = False

    def on_validation_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self.validated = True

    def on_train_epoch_end(self, trainer, pl_module):
        if self.validated:
            self.validated = False
            trainer.save_checkpoint(str(self.path))
            print(f'Epoch {trainer.current_epoch + 1}: saved latest validated checkpoint', flush=True)


def requeue_resume_path(resume, run_dir, config):
    if int(os.environ.get('SLURM_RESTART_COUNT', '0')) == 0:
        return resume
    if run_dir is None:
        raise ValueError('Requeued training requires --run-dir.')

    run_dir = run_dir.resolve()
    candidates = []
    paths = list(run_dir.glob('hpc_ckpt_*.ckpt'))
    if resume is not None:
        paths.append(resume)
    elif (run_dir / 'last.ckpt').is_file():
        paths.append(run_dir / 'last.ckpt')
    for path in paths:
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        callback_dirs = [Path(state['dirpath']).resolve()
                         for key, state in checkpoint.get('callbacks', {}).items()
                         if key.startswith('ModelCheckpoint') and state.get('dirpath')]
        if checkpoint['hyper_parameters']['data_config'] == config and run_dir in callback_dirs:
            candidates.append((checkpoint['global_step'], checkpoint['epoch'], path))
    if not candidates:
        raise RuntimeError(f'No matching checkpoint for requeued run {run_dir}.')

    latest = max(candidates)
    print(f'Resuming requeued job from checkpoint: {latest[2]}', flush=True)
    return latest[2]


class AppendWriter(ExperimentWriter):
    def _check_log_dir_exists(self):
        path = Path(self.metrics_file_path)
        if path.exists():
            with path.open(newline='') as stream:
                self.metrics_keys = next(csv.reader(stream))


class ResumeCSVLogger(CSVLogger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._experiment = AppendWriter(self.log_dir)


SIX_WELLS = [("PrdCe", [63, 63]), ("CENTER", [31, 31]), ("MON01", [21, 21]),
             ("MON02", [46, 21]), ("MON03", [21, 46]), ("MON04", [46, 46])]


class BestModelReport(L.Callback):
    def __init__(self, run_dir, every=50, fixed_case=1490, first_cases=10):
        self.run_dir = Path(run_dir)
        self.every, self.fixed_case, self.first_cases = every, fixed_case, first_cases
        self.last_best_path = ''

    def state_dict(self):
        return {'last_best_path': self.last_best_path}

    def load_state_dict(self, state_dict):
        self.last_best_path = state_dict['last_best_path']

    def on_train_epoch_end(self, trainer, pl_module):
        completed = trainer.current_epoch + 1
        if completed % self.every or not trainer.is_global_zero:
            return
        path = trainer.checkpoint_callback.best_model_path
        if not path or path == self.last_best_path:
            return
        folder = self.run_dir / 'progress' / f'epoch_{completed:04d}'
        devices = [pl_module.device.index] if pl_module.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            best = type(pl_module).load_from_checkpoint(path, map_location='cpu').to(pl_module.device).eval()
            with trainer.precision_plugin.forward_context():
                write_report(best, trainer.datamodule, folder, self.fixed_case, self.first_cases)
        self.last_best_path = path


def resolve_loss(target, loss_type):
    if loss_type != "auto":
        return loss_type
    return "gridwise_mae" if target == "temperature_C" else "mse"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--target", choices=FIELD_SPECS, default="tracer_mgkg")
    parser.add_argument("--run-name")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4, help="Number of complete CASES per optimizer step")
    parser.add_argument("--no-connectivity-bias", action="store_true", help="Ablation: remove encoder pairwise relation bias")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--fusion-layers", type=int, default=1)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--local-gnn-layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--exchange-rounds", type=int, default=4)
    parser.add_argument("--exchange-width", type=int, default=32)
    parser.add_argument("--decoder-layers", type=int, default=4)
    parser.add_argument("--decoder-type", choices=["spatial"], default="spatial")
    parser.add_argument("--gradient-loss-weight", type=float, default=0.25)
    parser.add_argument("--temporal-loss-weight", type=float, default=0.25,
                        help="Time-gradient matching weight for the selected target (default: 0.25)")
    parser.add_argument("--loss", choices=["auto", "mse", "gridwise_mae", "tracer_front", "tracer_mse", "field_mse"], default="auto",
                        help="auto: tracer_front for tracer, gridwise MAE for temperature, MSE for pressure; "
                             "tracer_mse: normalized MSE + spatial/temporal differences + six-well MSE, softplus output; "
                             "field_mse: the same loss for any target with linear output (used for temperature)")
    parser.add_argument("--temporal-width", type=int, default=32, help="Features per grid cell in the time module")
    parser.add_argument("--temporal-heads", type=int, default=4)
    parser.add_argument("--temporal-layers", type=int, default=2, help="Number of latent temporal attention blocks; 0 disables temporal mixing")
    parser.add_argument("--well-loss-weight", type=float, default=0.1, help="Tracer producer/monitor concentration loss; 0 disables it")
    parser.add_argument("--tracer-scale", type=float, default=0.01)
    parser.add_argument("--tracer-active-threshold", type=float, default=0.01)
    parser.add_argument("--tracer-log-weight", type=float, default=0.25)
    parser.add_argument("--multipeak-repeats", type=int, default=5, help="Total visits per multi-peak training case; 1 disables repetition")
    parser.add_argument("--peak-prominence", type=float, default=0.001)
    parser.add_argument("--peak-relative-prominence", type=float, default=0.05)
    parser.add_argument("--validate-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--accelerator", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--devices", type=int, default=1, help="GPUs on one node; >1 uses DDP (batch size is per GPU)")
    parser.add_argument("--precision", choices=["32-true"], default="32-true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-learning-rate", type=float, help="Override LR after restoring the optimizer")
    parser.add_argument("--plateau", action="store_true", help="Reduce LR when validation loss plateaus")
    parser.add_argument("--stop-learning-rate", type=float,
                        help="Stop only when validation plateaus again at this LR floor")
    parser.add_argument("--plateau-start-epoch", type=int, default=0,
                        help="Keep LR fixed through this epoch, then start plateau monitoring")
    parser.add_argument("--time-step-days", type=int, default=15)
    parser.add_argument("--report-every", type=int, default=50)
    parser.add_argument("--report-cases", type=int, default=10)
    parser.add_argument("--eval-case", type=int, default=1490, help="HDF5 case row for field and producer plots")
    parser.add_argument("--spatial-time-layers", type=int, default=2,
                        help="Number of alternating spatial attention blocks")
    parser.add_argument("--spatial-patch-size", type=int, default=4,
                        help="Patch size for time-conditioned spatial attention")
    args = parser.parse_args()
    faulthandler.dump_traceback_later(1200)
    print(f"Process start: LOCAL_RANK={os.environ.get('LOCAL_RANK', '-')} pid={os.getpid()}", flush=True)
    import matplotlib
    matplotlib.use("Agg")
    model_class = SurrogateModel
    loss = args.loss
    if loss == "auto" and args.target == "tracer_mgkg":
        loss = "tracer_front"
    loss_type = resolve_loss(args.target, loss)
    temporal_weight = args.temporal_loss_weight
    well_loss_weight = args.well_loss_weight if (args.target == "tracer_mgkg" or loss_type == "field_mse") else 0.
    L.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = LocalChunkDataModule(
        args.data, args.cache_dir, args.batch_size, args.num_workers, args.seed,
        target=args.target, multipeak_repeats=args.multipeak_repeats,
        peak_prominence=args.peak_prominence, peak_relative_prominence=args.peak_relative_prominence, time_step_days=args.time_step_days)
    data.setup("fit")
    if loss_type in ("tracer_mse", "field_mse"):
        data.well_loss_names = [name for name, _ in SIX_WELLS]
        data.well_loss_cells = [cell for _, cell in SIX_WELLS]
    config = dict(
        coordinate_encoding="raw_normalized_xy_t_with_raw_xy_decoder_query",
        query_well_distance_features=False, matrix_well_distance_features=False,
        spatial_input_width=2, temporal_input_width=1,
        geometry_key=data.geometry_key, well_coordinates=data.well_coordinates,
        seed=args.seed, data=str(args.data.resolve()), target=args.target, time_key=data.time_key,
        times_days=data.times_days.tolist(), times_per_case=len(data.times_days), batch_size=args.batch_size,
        time_sampling="all_selected_times", feature_schema="edfm_cell_v2",
        time_step_days=args.time_step_days, source_time_indices=data.source_time_indices.tolist(),
        multipeak_reference="original_saved_producer_times",
        architecture="sequence_dual_chunk_xyt_matrix4_chunk128_pool128_transpose_raw_xy_decoder",
        baseline="sequence_dual_chunk_xyt",
        parent_initialization="chunk_mlp_7_128_128_learned_pool_128_then_parent_linear_128_128",
        parent_encoder_layers=args.layers, parent_pair_bias_used=not args.no_connectivity_bias,
        parent_pair_source="chunk_endpoints_and_chunk_intersection_edges",
        matrix_input="local_and_global_raw_xy_logk_logvolume",
        global_matrix_input_width=4,
        fracture_input_width=0, local_chunk_input_width=7, global_chunk_input_width=7,
        local_chunk_input="endpoints4_log_permeability_log_aperture_log_volume",
        global_chunk_input="endpoints4_log_permeability_log_aperture_log_volume",
        matrix_permeability_m2=5e-15, fracture_permeability_m2=1e-8, aperture_m=0.002,
        property_source="fixed_simulator_defaults_current_hdf5_has_no_varying_k_or_aperture",
        coordinate_range="matrix_and_chunk_inputs_0to1_global_patch_positions_minus1to1",
        geometry_fusion="four_round_persistent_local_global_mutual_updates",
        local_operator="edge_node_message_passing", local_gnn_layers=args.local_gnn_layers,
        local_graph_edges="matrix_faces_matrix_chunk_along_fracture_and_intersections",
        local_edge_input_width=11,
        local_edge_types=["matrix_matrix", "matrix_chunk", "along_fracture", "intersection"],
        local_degree_feature="none_mean_message_aggregation",
        local_edge_geometry="reference_aperture_0.002m_current_dataset",
        local_chunk_state="persistent_with_global_parent_residual",
        local_parent_context="global_parent_added_once_after_each_round_without_subtraction",
        local_parent_pool="each_round_project_32_to_128_then_learned_softmax_per_parent",
        final_parent_pool="project_32_to_128_then_learned_softmax_per_parent",
        chunk_geometry_key=data.chunk_geometry_key,
        local_edge_state="raw_input_first_graph_layer_then_persistent_across_all_rounds",
        global_state="persistent_patch128_parent128",
        global_position_type="per_round_patch_position_and_type",
        time_connection_exchange="disabled",
        time_exchange_layers=0,
        time_memory="final_merged_patch_and_fracture_tokens",
        spatial_time_layers=args.spatial_time_layers, spatial_patch_size=args.spatial_patch_size,
        spatial_time_definition="learned_conv_pool_128d_patch_self_attention_transpose_conv",
        spatial_time_placement="temporal_spatial_temporal_spatial",
        spatial_time_heads=args.temporal_heads, spatial_time_dropout=args.dropout,
        fusion_layers=args.fusion_layers, patch_size=args.patch_size,
        width=args.width, heads=args.heads, layers=args.layers, dropout=args.dropout,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        decoder_type=args.decoder_type,
        spatial_decoder_query="raw_xy_0to1_then_mlp_2_128_128",
        spatial_decoder_query_width=2,
        spatial_decoder_memory="final_merged_patch_and_parent_tokens",
        spatial_decoder_pair_bias=False,
        connectivity_bias=not args.no_connectivity_bias, temporal_layers=args.temporal_layers,
        exchange_rounds=args.exchange_rounds, exchange_width=args.exchange_width,
        temporal_width=args.temporal_width, temporal_heads=args.temporal_heads,
        decoder_layers=args.decoder_layers,
        temporal_mask="key_time_le_query_time", prediction_context="all_selected_times",
        loss_type=loss_type, loss_definition="frost_current_loss_all_selected_times_v2",
        gradient_loss_weight=args.gradient_loss_weight, temporal_loss_weight=temporal_weight,
        temporal_difference="log_concentration_increment" if loss_type == "tracer_front" else "normalized_field_per_day",
        **(dict(data_term="normalized_field_mse", temporal_term="normalized_field_rate_mae_per_day",
                spatial_term="normalized_field_difference_mae") if loss_type in ("tracer_mse", "field_mse") else {}),
        temporal_pairs="consecutive_saved_indices", spatial_gradient="normalized_field",
    )
    if args.target == "tracer_mgkg":
        config.update(
            multipeak_repeats=args.multipeak_repeats, case_sampling="every_case_once_multipeak_repeated",
            peak_prominence=args.peak_prominence, peak_relative_prominence=args.peak_relative_prominence,
            well_loss_weight=well_loss_weight,
            well_loss_definition="normalized_concentration_mse" if loss_type == "tracer_mse" else "normalized_concentration_mae",
            well_loss_cells=data.well_loss_cells, well_loss_names=data.well_loss_names,
            output_transform="std_softplus" if loss_type in ("tracer_front", "tracer_mse") else "linear",
        )
        if loss_type != "tracer_mse":
            config.update(tracer_scale=args.tracer_scale, tracer_active_threshold=args.tracer_active_threshold,
                          tracer_log_weight=args.tracer_log_weight)
    if args.target != "tracer_mgkg" and loss_type == "field_mse":
        config.update(multipeak_repeats=args.multipeak_repeats, well_loss_weight=well_loss_weight,
                      well_loss_definition="normalized_field_mse",
                      well_loss_cells=data.well_loss_cells, well_loss_names=data.well_loss_names,
                      diagnostic_well_cells=data.well_loss_cells, diagnostic_well_names=data.well_loss_names,
                      output_transform="linear")
    elif args.target != "tracer_mgkg":
        config.update(diagnostic_well_cells=data.report_well_cells,
                      diagnostic_well_names=data.report_well_names, well_loss_weight=0.)
    args.resume = requeue_resume_path(args.resume, args.run_dir, config)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint["hyper_parameters"]["data_config"] != config:
            raise ValueError("Resume configuration differs: use the saved architecture, data, loss and sampling settings.")
        del checkpoint
        model = model_class.load_from_checkpoint(args.resume, map_location="cpu")
        data.set_normalization(Normalization(model.target_mean.item(), model.target_std.item()))
        print("Resuming saved model/loss/optimizer; --resume-learning-rate can override LR.", flush=True)
    else:
        model = model_class(
            local_gnn_layers=args.local_gnn_layers,
            spatial_time_layers=args.spatial_time_layers, spatial_patch_size=args.spatial_patch_size,
            fusion_layers=args.fusion_layers, patch_size=args.patch_size,
            exchange_rounds=args.exchange_rounds, exchange_width=args.exchange_width,
            temporal_layers=args.temporal_layers, temporal_width=args.temporal_width, temporal_heads=args.temporal_heads,
            target_mean=data.normalization.mean, target_std=data.normalization.std,
            field_size=data.field_size, width=args.width, layers=args.layers,
            heads=args.heads, decoder_layers=args.decoder_layers,
            decoder_type=args.decoder_type,
            dropout=args.dropout,
            connectivity_bias=not args.no_connectivity_bias,
            **data.well_coordinates,
            learning_rate=args.learning_rate, weight_decay=args.weight_decay,
            gradient_loss_weight=args.gradient_loss_weight, data_config=config,
            target=args.target, loss_type=loss_type, temporal_loss_weight=temporal_weight,
            tracer_scale=args.tracer_scale, tracer_active_threshold=args.tracer_active_threshold,
            tracer_log_weight=args.tracer_log_weight,
            well_loss_weight=well_loss_weight,
            well_loss_cells=(data.well_loss_cells if args.target == "tracer_mgkg" or loss_type == "field_mse"
                             else data.report_well_cells))

    if args.resume_learning_rate is not None and not args.plateau:
        model.hparams.learning_rate = args.resume_learning_rate

    logger = (ResumeCSVLogger(str(args.run_dir), name="", version="") if args.run_dir
              else ResumeCSVLogger(str(args.output_dir), name=args.run_name or f"sequence_dual_chunk_xyt_{args.target}"))
    run_dir = Path(logger.log_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and ((run_dir / "metrics.csv").exists() or (run_dir / "last.ckpt").exists()
                            or any(run_dir.glob("hpc_ckpt_*.ckpt"))):
        raise FileExistsError("Run directory contains training results; use a new directory or resume its checkpoint.")
    metadata = dict(**config, precision=args.precision, tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                    tf32_cudnn=torch.backends.cudnn.allow_tf32, torch_version=str(torch.__version__), model_name=model.model_name, geometry_cache=str(args.cache_dir), field_size=data.field_size, normalization=data.normalization.as_dict(),
                    split_case_indices=data.split_case_indices,
                    validation_times="all_selected", reference_times_days=data.reference_days.tolist(),
                    report_well_names=data.report_well_names, report_well_cells=data.report_well_cells,
                    training_dataset_device="cpu", num_workers=data.num_workers,
                    evaluation_case_row=args.eval_case, model_settings=dict(model.hparams),
                    learning_rate_schedule=(f"ReduceLROnPlateau: val_loss, factor=0.9, reduce after 10 bad validations, min_lr={args.stop_learning_rate or 1e-5:g}"
                                            if args.plateau else
                                            f"{args.resume_learning_rate:g} from resume" if args.resume_learning_rate is not None
                                            else "1e-4 from epoch 751"),
                    resume_learning_rate=args.resume_learning_rate,
                    stop_learning_rate=args.stop_learning_rate,
                    plateau_start_epoch=args.plateau_start_epoch,
                    stopping_rule="validation_plateau_at_lr_floor" if args.stop_learning_rate is not None else "max_epochs",
                    multipeak_case_indices=data.multipeak_cases,
                    producer_peak_counts=data.peak_counts.tolist(),
                    training_draws_per_epoch=len(data.epoch_indices))
    metadata.update(devices=args.devices, effective_batch_size=args.batch_size * args.devices)
    checkpoint = ModelCheckpoint(dirpath=run_dir, filename="model-{epoch:04d}-{val_loss:.6f}",
                                 monitor="val_loss", mode="min", save_top_k=1, save_last=False, save_on_train_epoch_end=False)
    callbacks = [checkpoint, TrainingProgress(),
                 BestModelReport(run_dir, args.report_every, args.eval_case, args.report_cases)]
    if args.plateau:
        callbacks.append(PlateauLearningRate(args.resume_learning_rate, args.stop_learning_rate,
                                           args.plateau_start_epoch))
    else:
        late_learning_rate = args.resume_learning_rate if args.resume_learning_rate is not None else 1e-4
        callbacks.append(LateLearningRate(late_learning_rate))
        if args.resume_learning_rate is not None:
            callbacks.append(ResumeLearningRate(args.resume_learning_rate))
    callbacks.append(LatestValidationCheckpoint(run_dir))
    interval = min(args.validate_every, args.epochs) if args.epochs > 0 else args.validate_every
    trainer = L.Trainer(max_epochs=args.epochs, accelerator=args.accelerator, devices=args.devices,
                        strategy="ddp" if args.devices > 1 else "auto",
                        plugins=([TorchElasticEnvironment() if TorchElasticEnvironment.detect() else LightningEnvironment()]
                                 if args.devices > 1 else None),
                        default_root_dir=str(run_dir),
                        precision=args.precision, check_val_every_n_epoch=interval,
                        logger=logger, callbacks=callbacks, gradient_clip_val=1., log_every_n_steps=10,
                        enable_progress_bar=False)
    if trainer.is_global_zero:
        (run_dir / "data_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Training: every case uses all {len(data.times_days)} saved times; "
          f"draws/epoch: {len(data.epoch_indices)}; steps/epoch: {len(data.train_dataloader())}", flush=True)
    print(f"Model: {model.model_name}; temporal layers: {model.hparams.temporal_layers}; loss: {model.hparams.loss_type}; "
          f"temporal loss weight: {model.hparams.temporal_loss_weight:g}", flush=True)
    print(f"Time-conditioned spatial blocks: {model.hparams.spatial_time_layers}; "
          f"patch size: {model.hparams.spatial_patch_size}; "
          f"tokens/time: {(data.field_size // model.hparams.spatial_patch_size) ** 2}", flush=True)
    trainer.fit(model, datamodule=data, ckpt_path=args.resume)
    logger.save()
    if not trainer.is_global_zero:
        return
    selected = checkpoint.best_model_path or checkpoint.last_model_path
    best = model_class.load_from_checkpoint(selected, map_location="cpu").to(model.device).eval()
    with trainer.precision_plugin.forward_context():
        write_report(best, data, run_dir / "final_evaluation", args.eval_case,
                     args.report_cases, full_validation=True)
    print(f"Run directory: {run_dir}\nSelected checkpoint: {selected}", flush=True)


if __name__ == "__main__":
    main()
