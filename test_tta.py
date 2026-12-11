"""
test_tta.py - Evaluation of PRISM with optional TT-FA
=====================================================
Every main result of the paper uses: batch size B = 8, canonical condition
order without shuffling, seed 1029, tau = 0.65, V = 4 views, k = 2 selected
views, N_step = 3 Adam steps at lr 5e-7, lambda_m = 0.5. These are the
defaults in options.py. Target labels are used only to compute accuracy.

Usage:
    # FAA only (no adaptation) followed by the full PRISM (FAA + TT-FA):
    python test_tta.py --dataset genimage --ckpt_path checkpoints/model.pt \
        --use_faa --use_tta
"""

import os
import sys
import time
import csv
import json
import math
import random
import torch
import numpy as np
from datetime import datetime
from loguru import logger

from options import BaseOptions
from networks.model_engine import PRISM
from networks.tta import validate_with_tta
from networks.perturbations import perturbation_tag
from data_loading import (
    create_test_dataloaders,
    declared_sample_identity,
    ordered_sample_identity_hash,
    required_test_set_names,
    validate_test_loader_map,
)


def set_deterministic_seed(seed=1029):
    """Fix all random seeds for reproducible evaluation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _sample_identity_records(test_name, loader, y_true):
    """Return ordered stable ids and verify declared labels match evaluation."""
    samples = getattr(loader.dataset, 'samples', None)
    if samples is None or len(samples) != len(y_true):
        raise RuntimeError(
            f"{test_name} dataset does not expose one declared sample identity "
            "per evaluated item"
        )

    records = []
    for index, (sample, observed_label) in enumerate(zip(samples, y_true)):
        if not isinstance(sample, (tuple, list)) or len(sample) < 2:
            raise RuntimeError(
                f"invalid declared sample record at {test_name}[{index}]"
            )
        path, declared_label = sample[0], int(sample[1])
        observed_label = int(observed_label)
        if declared_label != observed_label:
            raise RuntimeError(
                f"declared/evaluated label mismatch at {test_name}[{index}]: "
                f"declared={declared_label}, evaluated={observed_label}"
            )
        records.append({
            'sample_index': index,
            'sample_id': declared_sample_identity(
                test_name, index, path, declared_label
            ),
            'label': declared_label,
        })
    return records


def test_epoch(model, dl_test, device, args, time_str, use_tta=False):
    """Evaluate one exact benchmark set and emit a recomputable manifest."""

    required_names = required_test_set_names(args)
    declared_sizes = validate_test_loader_map(dl_test, required_names)
    results = {}
    evaluated_sets = []
    mode_str = "tta" if use_tta else "baseline"
    perturb = perturbation_tag(
        getattr(args, 'perturbation', None),
        getattr(args, 'perturb_param', None),
    )
    results_dir = getattr(args, 'results_dir', None) or "results"
    os.makedirs(results_dir, exist_ok=True)
    artifact_stem = f"{args.dataset}_{mode_str}_{perturb}_{time_str}"
    prediction_rows = []

    if use_tta:
        logger.info("=" * 60)
        logger.info("Testing with Test-Time Flow Adaptation (TT-FA)")
        logger.info(f"  TTA steps: {args.tta_steps}, TTA lr: {args.tta_lr}")
        logger.info(
            f"  Views V: {args.num_views}, selected k: {args.num_selected_views}, "
            f"lambda_m: {args.lambda_marg}, batch size B: {args.eval_batch_size}"
        )
        logger.info(
            f"  Adaptation policy: "
            f"{getattr(args, 'adaptation_policy', 'gated')}"
        )
        logger.info(
            "  Batch confidence threshold "
            f"(--confidence_threshold): {args.confidence_threshold}"
        )
        logger.info(
            "  Gate rule: mean(max_class_probability) "
            f"< {args.confidence_threshold}"
        )
        logger.info("=" * 60)
    else:
        logger.info("=" * 60)
        logger.info("Testing WITHOUT TTA (Baseline)")
        logger.info("=" * 60)

    for test_name in required_names:
        loader = dl_test[test_name]
        # Reset loader-side/global state before each set. Model-side stochastic
        # prediction and adaptation streams are paired per batch by the evaluator.
        set_deterministic_seed(args.seed)

        # Defensive boundary reset. validate_with_tta also owns per-call cleanup.
        model.context_prompting.zk_real = None
        model.context_prompting.zk_fake = None

        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start_time = time.perf_counter()
        adaptation_telemetry_path = None

        if use_tta:
            # Optional confidence-gate logging — one CSV per test set,
            # named so the per-set distribution stays separable in the histogram.
            gate_log_path = None
            if getattr(args, 'log_confidence_gate', False):
                gate_log_path = os.path.join(
                    results_dir,
                    f"gate_{args.dataset}_{test_name}_{perturb}_{time_str}.csv",
                )
            if getattr(args, 'log_adaptation', False):
                adaptation_telemetry_path = os.path.join(
                    results_dir,
                    f"adaptation_{args.dataset}_{test_name}_{perturb}_"
                    f"{time_str}.json",
                )
            acc, ap, r_acc, f_acc, y_true, y_pred = validate_with_tta(
                model, loader, device, args, gate_log_path=gate_log_path,
                adaptation_telemetry_path=adaptation_telemetry_path,
                use_tta=True
            )
        else:
            acc, ap, r_acc, f_acc, y_true, y_pred = validate_with_tta(
                model, loader, device, args, use_tta=False
            )

        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start_time
        peak_cuda_memory_bytes = int(
            torch.cuda.max_memory_allocated(device)
            if device.type == 'cuda' else 0
        )
        declared_samples = declared_sizes[test_name]
        evaluated_samples = len(y_true)
        if len(y_pred) != evaluated_samples or evaluated_samples != declared_samples:
            raise RuntimeError(
                f"evaluated sample count mismatch for {test_name}: "
                f"declared={declared_samples}, labels={evaluated_samples}, "
                f"predictions={len(y_pred)}"
            )

        labels = {int(label) for label in y_true}
        if labels != {0, 1}:
            raise RuntimeError(
                f"{test_name} must contain both binary classes 0 and 1; "
                f"observed={sorted(labels)}"
            )

        metric_values = {
            'accuracy': float(acc),
            'average_precision': float(ap),
            'real_accuracy': float(r_acc),
            'fake_accuracy': float(f_acc),
        }
        non_finite = [
            name for name, value in metric_values.items()
            if not math.isfinite(value)
        ]
        if non_finite:
            raise RuntimeError(
                f"non-finite metrics for {test_name}: {non_finite}"
            )

        num_real = sum(int(label) == 0 for label in y_true)
        num_fake = sum(int(label) == 1 for label in y_true)
        fps = evaluated_samples / elapsed if elapsed > 0 else 0.0
        identity_records = _sample_identity_records(test_name, loader, y_true)
        sample_identity_sha256 = ordered_sample_identity_hash(
            record['sample_id'] for record in identity_records
        )
        if getattr(args, 'emit_predictions', False):
            prediction_rows.extend({
                'set_name': test_name,
                'sample_index': record['sample_index'],
                'sample_id': record['sample_id'],
                'label': record['label'],
                'prob_fake': float(probability),
                'prediction': int(float(probability) > 0.5),
            } for record, probability in zip(identity_records, y_pred))

        telemetry_file = None
        if adaptation_telemetry_path is not None:
            telemetry_file = os.path.basename(adaptation_telemetry_path)
            with open(adaptation_telemetry_path) as telemetry_handle:
                telemetry = json.load(telemetry_handle)
            batch_peaks = [
                int(batch['peak_cuda_memory_bytes'])
                for batch in telemetry.get('batches', [])
            ]
            if batch_peaks:
                peak_cuda_memory_bytes = max(
                    peak_cuda_memory_bytes, max(batch_peaks)
                )

        results[test_name] = {
            'acc': metric_values['accuracy'],
            'ap': metric_values['average_precision'],
            'r_acc': metric_values['real_accuracy'],
            'f_acc': metric_values['fake_accuracy'],
            'fps': float(fps),
            'num_samples': evaluated_samples,
            'num_real': num_real,
            'num_fake': num_fake,
        }
        evaluated_sets.append({
            'name': test_name,
            'declared_samples': declared_samples,
            'evaluated_samples': evaluated_samples,
            'num_batches': len(loader),
            'num_real': num_real,
            'num_fake': num_fake,
            'elapsed_seconds': float(elapsed),
            'peak_cuda_memory_bytes': peak_cuda_memory_bytes,
            'sample_identity_sha256': sample_identity_sha256,
            'adaptation_telemetry_file': telemetry_file,
            'metrics': metric_values,
        })

        logger.info(f"  [{test_name:>25s}] Acc: {acc:.4f} | AP: {ap:.4f} | "
                    f"R_Acc: {r_acc:.4f} | F_Acc: {f_acc:.4f} | "
                    f"FPS: {fps:.1f} | Time: {elapsed:.1f}s")

    mean_acc = sum(
        item['metrics']['accuracy'] for item in evaluated_sets
    ) / len(required_names)
    logger.info(
        f"\n  {f'Mean Accuracy (N={len(required_names)})':>25s}: "
        f"{mean_acc:.4f}"
    )
    logger.info("=" * 60)

    manifest = {
        'schema_version': 'prism-eval-manifest-v1',
        'dataset': args.dataset,
        'mode': mode_str,
        'perturbation': perturb,
        'seed': int(args.seed),
        'eval_batch_size': int(args.eval_batch_size),
        'adaptation_policy': (
            getattr(args, 'adaptation_policy', 'gated')
            if use_tta else 'never'
        ),
        'eval_max_per_set': getattr(args, 'eval_max_per_set', None),
        'eval_subset_seed': int(
            getattr(args, 'eval_subset_seed', 20260714)
        ),
        'required_sets': list(required_names),
        'evaluated_sets': evaluated_sets,
        'missing_sets': [],
        'unexpected_sets': [],
        'empty_sets': [],
        'skipped_sets': [],
        'mean': {
            'metric': 'macro_accuracy',
            'denominator': len(required_names),
            'value': float(mean_acc),
        },
    }
    recomputed_mean = sum(
        item['metrics']['accuracy'] for item in manifest['evaluated_sets']
    ) / manifest['mean']['denominator']
    if recomputed_mean != manifest['mean']['value']:
        raise RuntimeError(
            "manifest macro mean is not exactly recomputable from evaluated sets"
        )

    csv_path = os.path.join(results_dir, f"{artifact_stem}.csv")
    manifest_path = os.path.join(
        results_dir, f"{artifact_stem}.manifest.json"
    )
    predictions_path = None
    if getattr(args, 'emit_predictions', False):
        predictions_path = os.path.join(
            results_dir, f"{artifact_stem}.predictions.csv"
        )
        manifest['predictions_file'] = os.path.basename(predictions_path)
    else:
        manifest['predictions_file'] = None

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Dataset', 'Accuracy', 'AP', 'Real_Acc', 'Fake_Acc', 'FPS',
            'Num_Samples', 'Num_Real', 'Num_Fake',
        ])
        for name, r in results.items():
            writer.writerow([
                name, f"{r['acc']:.4f}", f"{r['ap']:.4f}",
                f"{r['r_acc']:.4f}", f"{r['f_acc']:.4f}",
                f"{r['fps']:.1f}", r['num_samples'], r['num_real'],
                r['num_fake'],
            ])
        writer.writerow([
            f"MEAN (N={len(required_names)})", f"{mean_acc:.4f}",
            '', '', '', '', '', '', '',
        ])

    if predictions_path is not None:
        with open(predictions_path, 'w', newline='') as prediction_file:
            writer = csv.DictWriter(prediction_file, fieldnames=[
                'set_name', 'sample_index', 'sample_id', 'label',
                'prob_fake', 'prediction',
            ])
            writer.writeheader()
            for row in prediction_rows:
                writer.writerow(row)

    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')

    logger.info(f"Results saved to: {csv_path}")
    logger.info(f"Evaluation manifest saved to: {manifest_path}")
    if predictions_path is not None:
        logger.info(f"Predictions saved to: {predictions_path}")
    return mean_acc


def main():
    args = BaseOptions().parse()
    time_str = datetime.now().strftime("%m%d_%H%M")

    # Fix seed globally
    set_deterministic_seed(args.seed)

    # Device
    if args.gpu and args.gpu != '-1':
        device = torch.device(f'cuda:{args.gpu.split(",")[0]}')
    else:
        device = torch.device('cpu')

    logger.info(f"Device: {device}")
    logger.info(f"Checkpoint: {args.ckpt_path}")
    logger.info(f"Sample num: {args.sample_num}, eval batch size: {args.eval_batch_size}")

    # Build model
    model = PRISM(args).to(device)

    # Load checkpoint
    if os.path.exists(args.ckpt_path):
        state_dict = torch.load(args.ckpt_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=True)
        logger.info(f"Loaded checkpoint from {args.ckpt_path}")
    else:
        logger.error(f"Checkpoint not found: {args.ckpt_path}")
        sys.exit(1)

    model.eval()

    # Build dataloaders (test only)
    dl_test = create_test_dataloaders(args)

    # Run evaluation
    logger.info(f"\nDataset: {args.dataset}")
    logger.info(f"Use TTA: {args.use_tta}")
    if args.perturbation and args.perturbation != 'none':
        logger.info(f"Perturbation: {args.perturbation}={args.perturb_param}")

    # Always run baseline first
    baseline_acc = test_epoch(model, dl_test, device, args, time_str, use_tta=False)

    # Then run with TTA if requested
    if args.use_tta:
        tta_acc = test_epoch(model, dl_test, device, args, time_str, use_tta=True)
        delta = tta_acc - baseline_acc
        logger.info(f"\n{'=' * 60}")
        logger.info(f"SUMMARY: Baseline={baseline_acc:.4f} → TTA={tta_acc:.4f} (Δ={delta:+.4f})")
        logger.info(f"{'=' * 60}")


if __name__ == "__main__":
    main()
