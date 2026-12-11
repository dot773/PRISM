"""
Confidence-gated Test-Time Flow Adaptation (TT-FA), Sec. 3.3 of the paper.
==========================================================================
For each test batch:
1. When: compute the original-view posteriors and the batch confidence
   kappa = mean_i max_c p_i(c); adapt only if kappa < tau (strict).
2. What: update only Phi, i.e., the Private-flow amortization maps
   (amor_u/w/b weights and biases) and the learned states of the Shared,
   Real, and Fake flows (9 tensors). Everything else stays frozen.
3. How: for N_step Adam steps, form V views per image (the original and V-1
   fresh augmentations), keep the k most confident views per image, and
   minimize H_ind - lambda_m * H_marg on them.
4. Predict the original views with the adapted Phi, then restore Phi,
   its gradients, trainability flags, and flow caches (stateless).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from contextlib import contextmanager
from functools import wraps
import copy
import json
import random
import time
import numpy as np


_RNG_SEED_MODULUS = (2 ** 63) - 1


def _paired_batch_seeds(base_seed, batch_index):
    """Return deterministic prediction/adaptation seeds for one batch."""
    batch_index = int(batch_index)
    if batch_index < 0:
        raise ValueError("batch_index must be non-negative")
    base_seed = int(base_seed) % _RNG_SEED_MODULUS
    prediction_seed = (base_seed + 2 * batch_index) % _RNG_SEED_MODULUS
    adaptation_seed = (prediction_seed + 1) % _RNG_SEED_MODULUS
    return prediction_seed, adaptation_seed


@contextmanager
def _isolated_rng(seed):
    """Run with a deterministic seed without advancing caller RNG streams."""
    if seed is None:
        yield
        return

    seed = int(seed) % _RNG_SEED_MODULUS
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )

    try:
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        torch.manual_seed(seed)
        if cuda_states is not None:
            torch.cuda.manual_seed_all(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _cache_isolated_prediction(method):
    """Keep active class-flow caches inside one public prediction call."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        self._reset_flow_cache()
        try:
            return method(self, *args, **kwargs)
        finally:
            self._reset_flow_cache()
    return wrapped


class TestTimeFlowAdapter:
    """
    Performs test-time adaptation of normalizing flow parameters.
    """

    def __init__(self, model, args):
        self.model = model
        self.args = args

        self.tta_steps = getattr(args, 'tta_steps', 3)
        self.tta_lr = getattr(args, 'tta_lr', 5e-7)
        self.num_views = getattr(args, 'num_views', 4)
        self.num_selected_views = int(getattr(args, 'num_selected_views', 2))
        if not 1 <= self.num_selected_views <= self.num_views:
            raise ValueError('num_selected_views must lie in [1, num_views]')
        self.lambda_marg = float(getattr(args, 'lambda_marg', 0.5))
        # Confidence gate. For normalized binary probabilities,
        # c_bar = mean_i(max_c p_i(c)) is bounded by [0.5, 1.0]. The gate
        # opens when c_bar is strictly below the configured confidence
        # threshold. Values at or below 0.5 are valid no-op diagnostics.
        self.confidence_threshold = float(
            getattr(args, 'confidence_threshold', 0.65)
        )
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError(
                "batch confidence threshold must be within [0.0, 1.0]"
            )
        self.equivalent_uncertainty_threshold = (
            1.0 - self.confidence_threshold
        )
        self.adaptation_policy = getattr(args, 'adaptation_policy', 'gated')
        if self.adaptation_policy not in ('gated', 'always'):
            raise ValueError(
                "adaptation policy must be one of: gated, always"
            )

        self.augment = get_tta_augmentations(args.image_size)
        self.adaptable_params = self._get_adaptable_params()
        self.adaptable_param_names, self.num_adaptable_scalars = (
            self._describe_adaptable_params()
        )

        # === Optional gate telemetry ===
        # Keep gate eligibility separate from whether optimization really ran.
        # Read via adapter.gate_log after evaluation finishes.
        self.log_gate = (
            getattr(args, 'log_confidence_gate', False)
            or getattr(args, 'log_adaptation', False)
        )
        self.gate_log = []

    def _get_adaptable_params(self):
        """Select which parameters to adapt at test time."""
        params = []

        pfl_private = self.model.context_prompting.PFL_private
        params.extend([
            pfl_private.amor_u.weight,
            pfl_private.amor_u.bias,
            pfl_private.amor_w.weight,
            pfl_private.amor_w.bias,
            pfl_private.amor_b.weight,
            pfl_private.amor_b.bias,
        ])

        pfl_share = self.model.context_prompting.PFL_share
        params.append(pfl_share.state)

        pfl_real = self.model.context_prompting.PFL_real
        pfl_fake = self.model.context_prompting.PFL_fake
        params.append(pfl_real.state)
        params.append(pfl_fake.state)

        return params

    def _describe_adaptable_params(self):
        """Validate the selected tensors and return stable names and count."""
        named_parameters = list(self.model.named_parameters())
        name_by_id = {id(parameter): name for name, parameter in named_parameters}
        selected_ids = [id(parameter) for parameter in self.adaptable_params]

        if len(selected_ids) != len(set(selected_ids)):
            raise ValueError("adaptable parameter list contains duplicate tensors")

        missing = [
            parameter for parameter in self.adaptable_params
            if id(parameter) not in name_by_id
        ]
        if missing:
            raise ValueError(
                "every adaptable tensor must be a registered model parameter"
            )

        names = [name_by_id[parameter_id] for parameter_id in selected_ids]
        scalar_count = sum(parameter.numel() for parameter in self.adaptable_params)
        return names, scalar_count

    def _reset_flow_cache(self):
        """Reset cached flow outputs to allow re-computation."""
        self.model.context_prompting.zk_real = None
        self.model.context_prompting.zk_fake = None

    def _compute_entropy(self, outputs):
        """Compute prediction entropy as TTA loss."""
        probs = outputs.clamp(min=1e-8, max=1 - 1e-8)
        entropy = -(probs * probs.log()).sum(dim=1).mean()
        return entropy

    def _compute_marginal_entropy(self, outputs):
        """Compute marginal entropy to encourage prediction diversity."""
        mean_probs = outputs.mean(dim=0)
        mean_probs = mean_probs.clamp(min=1e-8, max=1 - 1e-8)
        marginal_entropy = -(mean_probs * mean_probs.log()).sum()
        return marginal_entropy

    def _should_adapt(self, images, labels):
        """Open when mean binary prediction confidence is below its threshold.

        Let c_bar be the mean per-sample maximum probability. The gate
        is open iff c_bar is strictly less than the configured confidence
        threshold. Equivalently, u_bar = 1 - c_bar must be strictly greater
        than 1 - confidence_threshold. A zero-step run never adapts even when
        the gate is open.
        """
        self._reset_flow_cache()
        with torch.no_grad():
            outputs, _ = self.model(images, labels, mode='test')
            # max prob across classes for each sample
            max_probs = outputs.max(dim=1).values  # (B,)
            avg_confidence = max_probs.mean().item()

        avg_uncertainty = 1.0 - avg_confidence
        threshold_gate_open = avg_confidence < self.confidence_threshold
        gate_open = (
            True if self.adaptation_policy == 'always'
            else threshold_gate_open
        )
        should_adapt = gate_open and self.tta_steps > 0

        if self.log_gate:
            self.gate_log.append({
                'avg_conf': avg_confidence,
                'avg_uncertainty': avg_uncertainty,
                'confidence_threshold': self.confidence_threshold,
                'equivalent_uncertainty_threshold':
                    self.equivalent_uncertainty_threshold,
                'gate_rule': 'avg_confidence < confidence_threshold',
                'adaptation_policy': self.adaptation_policy,
                'threshold_gate_open': bool(threshold_gate_open),
                'gate_open': bool(gate_open),
                'did_adapt': bool(should_adapt),
                'batch_size': int(images.shape[0]),
                # Per-sample confidences for offline analysis.
                'per_sample_conf': max_probs.detach().cpu().tolist(),
                # Labels are written to the log for offline analysis only;
                # the gate and the TT-FA objective never read them.
                'labels': labels.detach().cpu().tolist(),
            })

        return should_adapt, outputs

    def _generate_views_sequential(self, images):
        """Generate augmented views one at a time (memory efficient).

        Returns list of view tensors instead of concatenated tensor.
        """
        views = [images]
        for _ in range(self.num_views - 1):
            augmented = self.augment(images)
            views.append(augmented)
        return views

    def _select_confident_views(self, all_outputs, num_views, batch_size):
        """Select each sample's most confident rows from view-major outputs."""
        expected_rows = batch_size * num_views
        if all_outputs.ndim != 2 or all_outputs.shape != (expected_rows, 2):
            raise ValueError(
                "confident-view selection expected "
                f"{expected_rows} rows and 2 classes, got shape "
                f"{tuple(all_outputs.shape)}"
            )

        # `predict_with_adapt` concatenates one (B, 2) tensor per view, yielding
        # view-major order [v0s0, v0s1, ..., v1s0, v1s1, ...]. Restore the view
        # axis first, then transpose to the sample-major layout used by top-k.
        reshaped = all_outputs.reshape(num_views, batch_size, 2)
        reshaped = reshaped.permute(1, 0, 2).contiguous()
        confidence = reshaped.max(dim=2).values  # (B, num_views)

        _, top_indices = confidence.topk(self.num_selected_views, dim=1)

        selected = torch.gather(
            reshaped, 1,
            top_indices.unsqueeze(-1).expand(-1, -1, 2)
        )

        return selected.view(-1, 2)

    @_cache_isolated_prediction
    @torch.no_grad()
    def predict_no_adapt(self, images, labels, prediction_seed=None):
        """Standard prediction without adaptation (baseline)."""
        with _isolated_rng(prediction_seed):
            self._reset_flow_cache()
            outputs, _ = self.model(images, labels, mode='test')
            return outputs

    @_cache_isolated_prediction
    def predict_with_adapt(self, images, labels, prediction_seed=None,
                           adaptation_seed=None):
        """Prediction with test-time flow adaptation + confidence gate."""
        if (prediction_seed is None) != (adaptation_seed is None):
            raise ValueError(
                "prediction_seed and adaptation_seed must be provided together"
            )

        batch_size = images.shape[0]
        device = images.device

        # === Confidence Gate ===
        with _isolated_rng(prediction_seed):
            should_adapt, initial_outputs = self._should_adapt(images, labels)

        if self.log_gate:
            self.gate_log[-1]['prediction_seed'] = prediction_seed
            self.gate_log[-1]['adaptation_seed'] = adaptation_seed
            self.gate_log[-1]['step_losses'] = []
            self.gate_log[-1]['adaptation_seconds'] = 0.0
            self.gate_log[-1]['peak_cuda_memory_bytes'] = 0

        if not should_adapt:
            return initial_outputs

        telemetry_entry = self.gate_log[-1] if self.log_gate else None
        if images.is_cuda:
            torch.cuda.synchronize(images.device)
            torch.cuda.reset_peak_memory_stats(images.device)
        adaptation_start = time.perf_counter()
        step_losses = []

        # Snapshot every persistent parameter flag, plus values and gradients for
        # the selected tensors. Non-selected gradients are preserved in place by
        # freezing those tensors before the adaptation forward.
        model_params = list(self.model.parameters())
        adaptable_ids = {id(parameter) for parameter in self.adaptable_params}
        original_requires_grad = [
            parameter.requires_grad for parameter in model_params
        ]
        original_states = [
            parameter.detach().clone() for parameter in self.adaptable_params
        ]
        original_grads = [
            None if parameter.grad is None else parameter.grad.detach().clone()
            for parameter in self.adaptable_params
        ]

        try:
            # Only the predeclared tensors participate in the adaptation graph.
            for parameter in model_params:
                parameter.requires_grad_(id(parameter) in adaptable_ids)

            optimizer = torch.optim.Adam(self.adaptable_params, lr=self.tta_lr)

            # === Adaptation Loop ===
            # This stream is deliberately separate from paired prediction noise.
            with _isolated_rng(adaptation_seed):
                for step in range(self.tta_steps):
                    optimizer.zero_grad()
                    self._reset_flow_cache()

                    # Process views sequentially to save memory
                    views = self._generate_views_sequential(images)
                    view_outputs = []
                    for view in views:
                        dummy_labels = torch.zeros(
                            view.shape[0], dtype=torch.long, device=device
                        )
                        out, _ = self.model(view, dummy_labels, mode='test')
                        view_outputs.append(out)

                    all_outputs = torch.cat(view_outputs, dim=0)  # (B*Nv, 2)

                    # Select confident views
                    confident_outputs = self._select_confident_views(
                        all_outputs, self.num_views, batch_size
                    )

                    # Compute losses
                    entropy_loss = self._compute_entropy(confident_outputs)
                    marginal_ent = self._compute_marginal_entropy(confident_outputs)

                    # L_TT-FA = H_ind - lambda_m * H_marg (Eq. 4)
                    loss = entropy_loss - self.lambda_marg * marginal_ent

                    loss_value = float(loss.detach().cpu())
                    if not np.isfinite(loss_value):
                        raise RuntimeError(
                            f"non-finite adaptation loss at step {step}"
                        )
                    step_losses.append(loss_value)

                    loss.backward()
                    optimizer.step()

            # === Final Prediction with Adapted Flow ===
            # Restart the paired prediction stream so only adapted parameters,
            # not different flow samples, distinguish this output from baseline.
            with _isolated_rng(prediction_seed):
                self._reset_flow_cache()
                with torch.no_grad():
                    final_outputs, _ = self.model(images, labels, mode='test')

            return final_outputs
        finally:
            if images.is_cuda:
                torch.cuda.synchronize(images.device)
            if telemetry_entry is not None:
                telemetry_entry['step_losses'] = step_losses
                telemetry_entry['adaptation_seconds'] = float(
                    time.perf_counter() - adaptation_start
                )
                telemetry_entry['peak_cuda_memory_bytes'] = int(
                    torch.cuda.max_memory_allocated(images.device)
                    if images.is_cuda else 0
                )

            # A batch is ephemeral even if augmentation, forward, backward,
            # optimizer, or final prediction raises.
            with torch.no_grad():
                for parameter, original in zip(
                    self.adaptable_params, original_states
                ):
                    parameter.copy_(original)

            for parameter, original_grad in zip(
                self.adaptable_params, original_grads
            ):
                parameter.grad = (
                    None if original_grad is None else original_grad.clone()
                )

            for parameter, requires_grad in zip(
                model_params, original_requires_grad
            ):
                parameter.requires_grad_(requires_grad)

    def predict(self, images, labels, use_tta=True, prediction_seed=None,
                adaptation_seed=None):
        """Main prediction interface."""
        if use_tta:
            return self.predict_with_adapt(
                images, labels,
                prediction_seed=prediction_seed,
                adaptation_seed=adaptation_seed,
            )
        else:
            return self.predict_no_adapt(
                images, labels, prediction_seed=prediction_seed
            )


# ============================================================
# TTA Augmentations
# ============================================================
class TTAAugmentation(nn.Module):
    """Augmentation for TTA views."""

    def __init__(self, image_size=224):
        super().__init__()
        self.image_size = image_size
        self.transforms_list = [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]

    def forward(self, x):
        """Apply random augmentation to batch."""
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=x.device).view(1, 3, 1, 1)

        x_denorm = x * std + mean
        x_denorm = x_denorm.clamp(0, 1)

        augmented = []
        for i in range(x_denorm.shape[0]):
            img = transforms.ToPILImage()(x_denorm[i].cpu())
            for t in self.transforms_list:
                img = t(img)
            img_tensor = transforms.ToTensor()(img).to(x.device)
            augmented.append(img_tensor)

        augmented = torch.stack(augmented)
        augmented = (augmented - mean) / std
        return augmented


def get_tta_augmentations(image_size=224):
    return TTAAugmentation(image_size)


# ============================================================
# Validation with TTA
# ============================================================
def validate_with_tta(model, data_loader, device, args, gate_log_path=None,
                      adaptation_telemetry_path=None, use_tta=True):
    """Run validation through the shared adapter prediction path.

    Args:
        gate_log_path: if not None, dumps the confidence-gate log to this CSV
            after the loop finishes (one row per sample).
        use_tta: when False, use the adapter's no-adapt path while preserving the
            same per-batch cache-reset policy as the TTA arm.

    Returns: (accuracy, avg_precision, real_acc, fake_acc, y_true, y_pred)
    """
    from sklearn.metrics import average_precision_score, accuracy_score

    adapter = TestTimeFlowAdapter(model, args)

    y_true = []
    y_pred = []

    base_seed = getattr(args, 'seed', 1029)
    for batch_index, (img, label) in enumerate(data_loader):
        img = img.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)

        prediction_seed, adaptation_seed = _paired_batch_seeds(
            base_seed, batch_index
        )
        outputs = adapter.predict(
            img, label, use_tta=use_tta,
            prediction_seed=prediction_seed,
            adaptation_seed=adaptation_seed,
        )

        probs = outputs[:, 1].detach().cpu().tolist()
        y_pred.extend(probs)
        y_true.extend(label.cpu().tolist())

    # Dump confidence gate log (one row per sample) if requested
    if (use_tta and gate_log_path is not None
            and getattr(args, 'log_confidence_gate', False)):
        import csv as _csv
        import os as _os
        _os.makedirs(_os.path.dirname(gate_log_path) or '.', exist_ok=True)
        with open(gate_log_path, 'w', newline='') as _f:
            _w = _csv.writer(_f)
            _w.writerow(['batch_idx', 'sample_idx_in_batch',
                         'avg_conf_of_batch', 'avg_uncertainty_of_batch',
                         'confidence_threshold',
                         'equivalent_uncertainty_threshold',
                         'gate_rule', 'gate_open', 'did_adapt',
                         'prediction_seed', 'adaptation_seed',
                         'per_sample_conf', 'label'])
            for b_idx, entry in enumerate(adapter.gate_log):
                for s_idx, (conf, lab) in enumerate(zip(entry['per_sample_conf'],
                                                       entry['labels'])):
                    _w.writerow([b_idx, s_idx,
                                 f"{entry['avg_conf']:.6f}",
                                 f"{entry['avg_uncertainty']:.6f}",
                                 f"{entry['confidence_threshold']:.6f}",
                                 f"{entry['equivalent_uncertainty_threshold']:.6f}",
                                 entry['gate_rule'],
                                 int(entry['gate_open']),
                                 int(entry['did_adapt']),
                                 entry['prediction_seed'],
                                 entry['adaptation_seed'],
                                 f"{conf:.6f}",
                                 int(lab)])

    if (use_tta and adaptation_telemetry_path is not None
            and getattr(args, 'log_adaptation', False)):
        import os as _os
        _os.makedirs(
            _os.path.dirname(adaptation_telemetry_path) or '.', exist_ok=True
        )
        telemetry = {
            'schema_version': 'prism-adaptation-telemetry-v1',
            'adaptation_policy': adapter.adaptation_policy,
            'tta_steps': int(adapter.tta_steps),
            'tta_lr': float(adapter.tta_lr),
            'num_views': int(adapter.num_views),
            'num_selected_views': int(adapter.num_selected_views),
            'lambda_marg': float(adapter.lambda_marg),
            'confidence_threshold': float(adapter.confidence_threshold),
            'equivalent_uncertainty_threshold': float(
                adapter.equivalent_uncertainty_threshold
            ),
            'gate_rule': 'avg_confidence < confidence_threshold',
            'batches': adapter.gate_log,
        }
        with open(adaptation_telemetry_path, 'w') as telemetry_file:
            json.dump(
                telemetry, telemetry_file, indent=2, sort_keys=True,
                allow_nan=False,
            )
            telemetry_file.write('\n')

    # Handle empty dataset
    if len(y_true) == 0:
        raise ValueError("evaluation loader produced zero samples")

    y_pred_binary = [1 if p > 0.5 else 0 for p in y_pred]
    acc = accuracy_score(y_true, y_pred_binary)

    try:
        ap = average_precision_score(y_true, y_pred)
    except (ValueError, IndexError):
        ap = 0.0

    real_correct = sum(1 for t, p in zip(y_true, y_pred_binary) if t == 0 and p == 0)
    real_total = sum(1 for t in y_true if t == 0)
    fake_correct = sum(1 for t, p in zip(y_true, y_pred_binary) if t == 1 and p == 1)
    fake_total = sum(1 for t in y_true if t == 1)

    r_acc = real_correct / max(real_total, 1)
    f_acc = fake_correct / max(fake_total, 1)

    return acc, ap, r_acc, f_acc, y_true, y_pred
