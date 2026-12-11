import argparse
import os

from loguru import logger

from training_controls import add_training_control_arguments


class BaseOptions:
    def __init__(self):
        self.initialized = False
        self.parser = None

    def initialize(self, parser):
        parser.add_argument("--num_workers", type=int, default=5,
                            help="number of data-loader worker processes")
        parser.add_argument("--normalize", type=str, default="clip")
        parser.add_argument("--loadSize", type=int, default=256)
        parser.add_argument("--epochs", type=int, default=3,
                            help="source-training epochs; the last epoch is the released checkpoint")
        parser.add_argument("--ckpt_path", type=str, default=".pt")
        parser.add_argument("--dataset", type=str, default="genimage",
                            choices=["genimage", "ojha", "drct", "drct_full"],
                            help=("dataset to use: genimage (8 generators), "
                                  "ojha (8 UFD diffusion models), or DRCT; "
                                  "pass --include_supplemental for the final "
                                  "13+3+3=19 DRCT protocol"))
        parser.add_argument(
            "--gpu",
            type=str,
            default="0",
            help="gpu ids: e.g. 0  0,1,2, 0,2. use -1 for CPU",
        )

        parser.add_argument("--backbone", type=str, default="ViT-L/14", help="lora backbone")

        # clip_lora
        parser.add_argument("--lora_encoder", type=str, default="vision", help="lora encoder")
        parser.add_argument("--lora_position", type=str, default="half-up", help="lora position")
        parser.add_argument("--lora_alpha", type=float, default=0.5, help="lora alpha")
        parser.add_argument("--lora_r", type=int, default=4, help="lora r")
        parser.add_argument("--lora_params", type=str, default="qkv", help="lora params")
        parser.add_argument("--lora_dropout_rate", type=float, default=0.0, help="lora dropout rate")

        # text prompt params
        parser.add_argument("--prompt_share_len", type=int, default=3, help="prompt share len")
        parser.add_argument("--prompt_private_len", type=int, default=7, help="prompt private len")
        parser.add_argument("--prompt_class_len", type=int, default=10, help="prompt class len")
        parser.add_argument("--prompt_num", type=int, default=2, help="prompt repository number")
        parser.add_argument("--num_flows", type=int, default=10, help="num flows in prompt flow module")
        parser.add_argument("--sample_num", type=int, default=10, help="sample num in test")

        parser.add_argument("--batch_size", type=int, default=48,
                            help="source-training batch size per GPU")
        parser.add_argument("--accumulation_steps", type=int, default=2,
                            help="gradient-accumulation steps; the paper uses 48 x 4 GPUs x 2 = 384 images per update")
        parser.add_argument("--eval_batch_size", type=int, default=8,
                            help="test batch size B; the gate and TT-FA objective are batch-level (paper: 8)")
        parser.add_argument("--optim_type", type=str, default="Adam")
        parser.add_argument("--lr", type=float, default=4e-4,
                            help="source-training learning rate (constant)")

        parser.add_argument("--num_select_rate", type=float, default=0.5, help="num select rate for DCT_patches")
        parser.add_argument("--lambda_rec", type=float, default=0.5, help="lambda for reconstruction loss")
        parser.add_argument("--lambda_kl", type=float, default=0.001, help="lambda for KL divergence loss")
        parser.add_argument("--lambda_contra", type=float, default=0.5, help="lambda for contrastive loss")
        parser.add_argument("--lambda_ort", type=float, default=1.0, help="lambda for orthogonal loss")

        # Image size
        parser.add_argument("--image_size", type=int, default=224, help="input image size")

        # ============ TTA (Test-Time Flow Adaptation) ============
        parser.add_argument("--use_tta", action="store_true", help="enable test-time flow adaptation")
        parser.add_argument("--tta_steps", type=int, default=3, help="number of TTA optimization steps")
        parser.add_argument("--tta_lr", type=float, default=5e-7, help="learning rate for TTA")
        parser.add_argument("--num_views", type=int, default=4,
                            help="views per image V: the original and V-1 augmentations")
        parser.add_argument("--num_selected_views", type=int, default=2,
                            help="k most confident views per image used by the TT-FA objective")
        parser.add_argument("--lambda_marg", type=float, default=0.5,
                            help="weight of the marginal-entropy term in the TT-FA objective")
        parser.add_argument(
            "--confidence_threshold", type=float, default=0.65,
            help=("batch-confidence gate: adapt iff mean(max_prob) "
                  "< threshold. For normalized binary predictions, 0.5 is "
                  "a no-adaptation diagnostic; the paper default is 0.65")
        )
        parser.add_argument("--seed", type=int, default=1029, help="random seed for reproducibility")
        add_training_control_arguments(parser)
        parser.add_argument("--log_confidence_gate", action="store_true",
                            help="dump per-batch gate eligibility and actual adaptation telemetry to CSV under results/")
        parser.add_argument(
            "--adaptation_policy", type=str, default="gated",
            choices=["gated", "always"],
            help="TTA applicability policy",
        )
        parser.add_argument(
            "--log_adaptation", action="store_true",
            help="emit per-batch adaptation loss, RNG, timing, and memory telemetry",
        )
        parser.add_argument(
            "--emit_predictions", action="store_true",
            help="emit full-precision per-sample probabilities and stable sample ids",
        )
        parser.add_argument(
            "--results_dir", type=str, default="results",
            help="directory for metrics, manifests, predictions, and telemetry",
        )

        # ============ FAA (Frequency-Aware Artifact Attention) ============
        parser.add_argument("--use_faa", action="store_true", help="enable frequency-aware artifact attention")

        # ============ Robustness Perturbations (test-time only) ============
        parser.add_argument("--perturbation", type=str, default="none",
                            choices=["none", "jpeg", "blur"],
                            help="test-time perturbation applied before resizing and cropping")
        parser.add_argument("--perturb_param", type=str, default=None,
                            help="JPEG quality (95/90/75/50) or Gaussian-blur sigma (1/2/3/4)")

        # ============ DRCT-2M Benchmark (test-time only) ============
        parser.add_argument("--coco_val_root", type=str, default=None,
                            help="path to MSCOCO val2017 directory (real source for DRCT eval)")
        parser.add_argument("--drct_generators", type=str, default=None,
                            help="comma-separated subset of the resolved DRCT condition vocabulary")
        parser.add_argument(
            "--include_supplemental", action="store_true",
            help=("include the three supplemental DRCT inpainting conditions "
                  "in addition to the primary 16 conditions"),
        )
        parser.add_argument("--drct_max_per_set", type=int, default=None,
                            help="deprecated DRCT-only alias for --eval_max_per_set")
        parser.add_argument(
            "--drct_split_manifest", type=str, default=None,
            help="optional DRCT training split manifest",
        )
        parser.add_argument(
            "--genimage_split_manifest", type=str, default=None,
            help="optional GenImage train/validation split manifest",
        )
        parser.add_argument(
            "--eval_max_per_set", type=int, default=None,
            help="balanced even per-set cap for registered diagnostic evaluation",
        )
        parser.add_argument(
            "--eval_subset_seed", type=int, default=20260714,
            help="sample-selection seed independent of prediction/adaptation RNG",
        )

        self.initialized = True
        return parser

    def gather_options(self):
        if not self.initialized:
            self.parser = argparse.ArgumentParser(
                formatter_class=argparse.ArgumentDefaultsHelpFormatter
            )
            self.parser = self.initialize(self.parser)
        if self.parser is None:
            raise ValueError("Parser not initialized")
        opt, _ = self.parser.parse_known_args()
        return opt

    def print_options(self, opt):
        message = ""
        message += "----------------- Options ---------------\n"
        for k, v in sorted(vars(opt).items()):
            comment = ""
            default = self.parser.get_default(k)
            if v != default:
                comment = "\t[default: %s]" % str(default)
            message += "{:>25}: {:<30}{}\n".format(str(k), str(v), comment)
        message += "----------------- End -------------------"
        logger.info(message)

    def parse(self, print_options=True):
        os.makedirs("./results", exist_ok=True)
        os.makedirs("./checkpoints", exist_ok=True)

        opt = self.gather_options()
        self.opt = opt
        if print_options:
            self.print_options(opt)
        return self.opt
