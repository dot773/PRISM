"""Small, dependency-free controls shared by the training entry points."""

import re


RUN_TAG_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def add_training_control_arguments(parser):
    """Add checkpoint and run-tag controls."""
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="./checkpoints",
        help="directory for training checkpoints",
    )
    parser.add_argument(
        "--run_tag",
        type=str,
        default=None,
        help="validated deterministic checkpoint/run identifier",
    )
    return parser


def rank_seed(base_seed, rank):
    return int(base_seed) + int(rank)


def resolve_run_tag(requested, fallback):
    value = fallback if requested is None else requested
    if not isinstance(value, str) or RUN_TAG_PATTERN.fullmatch(value) is None:
        raise ValueError(f"invalid run tag: {value!r}")
    return value
