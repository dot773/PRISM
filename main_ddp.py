"""
main_ddp.py - Distributed source training for PRISM (paper configuration)
=========================================================================
Paper configuration: 4 GPUs x 48 images per GPU x 2 accumulation steps
(384 images per update), Adam with a constant learning rate of 4e-4, three
epochs. The checkpoint of the last epoch is the released checkpoint. Target
data are never loaded during training.

Usage:
    torchrun --nproc_per_node=4 main_ddp.py --dataset genimage --use_faa
"""

import os
import sys
import random
import datetime
from datetime import timedelta

from loguru import logger
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import numpy as np

from networks.model_engine import PRISM
from torch.utils.tensorboard import SummaryWriter
from options import BaseOptions
from data_loading_original import build_training_datasets
from validation import validate
from training_controls import rank_seed, resolve_run_tag

torch.cuda.empty_cache()


# ============================================================
# DDP Utilities
# ============================================================
def setup_ddp():
    """Initialize the distributed process group."""
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_ddp():
    """Destroy distributed process group."""
    dist.destroy_process_group()


def is_main_process():
    """Check if this is the main (rank 0) process."""
    return not dist.is_initialized() or dist.get_rank() == 0


def get_world_size():
    """Get total number of processes."""
    if dist.is_initialized():
        return dist.get_world_size()
    return 1


def init_logger_ddp(console_log_level: str = "INFO"):
    """Initialize logger only on main process."""
    logger.remove()
    if is_main_process():
        logger.add(
            sys.stderr,
            level=console_log_level,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
            colorize=True,
        )
        logger.add(
            "logs/train_{time:YYYY-MM-DD}.log",
            rotation="50 MB",
            retention="30 days",
            level="DEBUG",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {message}",
        )


def set_random_seed(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_optimizer(model, optim_type, lr):
    params = filter(lambda p: p.requires_grad, model.parameters())
    if optim_type == 'Adam':
        return torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    elif optim_type == 'AdamW':
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    elif optim_type == 'SGD':
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Invalid optimizer: {optim_type}")


# ============================================================
# DDP DataLoaders (source data only)
# ============================================================
def get_ddp_dataloaders(args):
    """Build the DDP source-train loader and the rank-0 source-val loader."""

    train_ds, val_ds = build_training_datasets(args)

    train_sampler = DistributedSampler(train_ds, shuffle=True)
    dl_train = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    # Source validation is evaluated on rank 0 for monitoring only.
    dl_val = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    if is_main_process():
        logger.info(
            f"Source data: train_samples={len(train_ds)}, "
            f"validation_samples={len(val_ds)}"
        )

    return dl_train, dl_val, train_sampler


# ============================================================
# Main Training Loop
# ============================================================
def train():
    local_rank = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    world_size = get_world_size()

    configured_rank_seed = rank_seed(args.seed, dist.get_rank())
    set_random_seed(configured_rank_seed)
    init_logger_ddp()

    accumulation_steps = int(args.accumulation_steps)
    if accumulation_steps < 1:
        raise ValueError("--accumulation_steps must be >= 1")

    if is_main_process():
        time_str = resolve_run_tag(
            args.run_tag, datetime.datetime.now().strftime("%m%d_%H%M")
        )
        writer = SummaryWriter(f'runs/PRISM_{args.dataset}_{time_str}')
        logger.info(f"DDP Training: {world_size} GPUs")
        logger.info(f"Per-GPU batch size: {args.batch_size}")
        logger.info(
            "Images per optimizer update: "
            f"{args.batch_size * world_size * accumulation_steps}"
        )
        logger.info(
            "Training controls: "
            f"base_seed={args.seed}, run_tag={time_str}, "
            f"checkpoint_dir={args.checkpoint_dir}, "
            f"lr={args.lr} (constant), epochs={args.epochs}"
        )
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        os.makedirs("./logs", exist_ok=True)
    else:
        time_str = ""
        writer = None

    time_str_list = [time_str]
    dist.broadcast_object_list(time_str_list, src=0)
    time_str = time_str_list[0]

    model = PRISM(args).to(device)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    if is_main_process():
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        logger.info(f"Parameters: {trainable:,} trainable / {total:,} total")

    dl_train, dl_val, train_sampler = get_ddp_dataloaders(args)
    optimizer = get_optimizer(model, args.optim_type, args.lr)
    global_step = 0

    # ==================== Training Loop ====================
    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for i, (inputs, labels) in enumerate(dl_train):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()

            # Eq. (3): L_CE + l_rec L_rec + l_KL L_KL + l_con L_con + l_ort L_ort
            outputs, losses_dict = model(inputs, labels, mode='train')
            classification_loss = nn.CrossEntropyLoss()(outputs, labels.long())
            total_loss = (
                classification_loss
                + args.lambda_rec * losses_dict['rec']
                + args.lambda_kl * losses_dict['kl']
                + args.lambda_contra * losses_dict['contrastive']
                + args.lambda_ort * losses_dict['ort']
            )

            total_loss = total_loss / accumulation_steps
            total_loss.backward()

            if (i + 1) % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if is_main_process() and writer is not None:
                    writer.add_scalar('Loss/total', total_loss.item() * accumulation_steps, global_step)
                    writer.add_scalar('Loss/cls', classification_loss.item(), global_step)
                    writer.add_scalar('Loss/rec', losses_dict['rec'].item(), global_step)
                    writer.add_scalar('Loss/kl', losses_dict['kl'].item(), global_step)
                    writer.add_scalar('Loss/contrastive', losses_dict['contrastive'].item(), global_step)
                    writer.add_scalar('Loss/ort', losses_dict['ort'].item(), global_step)

                global_step += 1

            running_loss += total_loss.item() * inputs.size(0) * accumulation_steps

            if is_main_process() and (i + 1) % 500 == 0:
                logger.info(f"  Epoch {epoch} | Step {i+1}/{len(dl_train)} | "
                            f"Loss: {total_loss.item() * accumulation_steps:.4f}")

        # ==================== Source validation + save ====================
        if is_main_process():
            train_loss = running_loss / len(dl_train.dataset)
            logger.info(f"Epoch [{epoch}] train_loss = {train_loss:.4f}")

            eval_model = model.module
            eval_model.eval()
            val_acc = validate(eval_model, dl_val, device)[0]
            logger.info(f"Epoch [{epoch}] source val_acc = {val_acc*100:.2f}% (monitoring only)")

            ckpt_path = os.path.join(
                args.checkpoint_dir,
                f"{args.dataset}_PRISM_epoch{epoch}_{time_str}.pt",
            )
            torch.save(model.module.state_dict(), ckpt_path)
            logger.info(f"Epoch checkpoint saved: {ckpt_path}")

        dist.barrier()

    # The last-epoch checkpoint is the released checkpoint.
    if is_main_process():
        final_path = os.path.join(
            args.checkpoint_dir, f"{args.dataset}_PRISM_final_{time_str}.pt"
        )
        torch.save(model.module.state_dict(), final_path)
        logger.info(f"Final (last-epoch) checkpoint saved: {final_path}")
        if writer is not None:
            writer.close()
    cleanup_ddp()


# ============================================================
if __name__ == "__main__":
    args = BaseOptions().parse(print_options=False)
    train()
