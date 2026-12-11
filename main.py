"""
main.py - Single-node source training for PRISM
===============================================
The paper configuration is the distributed run in ``main_ddp.py``
(4 GPUs x 48 images x 2 accumulation steps = 384 images per update).
On one GPU, ``scripts/train_genimage.sh`` reproduces the same update size
with 48 images x 8 accumulation steps. Adam with a constant learning rate of
4e-4 is used for three epochs; the last-epoch checkpoint is released.
Target data are never loaded during training.
"""

import os
import sys
import random
import datetime

from loguru import logger
import torch
from torch import nn
import numpy as np

from networks.model_engine import PRISM
from torch.utils.tensorboard import SummaryWriter
from options import BaseOptions
from data_loading import get_dataloaders
from validation import validate

torch.cuda.empty_cache()


def init_logger(console_log_level: str = "INFO") -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level=console_log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
        colorize=True,
    )
    logger.add(
        "logs/train_{time:YYYY-MM-DD}.log",
        rotation="10 MB",
        retention="30 days",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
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
    elif optim_type == 'SGD':
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    elif optim_type == 'AdamW':
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    raise ValueError(f"Invalid optimizer: {optim_type}")


def train(args):
    set_random_seed(args.seed)
    init_logger()
    os.makedirs("./logs", exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    time_str = datetime.datetime.now().strftime("%m%d_%H%M")
    writer = SummaryWriter(f'runs/PRISM_{args.dataset}_{time_str}')

    if not args.gpu or args.gpu == "-1":
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args.gpu.split(',')[0]}")

    model = PRISM(args).to(device)

    use_multi_gpu = torch.cuda.device_count() > 1 and ',' in (args.gpu or '')
    if use_multi_gpu:
        gpu_ids = [int(x) for x in args.gpu.split(',')]
        model = nn.DataParallel(model, device_ids=gpu_ids)
        logger.info(f"Using DataParallel on GPUs: {gpu_ids}")
    else:
        logger.info(f"Using single device: {device}")

    accumulation_steps = int(args.accumulation_steps)
    if accumulation_steps < 1:
        raise ValueError("--accumulation_steps must be >= 1")
    logger.info(
        f"Images per optimizer update: {args.batch_size * accumulation_steps}; "
        f"lr={args.lr} (constant), epochs={args.epochs}"
    )

    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    logger.info(f"{len(trainable)} trainable tensors")

    dl_train, dl_val = get_dataloaders(args)
    optimizer = get_optimizer(model, args.optim_type, args.lr)
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for i, (inputs, labels) in enumerate(dl_train):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()

            # Eq. (3): L_CE + l_rec L_rec + l_KL L_KL + l_con L_con + l_ort L_ort
            outputs, losses_dict = model(inputs, labels, mode='train')
            classification_loss = nn.CrossEntropyLoss()(outputs, labels.long())
            total_loss = (classification_loss
                          + args.lambda_rec * losses_dict['rec']
                          + args.lambda_kl * losses_dict['kl']
                          + args.lambda_contra * losses_dict['contrastive']
                          + args.lambda_ort * losses_dict['ort'])

            total_loss = total_loss / accumulation_steps
            total_loss.backward()
            if (i + 1) % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                writer.add_scalar('Loss/classification', classification_loss.item(), global_step)
                writer.add_scalar('Loss/rec', losses_dict['rec'].item(), global_step)
                writer.add_scalar('Loss/kl', losses_dict['kl'].item(), global_step)
                writer.add_scalar('Loss/contrastive', losses_dict['contrastive'].item(), global_step)
                writer.add_scalar('Loss/ort', losses_dict['ort'].item(), global_step)
                global_step += 1

            running_loss += total_loss.item() * inputs.size(0) * accumulation_steps

        train_loss = running_loss / len(dl_train.dataset)
        logger.info(f"Epoch [{epoch}] train_loss = {train_loss:.4f}")

        eval_model = model.module if hasattr(model, 'module') else model
        eval_model.eval()
        val_acc = validate(eval_model, dl_val, device)[0]
        logger.info(f"Epoch [{epoch}] source val_acc = {100 * val_acc:.2f}% (monitoring only)")

        ckpt_path = os.path.join(
            args.checkpoint_dir, f"{args.dataset}_PRISM_epoch{epoch}_{time_str}.pt"
        )
        torch.save(eval_model.state_dict(), ckpt_path)
        logger.info(f"Checkpoint saved: {ckpt_path}")

    # The last-epoch checkpoint is the released checkpoint.
    final_path = os.path.join(
        args.checkpoint_dir, f"{args.dataset}_PRISM_final_{time_str}.pt"
    )
    torch.save(eval_model.state_dict(), final_path)
    logger.info(f"Final (last-epoch) checkpoint saved: {final_path}")
    writer.close()


if __name__ == "__main__":
    train(BaseOptions().parse())
