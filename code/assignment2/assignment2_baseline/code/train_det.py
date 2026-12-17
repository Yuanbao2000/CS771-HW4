# python imports
import argparse
import os
import time
import datetime
import json
import random
import platform
import numpy as np
import yaml
import torchvision
from pprint import pprint

# torch imports
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.utils.data

try:
    from torch.amp import GradScaler
except ImportError:
    from torch.cuda.amp import GradScaler

# for visualization
from torch.utils.tensorboard import SummaryWriter

# our code
from det_libs import (
    load_config,
    build_dataset,
    build_dataloader,
    FCOS,
    train_one_epoch,
    build_optimizer,
    build_scheduler,
    save_checkpoint,
)


################################################################################
def main(args):
    """main function that handles training"""

    """1. Load config / Setup folders"""
    # parse args
    args.start_epoch = 0
    if os.path.isfile(args.config):
        cfg = load_config(args.config)
    else:
        raise ValueError("Config file does not exist.")
    pprint(cfg)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # prep for output folder (based on time stamp)
    if not os.path.exists(cfg["output_folder"]):
        os.mkdir(cfg["output_folder"])
    cfg_filename = os.path.basename(args.config).replace(".yaml", "")
    suffix = args.output or datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    ckpt_folder = os.path.join(cfg['output_folder'],
                            os.path.splitext(os.path.basename(args.config))[0] + '_' + suffix)
    if not os.path.exists(ckpt_folder):
        os.mkdir(ckpt_folder)
    # tensorboard writer
    tb_writer = SummaryWriter(os.path.join(ckpt_folder, "logs"))

    """2. create dataset / dataloader"""
    train_dataset = build_dataset(
        cfg["dataset"]["name"],
        cfg["dataset"]["train"],
        cfg["dataset"]["img_folder"],
        cfg["dataset"]["json_folder"],
    )
    # data loaders
    train_loader = build_dataloader(train_dataset, True, **cfg["loader"])

    """3. create model, optimizer, and scheduler"""
    # model
    device = torch.device(cfg["devices"][0])
    model = FCOS(**cfg["model"]).to(device)
    # optimizer
    optimizer = build_optimizer(model, cfg["opt"])
    # schedule
    num_iters_per_epoch = len(train_loader)
    scheduler = build_scheduler(optimizer, cfg["opt"], num_iters_per_epoch)
    # mixed precision training
    scaler = None
    if cfg["dtype"] == "fp16" and device.type == "cuda":
        scaler = GradScaler()
        print("Using mixed precision training")
    # also disable cudnn benchmark, as the input size varies during training
    cudnn.benchmark = False

    """4. Resume from model / Misc"""
    # resume from a checkpoint?
    if args.resume:
        if os.path.isfile(args.resume):
            # load ckpt, reset epoch / best rmse
            checkpoint = torch.load(
                args.resume,
                map_location=cfg["devices"][0],
                weights_only=True
            )
            args.start_epoch = checkpoint["epoch"] + 1
            model.load_state_dict(checkpoint["state_dict"])
            model.loss_normalizer = checkpoint.get("loss_normalizer", 100)
            # also load the optimizer / scheduler if necessary
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            if scaler is not None and checkpoint.get("scaler"):
                scaler.load_state_dict(checkpoint["scaler"])
            print(
                "=> loaded checkpoint '{:s}' (epoch {:d}".format(
                    args.resume, checkpoint["epoch"]
                )
            )
            del checkpoint
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))
            return

    # save the current config
    with open(os.path.join(ckpt_folder, "config.txt"), "w") as fid:
        pprint(cfg, stream=fid)
        fid.flush()
    with open(os.path.join(ckpt_folder, "config.yaml"), "w") as fid:
        yaml.safe_dump(cfg, fid, sort_keys=False)
    with open(os.path.join(ckpt_folder, "environment.json"), "w") as fid:
        json.dump({
            "seed": args.seed, "python": platform.python_version(),
            "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "resume": args.resume,
        }, fid, indent=2)

    """5. training loop"""
    print("\nStart training ...")

    # start training
    training_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    max_epochs = cfg["opt"]["epochs"] + (cfg["opt"]["warmup_epochs"] if cfg["opt"]["warmup"] else 0)
    for epoch in range(args.start_epoch, max_epochs):
        # train for one epoch
        epoch_metrics = train_one_epoch(
            train_loader,
            model,
            optimizer,
            scheduler,
            epoch,
            torch.device(cfg["devices"][0]),
            scaler=scaler,
            tb_writer=tb_writer,
            print_freq=args.print_freq,
        )
        with open(os.path.join(ckpt_folder, "training_metrics.jsonl"), "a") as fid:
            fid.write(json.dumps(epoch_metrics) + "\n")

        # save ckpt once in a while
        if ((epoch + 1) == max_epochs) or (
            (args.ckpt_freq > 0) and ((epoch + 1) % args.ckpt_freq == 0)
        ):
            save_states = {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "scheduler": scheduler.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "loss_normalizer": float(model.loss_normalizer),
            }
            is_final = (epoch + 1) == max_epochs
            save_checkpoint(
                save_states,
                is_final,
                file_folder=ckpt_folder,
                file_name="epoch_{:03d}.pth.tar".format(epoch),
            )

    # wrap up
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    with open(os.path.join(ckpt_folder, "training_summary.json"), "w") as fid:
        json.dump({
            "training_seconds": time.perf_counter() - training_start,
            "start_epoch": args.start_epoch,
            "total_epochs": max_epochs,
            "seed": args.seed,
            "train_images": len(train_dataset),
            "iterations_per_epoch": num_iters_per_epoch,
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "timing_scope": "Training loop including epoch checkpoint saves; excludes model/dataset initialization and evaluation.",
        }, fid, indent=2)
    tb_writer.close()
    print("All done!")
    return


################################################################################
if __name__ == "__main__":
    """Entry Point"""
    # the arg parser
    parser = argparse.ArgumentParser(
        description="Train a single-stage model for object detection"
    )
    parser.add_argument("config", metavar="DIR", help="path to a config file")
    parser.add_argument(
        "-p",
        "--print-freq",
        default=10,
        type=int,
        help="print frequency (default: 10 iterations)",
    )
    parser.add_argument(
        "-c",
        "--ckpt-freq",
        default=1,
        type=int,
        help="checkpoint frequency (default: every 5 epochs)",
    )
    parser.add_argument(
        "--output", default="", type=str, help="name of exp folder (default: none)"
    )
    parser.add_argument(
        "--resume",
        default="",
        type=str,
        metavar="PATH",
        help="path to a checkpoint (default: none)",
    )
    parser.add_argument("--seed", default=771, type=int, help="random seed (default: 771)")
    args = parser.parse_args()
    main(args)
