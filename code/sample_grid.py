# python imports
import argparse
import os
import time
import glob
from pprint import pprint

# torch imports
import torch
import torch.backends.cudnn as cudnn

# for visualization
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

# our code
from libs import (
    build_dataset,
    load_config,
    build_model,
)


################################################################################
def main(args):
    """Time the sampler of a trained model and draw a labeled class grid."""

    """1. load config (same as eval.py)"""
    # sanity check
    if os.path.isfile(args.config):
        cfg = load_config(args.config)
    else:
        raise ValueError("Config file does not exist.")

    sample_batch_size = cfg["test_cfg"]["sample_batch_size"]
    if type(sample_batch_size) is not int or sample_batch_size <= 0:
        raise ValueError("test_cfg.sample_batch_size must be a positive integer")

    if ".pth.tar" in args.ckpt:
        assert os.path.isfile(args.ckpt), "CKPT file does not exist!"
        ckpt_file = args.ckpt
    else:
        assert os.path.isdir(args.ckpt), "CKPT file folder does not exist!"
        if args.epoch >= 0:
            ckpt_file = os.path.join(
                args.ckpt, "epoch_{:03d}.pth.tar".format(args.epoch)
            )
        else:
            ckpt_file_list = sorted(glob.glob(os.path.join(args.ckpt, "*.pth.tar")))
            ckpt_file = ckpt_file_list[-1]
        assert os.path.exists(ckpt_file)

    # the experiment directory is the folder holding the checkpoint
    exp_folder = os.path.dirname(os.path.abspath(ckpt_file))

    """2. create model (same as eval.py)"""
    # dataset metadata only; no images are loaded for sampling
    test_dataset, num_classes, img_shape = build_dataset(
        cfg["dataset"]["name"],
        cfg["dataset"]["test_split"],
        cfg["dataset"]["data_folder"],
        use_vae=cfg["model"]["use_vae"],
    )
    cfg["model"]["num_classes"] = num_classes
    cfg["model"]["img_shape"] = img_shape
    # allow running on a machine without the device named in the config
    if args.device:
        cfg["devices"][0] = args.device
    pprint(cfg)

    # model
    model = build_model(
        cfg['model_type'], cfg['model']
    ).to(torch.device(cfg["devices"][0]))
    # set model to evaluation
    model.eval()
    # enable cudnn benchmark
    cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

    """3. load the EMA weights (same as eval.py)"""
    print("=> loading checkpoint '{}'".format(ckpt_file))
    # load ckpt
    checkpoint = torch.load(
        ckpt_file,
        map_location=cfg["devices"][0],
        weights_only=True
    )
    print("Loading model ...")
    # load the EMA version of the model
    model.load_state_dict(checkpoint["state_dict_ema"])
    del checkpoint

    device = torch.device(cfg["devices"][0])
    is_cuda = (device.type == "cuda")

    """4. report the sampling setup"""
    if is_cuda:
        device_name = torch.cuda.get_device_name(device)
    else:
        device_name = device.type
    num_eval_samples = cfg["test_cfg"]["num_eval_samples"]
    total_images = num_eval_samples * num_classes

    print("\nSampling setup")
    print("  device           : {:s} ({:s})".format(device_name, str(device)))
    print("  model            : {:s} + {:s}".format(
        cfg["model_type"], cfg["model"]["arch_type"]
    ))
    print("  timesteps        : {:d} ({:s} steps)".format(
        model.timesteps, "Euler" if cfg["model_type"] == "FM" else "denoising"
    ))
    print("  images per class : {:d}".format(num_eval_samples))
    print("  total images     : {:d}".format(total_images))
    print("  sample batch size: {:d}".format(sample_batch_size))

    # mirror the guidance settings eval.py passes to generate()
    gen_kwargs = {
        "cfg": cfg["test_cfg"]["cfg"],
        "cfg_scale": cfg["test_cfg"]["cfg_scale"],
        "cfg_start_t": cfg["test_cfg"]["cfg_start_t"],
    }
    sample_labels = torch.arange(0, num_classes, dtype=torch.long).to(device)

    """5. time the sampler (no FID, images are discarded)"""
    # warm-up so that lazy init / cudnn autotuning is not timed
    print("\nWarming up ...")
    with torch.no_grad():
        for labels_chunk in sample_labels.split(sample_batch_size):
            model.generate(labels_chunk, **gen_kwargs)
            break

    print("Timing {:d} images ...".format(total_images))
    if is_cuda:
        torch.cuda.synchronize(device)
    start = time.time()

    with torch.no_grad():
        for _ in tqdm(range(num_eval_samples)):
            for labels_chunk in sample_labels.split(sample_batch_size):
                # keep the images on device and drop them; only timing matters
                model.generate(labels_chunk, **gen_kwargs)

    if is_cuda:
        torch.cuda.synchronize(device)
    elapsed = time.time() - start

    print("\nSampling time")
    print("  total time       : {:.2f} s".format(elapsed))
    print("  images generated : {:d}".format(total_images))
    print("  time per image   : {:.4f} s".format(elapsed / total_images))

    """6. a fixed-seed grid: one row per class, args.num_grid_samples columns"""
    print("\nDrawing the sample grid ...")
    torch.manual_seed(args.seed)
    if is_cuda:
        torch.cuda.manual_seed_all(args.seed)

    num_cols = args.num_grid_samples
    rows = []
    with torch.no_grad():
        for cat_idx in range(num_classes):
            labels = torch.full(
                (num_cols,), cat_idx, dtype=torch.long, device=device
            )
            imgs = []
            for labels_chunk in labels.split(sample_batch_size):
                imgs.append(model.generate(labels_chunk, **gen_kwargs).cpu())
            rows.append(torch.cat(imgs, dim=0))

    fig, axes = plt.subplots(
        num_classes, num_cols,
        figsize=(num_cols, num_classes),
        squeeze=False,
    )
    for row_idx, row in enumerate(rows):
        for col_idx in range(num_cols):
            ax = axes[row_idx][col_idx]
            img = row[col_idx]
            if img.shape[0] == 1:
                ax.imshow(img[0].numpy(), cmap="gray", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(img.permute(1, 2, 0).numpy(), vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if col_idx == 0:
                # label every row with its class index
                ax.set_ylabel(
                    str(row_idx), rotation=0, fontsize=12,
                    labelpad=12, va="center", ha="right"
                )
    fig.suptitle(
        "{:s} + {:s} on {:s} ({:d} steps)".format(
            cfg["model_type"], cfg["model"]["arch_type"],
            cfg["dataset"]["name"], model.timesteps
        )
    )
    fig.subplots_adjust(top=0.95, wspace=0.05, hspace=0.05)

    out_file = os.path.join(
        exp_folder,
        "{:s}_grid.png".format(
            os.path.basename(ckpt_file).removesuffix(".pth.tar")
        )
    )
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved grid to {:s}".format(out_file))
    return out_file

################################################################################
if __name__ == "__main__":
    """Entry Point"""
    # the arg parser
    parser = argparse.ArgumentParser(
        description="Time sampling and draw a labeled class grid for DDPM/FM"
    )
    parser.add_argument("config", type=str, metavar="DIR", help="path to a config file")
    parser.add_argument("ckpt", type=str, metavar="DIR", help="path to a checkpoint")
    parser.add_argument("-e", "--epoch", type=int, default=-1, help="checkpoint epoch")
    parser.add_argument(
        "-d", "--device", type=str, default="",
        help="override the device in the config (e.g. cpu)"
    )
    parser.add_argument(
        "-n", "--num-grid-samples", type=int, default=10,
        help="samples per class in the grid (default: 10)"
    )
    parser.add_argument(
        "-s", "--seed", type=int, default=1234, help="seed for the grid samples"
    )
    args = parser.parse_args()
    main(args)
