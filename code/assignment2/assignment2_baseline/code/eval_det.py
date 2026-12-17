# python imports
import argparse
import os
import glob
import time
import json
from pprint import pprint

# torch imports
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.utils.data

# our code
from det_libs import load_config, build_dataset, build_dataloader, FCOS, evaluate


################################################################################
def main(args):
    """main function that handles inference"""

    """1. load config"""
    # sanity check
    if os.path.isfile(args.config):
        cfg = load_config(args.config)
    else:
        raise ValueError("Config file does not exist.")
    assert len(cfg["dataset"]["test"]) > 0, "Test set must be specified!"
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
            assert len(ckpt_file_list) > 0, "No CKPT file found in the folder!"
            ckpt_file = ckpt_file_list[-1]
        assert os.path.exists(ckpt_file)

    pprint(cfg)

    """2. create dataset / dataloader"""
    val_dataset = build_dataset(
        cfg["dataset"]["name"],
        cfg["dataset"]["test"],
        cfg["dataset"]["img_folder"],
        cfg["dataset"]["json_folder"],
    )
    val_loader = build_dataloader(val_dataset, False, **cfg["loader"])

    """3. create model"""
    # model
    cfg["model"]["backbone_pretrained"] = False
    model = FCOS(**cfg["model"]).to(torch.device(cfg["devices"][0]))
    # also disable cudnn benchmark, as the input size varies during inference
    cudnn.benchmark = False

    """4. load ckpt"""
    print("=> loading checkpoint '{}'".format(ckpt_file))
    # load ckpt
    checkpoint = torch.load(
        ckpt_file,
        map_location=cfg["devices"][0],
        weights_only=True
    )
    print("Loading model ...")
    model.load_state_dict(checkpoint["state_dict"])
    del checkpoint

    # set up evaluator
    gt_json_file = os.path.join(
        cfg["dataset"]["json_folder"], cfg["dataset"]["test"] + ".json"
    )
    output_file = os.path.join(os.path.split(ckpt_file)[0], "eval_results.json")

    """5. Test the model"""
    print("\nStart testing ...")
    start = time.time()
    metrics = evaluate(
        val_loader,
        model,
        output_file,
        gt_json_file,
        torch.device(cfg["devices"][0]),
        print_freq=args.print_freq,
        viz=args.viz
    )
    end = time.time()
    metrics["evaluation_total_seconds"] = end - start
    metrics["checkpoint"] = os.path.basename(ckpt_file)
    with open(os.path.splitext(output_file)[0] + "_metrics.json", "w") as stream:
        json.dump(metrics, stream, indent=2)
    print("All done! Total time: {:0.2f} sec".format(end - start))
    return


################################################################################
if __name__ == "__main__":
    """Entry Point"""
    # the arg parser
    parser = argparse.ArgumentParser(
        description="Evaluate a single-stage model for object detection"
    )
    parser.add_argument("config", type=str, metavar="DIR", help="path to a config file")
    parser.add_argument("ckpt", type=str, metavar="DIR", help="path to a checkpoint")
    parser.add_argument("-e", "--epoch", type=int, default=-1, help="zero-based checkpoint epoch")
    parser.add_argument(
        "-p",
        "--print-freq",
        default=10,
        type=int,
        help="print frequency (default: 10 iterations)",
    )
    parser.add_argument("-v", "--viz", action="store_true", help="visualize detection results")
    args = parser.parse_args()
    main(args)
