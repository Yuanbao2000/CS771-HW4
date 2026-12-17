import os
import random

import numpy as np

import torch
import torchvision

from .transforms import Compose, ConvertAnnotations, RandomHorizontalFlip, ToTensor


def trivial_batch_collator(batch):
    """
    A batch collator that allows us to bypass auto batching
    """
    return tuple(zip(*batch))


def worker_init_reset_seed(worker_id):
    """
    Reset random seed for each worker
    """
    seed = torch.initial_seed() % 2**31
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


class VOCDetection(torchvision.datasets.CocoDetection):
    """
    A simple dataset wrapper to load VOC data
    """

    def __init__(self, img_folder, ann_file, transforms):
        super().__init__(img_folder, ann_file)
        self._transforms = transforms

    def get_cls_names(self):
        cls_names = (
            "aeroplane",
            "bicycle",
            "bird",
            "boat",
            "bottle",
            "bus",
            "car",
            "cat",
            "chair",
            "cow",
            "diningtable",
            "dog",
            "horse",
            "motorbike",
            "person",
            "pottedplant",
            "sheep",
            "sofa",
            "train",
            "tvmonitor",
        )
        return cls_names

    def __getitem__(self, idx):
        img, target = super().__getitem__(idx)
        image_id = self.ids[idx]
        target = dict(image_id=image_id, annotations=target)
        if self._transforms is not None:
            img, target = self._transforms(img, target)
        return img, target


class COCO2017Detection(VOCDetection):
    """COCO categories are sparse IDs; map them to contiguous model labels."""

    def __init__(self, img_folder, ann_file, is_training):
        super().__init__(img_folder, ann_file, None)
        self.category_ids = sorted(self.coco.getCatIds())
        if len(self.category_ids) != 80:
            raise ValueError("COCO annotations must retain all 80 categories")
        self.category_id_to_label = {cat: index for index, cat in enumerate(self.category_ids)}
        steps = [ConvertAnnotations(self.category_id_to_label)]
        if is_training:
            steps.append(RandomHorizontalFlip())
        self._transforms = Compose(steps + [ToTensor()])

    def get_cls_names(self):
        return tuple(self.coco.cats[cat]["name"] for cat in self.category_ids)

    def model_label_to_category_id(self, label):
        return self.category_ids[label - 1]


def build_dataset(name, split, img_folder, json_folder):
    """
    Create VOC dataset with default transforms for training / inference.
    New datasets can be linked here.
    """
    if name == "VOC2007":
        assert split in ["trainval", "test"]
        is_training = split == "trainval"
    elif name == "COCO2017":
        if split not in ("train2017", "val2017"):
            raise ValueError("Unsupported COCO split: " + split)
        return COCO2017Detection(os.path.join(img_folder, split),
                                 os.path.join(json_folder, split + ".json"),
                                 split == "train2017")
    else:
        print("Unsupported dataset")
        return None

    if is_training:
        transforms = Compose([ConvertAnnotations(), RandomHorizontalFlip(), ToTensor()])
    else:
        transforms = Compose([ConvertAnnotations(), ToTensor()])

    if name == "VOC2007":
        dataset = VOCDetection(
            img_folder, os.path.join(json_folder, split + ".json"), transforms
        )
    return dataset


def build_dataloader(dataset, is_training, batch_size, num_workers):
    """
    Create a dataloder for VOC dataset
    """
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=trivial_batch_collator,
        worker_init_fn=(worker_init_reset_seed if is_training else None),
        shuffle=is_training,
        drop_last=is_training,
        persistent_workers=(num_workers > 0),
    )
    return loader
