import math
import torch
import torchvision

from torchvision.models import resnet
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelP6P7
from torchvision.ops.boxes import batched_nms

import torch
from torch import nn
from torch.nn import functional as F

# point generator
from .point_generator import PointGenerator

# input / output transforms
from .transforms import GeneralizedRCNNTransform

# loss functions
from .losses import sigmoid_focal_loss, giou_loss


class FCOSClassificationHead(nn.Module):
    """
    A classification head for FCOS with convolutions and group norms

    Args:
        in_channels (int): number of channels of the input feature.
        num_classes (int): number of classes to be predicted
        num_convs (Optional[int]): number of conv layer. Default: 2.
        prior_probability (Optional[float]): probability of prior. Default: 0.01.
    """

    def __init__(self, in_channels, num_classes, num_convs=3, prior_probability=0.01):
        super().__init__()
        self.num_classes = num_classes

        conv = []
        for _ in range(num_convs):
            conv.append(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
            )
            conv.append(nn.GroupNorm(16, in_channels))
            conv.append(nn.ReLU())
        self.conv = nn.Sequential(*conv)

        # A separate background category is not needed, as later we will consider
        # C binary classfication problems here (using sigmoid focal loss)
        self.cls_logits = nn.Conv2d(
            in_channels, num_classes, kernel_size=3, stride=1, padding=1
        )
        torch.nn.init.normal_(self.cls_logits.weight, std=0.01)
        # see Sec 3.3 in "Focal Loss for Dense Object Detection'
        torch.nn.init.constant_(
            self.cls_logits.bias, -math.log((1 - prior_probability) / prior_probability)
        )

    def forward(self, x):
        """
        The head will be applied to all levels of the feature pyramid, and predict 
        a single logit for each location on every feature location.

        Without pertumation, the results will be a list of tensors in increasing
        depth order, i.e., output[0] will be the feature map with highest resolution
        and output[-1] will the featuer map with lowest resolution. The list length is
        equal to the number of pyramid levels. Each tensor in the list will be
        of size N x C x H x W, storing the classification logits (scores).

        """
        outputs = tuple()
        for feats in x:
            out = self.conv(feats)
            out = self.cls_logits(out)
            outputs += (out, )
        return outputs


class FCOSRegressionHead(nn.Module):
    """
    A regression head for FCOS with convolutions and group norms.
    This head predicts
    (a) the distances from each location (assuming foreground) to a box
    (b) a center-ness score

    Args:
        in_channels (int): number of channels of the input feature.
        num_convs (Optional[int]): number of conv layer. Default: 2.
    """

    def __init__(self, in_channels, num_convs=3):
        super().__init__()
        conv = []
        for _ in range(num_convs):
            conv.append(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
            )
            conv.append(nn.GroupNorm(16, in_channels))
            conv.append(nn.ReLU())
        self.conv = nn.Sequential(*conv)

        # regression outputs must be positive
        self.bbox_reg = nn.Sequential(
            nn.Conv2d(in_channels, 4, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        self.bbox_ctrness = nn.Conv2d(
            in_channels, 1, kernel_size=3, stride=1, padding=1
        )

        self.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            torch.nn.init.normal_(m.weight, std=0.01)
            torch.nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        The logic is rather similar to FCOSClassificationHead. The key difference is 
        that this head bundles both regression outputs and the center-ness scores.

        Without pertumation, the results will be two lists of tensors in increasing
        depth order, corresponding to regression outputs and center-ness scores.
        Again, the list length is equal to the number of pyramid levels.
        Each tensor in the list will of size N x 4 x H x W (regression)
        or N x 1 x H x W (center-ness).

        """
        reg_outputs = tuple()
        ctr_outputs = tuple()
        for feats in x:
            out = self.conv(feats)
            reg_out = self.bbox_reg(out)
            ctr_out = self.bbox_ctrness(out)
            reg_outputs += (reg_out, )
            ctr_outputs += (ctr_out, )
        return reg_outputs, ctr_outputs


class FCOS(nn.Module):
    """
    Implementation of Fully Convolutional One-Stage (FOCS) object detector,
    as desribed in the journal paper: https://arxiv.org/abs/2006.09214

    Args:
        backbone (string): backbone network, only ResNet18 is supported
        backbone_freeze_bn (bool): if to freeze batch norm in the backbone
        backbone_out_feats (List[string]): output feature maps from the backbone network
        backbone_out_feats_dims (List[int]): backbone output features dimensions
        (in increasing depth order)

        fpn_feats_dim (int): output feature dimension from FPN in increasing depth order
        fpn_strides (List[int]): feature stride for each pyramid level in FPN
        num_classes (int): number of output classes of the model (excluding the background)
        regression_range (List[Tuple[int, int]]): box regression range on each level of the pyramid
        in increasing depth order. E.g., [[0, 32], [32 64]] means that the first level
        of FPN (highest feature resolution) will predict boxes with width and height in range of [0, 32],
        and the second level in the range of [32, 64].

        img_min_size (List[int]): minimum sizes of the image to be rescaled before feeding it to the backbone
        img_max_size (int): maximum size of the image to be rescaled before feeding it to the backbone
        img_mean (Tuple[float, float, float]): mean values used for input normalization.
        img_std (Tuple[float, float, float]): std values used for input normalization.

        train_cfg (Dict): dictionary that specifies training configs, including
            center_sampling_radius (int): radius of the "center" of a groundtruth box,
            within which all anchor points are labeled positive.

        test_cfg (Dict): dictionary that specifies test configs, including
            score_thresh (float): Score threshold used for postprocessing the detections.
            nms_thresh (float): NMS threshold used for postprocessing the detections.
            detections_per_img (int): Number of best detections to keep after NMS.
            topk_candidates (int): Number of best detections to keep before NMS.

        * If a new parameter is added in config.py or yaml file, they will need to be defined here.
    """

    def __init__(
        self,
        backbone,
        backbone_freeze_bn,
        backbone_out_feats,
        backbone_out_feats_dims,
        fpn_feats_dim,
        fpn_strides,
        num_classes,
        regression_range,
        img_min_size,
        img_max_size,
        img_mean,
        img_std,
        train_cfg,
        test_cfg,
    ):
        super().__init__()
        assert backbone in ("resnet18", "resnet34", "resnet50", "resnet101", "resnet152")
        self.backbone_name = backbone
        self.backbone_freeze_bn = backbone_freeze_bn
        self.fpn_strides = fpn_strides
        self.num_classes = num_classes
        self.regression_range = regression_range

        return_nodes = {}
        for feat in backbone_out_feats:
            return_nodes.update({feat: feat})

        # backbone network
        backbone_model = resnet.__dict__[backbone](weights="IMAGENET1K_V1")
        self.backbone = create_feature_extractor(
            backbone_model, return_nodes=return_nodes
        )

        # feature pyramid network (FPN)
        self.fpn = FeaturePyramidNetwork(
            backbone_out_feats_dims,
            out_channels=fpn_feats_dim,
            extra_blocks=LastLevelP6P7(fpn_feats_dim, fpn_feats_dim)
        )

        # point generator will create a set of points on the 2D image plane
        self.point_generator = PointGenerator(
            img_max_size, fpn_strides, regression_range
        )

        # classification and regression head
        self.cls_head = FCOSClassificationHead(fpn_feats_dim, num_classes)
        self.reg_head = FCOSRegressionHead(fpn_feats_dim)

        # image batching, normalization, resizing, and postprocessing
        self.transform = GeneralizedRCNNTransform(
            img_min_size, img_max_size, img_mean, img_std
        )

        # other params for training / inference
        self.center_sampling_radius = train_cfg["center_sampling_radius"]
        self.score_thresh = test_cfg["score_thresh"]
        self.nms_thresh = test_cfg["nms_thresh"]
        self.detections_per_img = test_cfg["detections_per_img"]
        self.topk_candidates = test_cfg["topk_candidates"]

        # maintain an EMA of #foreground to stabilize the loss normalizer
        # useful for small mini-batch training
        self.loss_normalizer = 100
        self.loss_normalizer_momentum = 0.9

    """
    We will overwrite the train function. This allows us to always freeze
    all batchnorm layers in the backbone, as we won't have sufficient samples in
    each mini-batch to aggregate the bachnorm stats.
    """
    @staticmethod
    def freeze_bn(module):
        if isinstance(module, nn.BatchNorm2d):
            module.eval()

    def train(self, mode=True):
        self.training = mode
        for module in self.children():
            module.train(mode)
        # fix all bn ops, yet still allow the update of affine params
        if self.backbone_freeze_bn:
            self.apply(self.freeze_bn)
        return self

    """
    The behavior of the forward function changes depending on if the model is
    in training or evaluation mode.

    During training, the model expects both the input tensors
    (list of tensors within the range of [0, 1]), as well as a targets
    (list of dictionary), containing:
        - boxes (``FloatTensor[N, 4]``): the ground-truth boxes in
          ``[x1, y1, x2, y2]`` format, with ``0 <= x1 < x2 <= W`` and ``0 <= y1 < y2 <= H``.
        - labels (Int64Tensor[N]): the class label for each ground-truth box
        - other keys such as image_id are not used here
    The model returns a Dict[Tensor] during training, containing the classification, regression
    and centerness losses, as well as a final loss as a summation of all three terms.

    During inference, the model requires only the input tensors, and returns the post-processed
    predictions as a List[Dict[Tensor]], one for each input image. The fields of the Dict are as
    follows:
        - boxes (``FloatTensor[N, 4]``): the predicted boxes in ``[x1, y1, x2, y2]`` format,
          with ``0 <= x1 < x2 <= W`` and ``0 <= y1 < y2 <= H``.
        - labels (Int64Tensor[N]): the predicted labels for each image
        - scores (Tensor[N]): the scores for each prediction

    See also the comments for compute_loss / inference.
    """

    def forward(self, images, targets):
        # sanity check
        if self.training:
            if targets is None:
                torch._assert(False, "targets should not be none when in training")
            else:
                for target in targets:
                    boxes = target["boxes"]
                    torch._assert(
                        isinstance(boxes, torch.Tensor),
                        "Expected target boxes to be of type Tensor.",
                    )
                    torch._assert(
                        len(boxes.shape) == 2 and boxes.shape[-1] == 4,
                        f"Expected target boxes of shape [N, 4], got {boxes.shape}.",
                    )

        # record the original image size, this is needed to decode the box outputs
        original_image_sizes = []
        for img in images:
            val = img.shape[-2:]
            original_image_sizes.append((val[0], val[1]))

        # transform the input
        images, targets = self.transform(images, targets)

        # get the features from the backbone
        # the result will be a dictionary {feature name : tensor}
        features = self.backbone(images.tensors)

        # send the features from the backbone into the FPN
        # the result is converted into a list of tensors (list length = #FPN levels)
        # this list stores features in increasing depth order, each of size N x C x H x W
        # (N: batch size, C: feature channel, H, W: height and width)
        fpn_features = self.fpn(features)
        fpn_features = list(fpn_features.values())

        # classification / regression heads
        cls_logits = self.cls_head(fpn_features)
        reg_outputs, ctr_logits = self.reg_head(fpn_features)

        # 2D points (corresponding to feature locations) of shape H x W x 2
        points, strides, reg_range = self.point_generator(fpn_features)

        # training / inference
        if self.training:
            # training: generate GT labels, and compute the loss
            losses = self.compute_loss(
                targets, points, strides, reg_range, cls_logits, reg_outputs, ctr_logits
            )
            # return loss during training
            return losses

        else:
            # inference: decode / postprocess the boxes
            detections = self.inference(
                points, strides, cls_logits, reg_outputs, ctr_logits, images.image_sizes
            )
            # rescale the boxes to the input image resolution
            detections = self.transform.postprocess(
                detections, images.image_sizes, original_image_sizes
            )
            # return detection results during inference
            return detections

#########################################################################################
# Part II-2: FCOS training
#########################################################################################
    """
    Fill in the missing code here. This is probably the most tricky part
    in this assignment. Here you will need to compute the object label for each point
    within the feature pyramid. If a point lies around the center of a foreground object
    (as controlled by self.center_sampling_radius), its regression and center-ness
    targets will also need to be computed.

    Further, three loss terms will be attached to compare the model outputs to the
    desired targets (that you have computed), including
    (1) classification (using sigmoid focal for all points)
    (2) regression loss (using GIoU and only on foreground points)
    (3) center-ness loss (using binary cross entropy and only on foreground points)

    Some of the implementation details that might not be obvious
    * The output regression targets are divided by the feature stride (Eq 1 in the paper)
    * All losses are normalized by the number of positive points (Eq 2 in the paper)

    The output must be a dictionary including the loss values
    {
        "cls_loss": Tensor (1)
        "reg_loss": Tensor (1)
        "ctr_loss": Tensor (1)
        "final_loss": Tensor (1)
    }
    where the final_loss is a sum of the three losses and will be used for training.
    """
    def compute_loss(
        self, targets, points, strides, reg_range, cls_logits, reg_outputs, ctr_logits
    ):
        cls_logits = torch.cat([level.flatten(2) for level in cls_logits], dim=2)
        reg_outputs = torch.cat([level.flatten(2) for level in reg_outputs], dim=2)
        ctr_logits = torch.cat([level.flatten(2) for level in ctr_logits], dim=2)
        cls_logits = cls_logits.transpose(1, 2)
        reg_outputs = reg_outputs.transpose(1, 2)
        ctr_logits = ctr_logits.squeeze(1)

        level_sizes = [level.shape[0] * level.shape[1] for level in points]
        point_strides = torch.cat(
            [stride.expand(size) for stride, size in zip(strides, level_sizes)]
        )
        point_ranges = torch.cat(
            [limits.expand(size, 2) for limits, size in zip(reg_range, level_sizes)]
        )
        # PointGenerator stores (y, x), while target boxes use (x, y) order.
        point_xy = torch.cat([level.reshape(-1, 2) for level in points]).flip(-1)
        center_radius = (self.center_sampling_radius * point_strides)[:, None]

        # A VOC class index of zero is valid. Reserve -1 for background.
        matched_labels = point_xy.new_full(cls_logits.shape[:2], -1, dtype=torch.long)
        matched_distances = point_xy.new_zeros((*matched_labels.shape, 4))
        point_indices = torch.arange(len(point_xy), device=point_xy.device)

        with torch.no_grad():
            for image_index, target in enumerate(targets):
                box_min, box_max = target["boxes"].float().split(2, dim=1)
                if box_min.shape[0] == 0:
                    continue

                # Broadcast over all feature locations and ground-truth boxes.
                distances = torch.cat(
                    [point_xy[:, None] - box_min, box_max - point_xy[:, None]], dim=-1
                )
                inside_box = distances.amin(dim=-1) > 0
                box_centers = (box_min + box_max) * 0.5
                center_distance = (point_xy[:, None] - box_centers).abs().amax(dim=-1)
                inside_center = center_distance <= center_radius
                max_distance = distances.amax(dim=-1)
                inside_range = (max_distance >= point_ranges[:, :1]) & (
                    max_distance <= point_ranges[:, 1:]
                )

                box_areas = (box_max - box_min).prod(dim=1)
                eligible_areas = box_areas.expand_as(max_distance).masked_fill(
                    ~(inside_box & inside_center & inside_range), float("inf")
                )
                best_area, best_box = eligible_areas.min(dim=1)
                matched_labels[image_index] = torch.where(
                    best_area.isfinite(), target["labels"][best_box], -1
                )
                matched_distances[image_index] = distances[point_indices, best_box]

        foreground = (matched_labels >= 0).nonzero(as_tuple=True)
        foreground_images, foreground_points = foreground
        cls_targets = torch.zeros_like(cls_logits)
        cls_targets[foreground_images, foreground_points, matched_labels[foreground]] = 1
        cls_loss = sigmoid_focal_loss(cls_logits, cls_targets, reduction="sum")

        foreground_strides = point_strides[foreground_points, None]
        target_ltrb = matched_distances[foreground] / foreground_strides
        pred_ltrb = reg_outputs[foreground].float()
        # In each location's stride units, put the location at the origin.
        target_boxes = torch.cat([-target_ltrb[:, :2], target_ltrb[:, 2:]], dim=1)
        pred_boxes = torch.cat([-pred_ltrb[:, :2], pred_ltrb[:, 2:]], dim=1)
        reg_loss = giou_loss(pred_boxes, target_boxes, reduction="sum")

        left, top, right, bottom = target_ltrb.unbind(dim=1)
        horizontal_balance = torch.minimum(left, right) / torch.maximum(left, right)
        vertical_balance = torch.minimum(top, bottom) / torch.maximum(top, bottom)
        ctr_targets = (horizontal_balance * vertical_balance).sqrt()
        ctr_loss = F.binary_cross_entropy_with_logits(
            ctr_logits[foreground].float(), ctr_targets, reduction="sum"
        )

        num_foreground = foreground_points.numel()
        momentum = self.loss_normalizer_momentum
        self.loss_normalizer = (
            momentum * self.loss_normalizer + (1 - momentum) * max(1, num_foreground)
        )
        cls_loss = cls_loss / self.loss_normalizer
        reg_loss = reg_loss / self.loss_normalizer
        ctr_loss = ctr_loss / self.loss_normalizer
        return {
            "cls_loss": cls_loss,
            "reg_loss": reg_loss,
            "ctr_loss": ctr_loss,
            "final_loss": cls_loss + reg_loss + ctr_loss,
        }


#########################################################################################
# Part II-1: FCOS Inference
#########################################################################################
    """
    Fill in the missing code here. The inference is also a bit involved. It is
    much easier to think about the inference on a single image
    (a) Loop over every pyramid level
        (1) compute the object scores
        (2) filter out boxes with object scores (self.score_thresh)
        (3) select the top K boxes (self.topk_candidates)
        (4) decode the boxes
        (5) clip boxes outside of the image boundaries (due to padding) / remove small boxes
    (b) Collect all candidate boxes across all pyramid levels
    (c) Run non-maximum suppression to remove any duplicated boxes
    (d) keep the top K boxes after NMS (self.detections_per_img)

    Some of the implementation details that might not be obvious
    * As the output regression target is divided by the feature stride during training,
    you will have to multiply the regression outputs by the stride at inference time.
    * Most of the detectors will allow two overlapping boxes from different categories
    (e.g., one from "shirt", the other from "person"). That means that
        (a) one can decode two same boxes of different categories from one location;
        (b) NMS is only performed within each category.
    * Regression range is not used, as the range is not enforced during inference.
    * image_shapes is needed to remove boxes outside of the images.
    * Output labels should be offseted by +1 to compensate for the input label transform

    The output must be a list of dictionary items (one for each image) following
    [
        {
            "boxes": Tensor (N x 4) with each row in (x1, y1, x2, y2)
            "scores": Tensor (N, )
            "labels": Tensor (N, )
        },
    ]
    """
    def inference(
        self, points, strides, cls_logits, reg_outputs, ctr_logits, image_shapes
    ):
        detections = []
        num_classes = self.num_classes
        num_images = len(image_shapes)

        for img_idx in range(num_images):
            image_shape = image_shapes[img_idx]  # (H, W) of the resized (unpadded) image
            boxes_all, scores_all, labels_all = [], [], []

            # (a) loop over every pyramid level
            for lvl, (pts, cls_lvl, reg_lvl, ctr_lvl) in enumerate(
                zip(points, cls_logits, reg_outputs, ctr_logits)
            ):
                stride = strides[lvl]
                # flatten in row-major (H, W) order so all tensors are aligned
                # cls: C x H x W -> (HW) x C ; reg: 4 x H x W -> (HW) x 4
                # ctr: 1 x H x W -> (HW) ; pts: H x W x 2 -> (HW) x 2
                cls_per_lvl = cls_lvl[img_idx].permute(1, 2, 0).reshape(-1, num_classes)
                reg_per_lvl = reg_lvl[img_idx].permute(1, 2, 0).reshape(-1, 4)
                ctr_per_lvl = ctr_lvl[img_idx].reshape(-1)
                pts_per_lvl = pts.reshape(-1, 2)

                # (1) object scores: sqrt(cls_prob * centerness), per class
                scores = torch.sqrt(
                    torch.sigmoid(cls_per_lvl) * torch.sigmoid(ctr_per_lvl)[:, None]
                ).flatten()

                # (2) filter by score threshold
                keep = scores > self.score_thresh
                scores = scores[keep]
                cand_idxs = torch.nonzero(keep, as_tuple=False).squeeze(1)

                # (3) top-K candidates on this level
                num_topk = min(self.topk_candidates, cand_idxs.numel())
                scores, order = scores.topk(num_topk)
                cand_idxs = cand_idxs[order]

                # each flattened index encodes (location, class); the same location
                # may yield boxes for multiple classes
                loc_idxs = torch.div(cand_idxs, num_classes, rounding_mode="floor")
                labels = cand_idxs % num_classes

                # (4) decode boxes; points are stored as (y, x)
                # regression outputs are (l, t, r, b) normalized by stride
                reg = reg_per_lvl[loc_idxs] * stride
                ys = pts_per_lvl[loc_idxs, 0]
                xs = pts_per_lvl[loc_idxs, 1]
                boxes = torch.stack(
                    (xs - reg[:, 0], ys - reg[:, 1], xs + reg[:, 2], ys + reg[:, 3]),
                    dim=1,
                )

                # (5) clip to image boundary (excluding padding) and drop tiny boxes
                boxes = torchvision.ops.clip_boxes_to_image(boxes, image_shape)
                valid = torchvision.ops.remove_small_boxes(boxes, 1e-3)
                boxes_all.append(boxes[valid])
                scores_all.append(scores[valid])
                labels_all.append(labels[valid])

            # (b) collect candidates across all levels
            boxes_all = torch.cat(boxes_all, dim=0)
            scores_all = torch.cat(scores_all, dim=0)
            labels_all = torch.cat(labels_all, dim=0)

            # (c) class-wise NMS (handles empty inputs); keep is sorted by score
            keep = batched_nms(boxes_all, scores_all, labels_all, self.nms_thresh)
            # (d) top detections after NMS
            keep = keep[: self.detections_per_img]

            detections.append(
                {
                    "boxes": boxes_all[keep],
                    "scores": scores_all[keep],
                    # +1 to undo the label shift applied in ConvertAnnotations
                    "labels": labels_all[keep] + 1,
                }
            )

        return detections