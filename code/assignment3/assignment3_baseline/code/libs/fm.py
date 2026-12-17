# Implementation of flow matching described in https://arxiv.org/abs/2209.03003

import torch
from torch import nn
import torch.nn.functional as F

from .backbones import build_arch
from .guidance import sampling_mode, validate_guidance
from .tiny_autoencoder import TAESD


class FM(nn.Module):
    """Flow Matching Model"""

    def __init__(
        self,
        img_shape=(3, 32, 32),
        timesteps=100,
        num_classes=10,
        use_vae=False,
        vae_encoder_weights=None,
        vae_decoder_weights=None,
        arch_type="UNet",
        arch_cfg=None,
    ):
        """
        Args:
            img_shape (tuple/list of int): image shape before any VAE (C x H x W)
            timesteps (int): number of timesteps in flow matching
            num_classes (int): number of classes used for conditioning
            use_vae (bool): if a VAE is used before flow matching
            vae_encoder_weights (str): path to pre-trained VAE encoder weights
            vae_decoder_weights (str): path to pre-trained VAE decoder weights
            arch_type (str): UNet or ViT
            arch_cfg (dict): backbone parameters, including class_dropout_prob
        """

        super().__init__()

        if img_shape is None or len(img_shape) != 3 or any(s <= 0 for s in img_shape):
            raise ValueError("img_shape must contain positive channel, height, width values")
        if not isinstance(timesteps, int) or timesteps <= 0:
            raise ValueError("timesteps must be a positive integer")
        if num_classes is None or num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.num_classes = num_classes
        self.timesteps = timesteps
        self.dt = 1.0 / timesteps

        # if we should consider latent DDPM
        self.use_vae = use_vae
        if use_vae:
            if vae_encoder_weights is None or vae_decoder_weights is None:
                raise ValueError("Both VAE encoder and decoder weights are required")
            self.vae = TAESD(
                encoder_path=vae_encoder_weights,
                decoder_path=vae_decoder_weights
            )
            # freeze the encoder / decoder
            for param in self.vae.parameters():
                param.requires_grad = False

        # if VAE is considered, input / output dim will be the dim of latent
        if use_vae:
            if img_shape[0] != 3 or any(s % self.vae.patch_size for s in img_shape[1:]):
                raise ValueError("TAESD requires RGB images with dimensions divisible by its patch size")
            self.img_shape = [
                self.vae.latent_channels,
                img_shape[1]//self.vae.patch_size,
                img_shape[2]//self.vae.patch_size
            ]
        else:
            self.img_shape = img_shape

        self.model = build_arch(
            arch_type, arch_cfg, img_shape=self.img_shape, num_classes=num_classes
        )

    # compute the simplified loss
    def compute_loss(self, x_start, label, noise=None):
        """
        Compute the rectified flow loss for training the model.
        Note: t in the range of [0, 1]
        """
        # image -> latent
        if self.use_vae:
            x_start = self.vae.encode(x_start)

        # Rectified flow: sample t from U(0,1)
        # t = torch.rand((x_start.shape[0],), device=x_start.device)

        # alternatively, one can sample t with logit-normal distribution (0, 1)
        # see https://arxiv.org/abs/2403.03206
        normal_samples = torch.randn((x_start.shape[0],), device=x_start.device)
        t = torch.sigmoid(normal_samples)

        # sample probability path
        if noise is None:
            noise = torch.randn_like(x_start)
        x_t = (1 - t[:, None, None, None]) * noise + t[:, None, None, None] * x_start

        # flow matching with MSE loss
        dx_t = x_start - noise
        loss = F.mse_loss(self.model(x_t, label, t), dx_t)
        return loss

    @torch.no_grad()
    @sampling_mode
    def generate(
        self, labels, cfg=False, cfg_scale=1.0, cfg_start_t=0.0, cfg_method="cfg"
    ):
        """
        Sample from FM; cfg_start_t is progress from noise (0) to image (1).
        cfg_method defaults to standard CFG ("cfg"); "cfg++" remains optional.
        """
        device = next(self.model.parameters()).device
        labels = labels.to(device=device, dtype=torch.long)
        if cfg_method not in ("cfg", "cfg++"):
            raise ValueError("cfg_method must be 'cfg' or 'cfg++'")
        # shape of the results
        shape = [len(labels)] + list(self.img_shape)
        # start from pure noise (for each example in the batch)
        imgs = torch.randn(shape, device=device)

        if cfg:
            # num_cls as null label
            validate_guidance(self.model, cfg_scale, cfg_start_t)
            null_labels = torch.full_like(labels, self.num_classes)
        else:
            null_labels = None

        # draw samples = solving ODE
        time_steps = torch.linspace(0, 1.0, self.timesteps + 1, device=device)
        time_steps = time_steps.repeat([len(labels), 1])
        for step in range(self.timesteps):
            # single step (w. support of CFG)
            v = self.step(
                imgs, labels, time_steps[:, step],
                cfg=cfg, null_labels=null_labels,
                cfg_scale=cfg_scale, cfg_start_t=cfg_start_t,
                cfg_method=cfg_method
            )
            # Euler's method (fast and reasonably accurate)
            imgs = imgs + self.dt * v

        # latent -> img
        if self.use_vae:
            imgs = self.vae.decode(imgs)

        # postprocessing the images
        imgs = self.postprocess(imgs)
        return imgs

    @torch.no_grad()
    def step(
        self,
        imgs,
        labels,
        t,
        cfg=False,
        null_labels=None,
        cfg_scale=None,
        cfg_start_t=0.0,
        cfg_method="cfg"
    ):
        """single step in sampling, also handles classifier-free guidance"""
        if cfg and cfg_method == "cfg":
            # CFG with interval
            if t[0] < cfg_start_t:
                v = self.model(imgs, labels, t)
            else:
                cond = self.model(imgs, labels, t)
                uncond = self.model(imgs, null_labels, t)
                v = (uncond + cfg_scale * (cond - uncond))
        elif cfg and cfg_method == "cfg++":
            # Rectified-CFG++: https://arxiv.org/abs/2510.07631
            if t[0] < cfg_start_t:
                v = self.model(imgs, labels, t)
            else:
                v = self.model(imgs, labels, t)
                x_mid = imgs + self.dt * v
                v_c = self.model(x_mid, labels, t + self.dt)
                v_u = self.model(x_mid, null_labels, t + self.dt)
                v = v + cfg_scale * (
                    1-t[:, None, None, None]
                ).pow(0.5) * (v_c - v_u)
        else:
            v = self.model(imgs, labels, t)

        return v

    @torch.no_grad()
    def postprocess(self, imgs):
        """
        Postprocess the sampled images (e.g., normalization / clipping)
        """
        if self.use_vae:
            # already in range, clip the pixel values
            imgs.clamp_(min=0.0, max=1.0)
        else:
            # clip the pixel values within range
            imgs.clamp_(min=-1.0, max=1.0)
            # mapping to range [0, 1]
            imgs = (imgs + 1.0) * 0.5
        return imgs
