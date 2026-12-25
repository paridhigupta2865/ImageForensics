import io
import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image, ImageChops
from scipy.fft import dctn

SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def ela_image(img, quality=90):
    """Error Level Analysis: amplified difference between image and JPEG re-save."""
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as resaved:
        diff = ImageChops.difference(img, resaved.convert("RGB"))
    return np.clip(np.asarray(diff, dtype=np.float32) * 10.0, 0, 255).astype(np.uint8)


def dct_image(img):
    """Block-wise 8x8 DCT log-magnitude map."""
    if img.width < 8 or img.height < 8:
        img = img.resize((SIZE, SIZE))
    g = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = (g.shape[0] // 8) * 8, (g.shape[1] // 8) * 8
    blocks = g[:h, :w].reshape(h // 8, 8, w // 8, 8)
    coeffs = dctn(blocks, axes=(1, 3), norm="ortho")
    mag = np.log1p(np.abs(coeffs)).reshape(h, w)
    return np.clip(mag / 8.0 * 255.0, 0, 255).astype(np.uint8)


def preprocess(img):
    """Convert PIL image to normalized RGB (3x224x224) and forensic (4x224x224) tensors."""
    img = img.convert("RGB")
    size = (SIZE, SIZE)

    rgb_np = (np.asarray(img.resize(size), dtype=np.float32) / 255.0 - MEAN) / STD
    ela_np = np.asarray(Image.fromarray(ela_image(img)).resize(size), dtype=np.float32) / 255.0
    dct_np = np.asarray(Image.fromarray(dct_image(img)).resize(size), dtype=np.float32)[..., None] / 255.0

    freq_np = np.concatenate([ela_np, dct_np], axis=2)
    rgb_t = torch.from_numpy(rgb_np).permute(2, 0, 1).float()
    freq_t = torch.from_numpy(freq_np).permute(2, 0, 1).float()
    return rgb_t, freq_t


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


def up_block(in_ch, out_ch):
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class DualStreamNet(nn.Module):
    """Dual-stream CNN fusing ResNet-18 (512 ch) with ELA+DCT stream (64 ch)."""

    def __init__(self, use_freq=True, pretrained=True):
        super().__init__()
        self.use_freq = use_freq
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = torchvision.models.resnet18(weights=weights)
        self.rgb = nn.Sequential(*list(resnet.children())[:-2])  # -> (B, 512, 7, 7)

        ch = 512
        if use_freq:
            self.freq = nn.Sequential(
                conv_block(4, 16),   # 224 -> 112
                conv_block(16, 32),  # 112 -> 56
                conv_block(32, 64),  # 56 -> 28
                conv_block(64, 64),  # 28 -> 14
                conv_block(64, 64),  # 14 -> 7
            )
            ch += 64  # 576 fused channels

        self.cls = nn.Linear(ch, 1)
        self.dec = nn.Sequential(
            up_block(ch, 256),   # 7 -> 14
            up_block(256, 128),  # 14 -> 28
            up_block(128, 64),   # 28 -> 56
            up_block(64, 32),    # 56 -> 112
            up_block(32, 16),    # 112 -> 224
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, rgb, freq):
        feat = self.rgb(rgb)
        if self.use_freq:
            feat = torch.cat([feat, self.freq(freq)], dim=1)
        cls_logit = self.cls(feat.mean(dim=(2, 3))).squeeze(1)
        seg_map = self.dec(feat)
        return cls_logit, seg_map
