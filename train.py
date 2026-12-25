import io
import os
import random
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFilter
from forensics import DualStreamNet, preprocess, SIZE


def _jpeg_roundtrip(img, quality):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as out:
        return out.convert("RGB")


def _natural_image(sz=SIZE):
    """Generate a diverse image with multi-scale textures, sharp edges, and grain."""
    c1 = np.random.randint(20, 235, size=3).astype(np.float32)
    c2 = np.random.randint(20, 235, size=3).astype(np.float32)
    tx = np.linspace(0, 1, sz, dtype=np.float32)[None, :, None]
    ty = np.linspace(0, 1, sz, dtype=np.float32)[:, None, None]
    w = tx if random.random() < 0.5 else 0.5 * (tx + ty)
    base = np.broadcast_to(c1 * (1.0 - w) + c2 * w, (sz, sz, 3)).copy()

    for grid in (8, 24, 64):
        low = np.random.randn(grid, grid, 3).astype(np.float32) * 32.0
        up = Image.fromarray(np.clip(low + 128, 0, 255).astype(np.uint8)).resize(
            (sz, sz), Image.BILINEAR
        )
        base += (np.asarray(up, dtype=np.float32) - 128.0) * 0.65

    base += np.random.randn(sz, sz, 3).astype(np.float32) * random.uniform(2.0, 9.0)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))

    draw = ImageDraw.Draw(img)
    for _ in range(random.randint(4, 10)):
        x0, y0 = random.randint(0, sz - 30), random.randint(0, sz - 30)
        x1 = min(sz, x0 + random.randint(20, 100))
        y1 = min(sz, y0 + random.randint(20, 100))
        col = tuple(int(v) for v in np.random.randint(15, 245, size=3))
        r = random.random()
        if r < 0.4:
            draw.ellipse([x0, y0, x1, y1], fill=col)
        elif r < 0.8:
            draw.rectangle([x0, y0, x1, y1], fill=col)
        else:
            draw.line([x0, y0, x1, y1], fill=col, width=random.randint(2, 5))

    if random.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.9)))
    return img


def make_sample(tampered=True):
    """Generate a realistic authentic or tampered (224x224) image and binary mask."""
    # Varying native resolution before preprocess resize (matches real-world photos)
    native = random.choice([SIZE, 320, 448])
    img = _natural_image(native)
    if random.random() < 0.85:
        img = _jpeg_roundtrip(img, random.randint(55, 98))
    img = img.resize((SIZE, SIZE), Image.BILINEAR)

    mask = np.zeros((SIZE, SIZE), dtype=np.float32)
    if not tampered:
        return img, mask

    x0, y0 = random.randint(16, 125), random.randint(16, 125)
    w, h = random.randint(45, 90), random.randint(45, 90)
    x1, y1 = min(SIZE - 4, x0 + w), min(SIZE - 4, y0 + h)

    if random.random() < 0.6:
        # Splicing: paste patch from an independent image with different compression
        donor = _natural_image()
        donor = _jpeg_roundtrip(donor, random.randint(35, 85))
        patch = donor.crop((x0, y0, x1, y1))
    else:
        # Local retouching / copy-move: blur + brightness shift + heavy recompression
        sx, sy = random.randint(0, SIZE - (x1 - x0)), random.randint(0, SIZE - (y1 - y0))
        patch = img.crop((sx, sy, sx + (x1 - x0), sy + (y1 - y0)))
        patch = patch.filter(ImageFilter.GaussianBlur(radius=random.uniform(1.0, 2.2)))
        patch = _jpeg_roundtrip(patch, random.randint(30, 65))

    img.paste(patch, (x0, y0))
    if random.random() < 0.8:
        img = _jpeg_roundtrip(img, random.randint(75, 95))

    mask[y0:y1, x0:x1] = 1.0
    return img, mask


def _build_split(n_samples):
    data = []
    for i in range(n_samples):
        is_tampered = (i % 2 == 1)
        img, mask = make_sample(tampered=is_tampered)
        rgb, freq = preprocess(img)
        data.append((rgb, freq, float(is_tampered), torch.from_numpy(mask)))
    return data


def train(epochs=6, batch_size=24, train_samples=360, val_samples=80):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualStreamNet(use_freq=True, pretrained=True).to(device)

    # Freeze ResNet-18 backbone to preserve ImageNet features and prevent false positives
    for p in model.rgb.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam([
        {"params": model.freq.parameters(), "lr": 1e-3},
        {"params": model.cls.parameters(), "lr": 1e-3},
        {"params": model.dec.parameters(), "lr": 1e-3},
    ])
    bce = nn.BCEWithLogitsLoss()

    print(f"Generating {train_samples} train + {val_samples} val samples...")
    train_data = _build_split(train_samples)
    val_data = _build_split(val_samples)

    best_val_loss = float("inf")
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tamper_model.pth")

    for epoch in range(1, epochs + 1):
        random.shuffle(train_data)
        model.train()
        tr_loss, tr_ok = 0.0, 0

        for i in range(0, len(train_data), batch_size):
            batch = train_data[i:i + batch_size]
            rgb = torch.stack([b[0] for b in batch]).to(device)
            freq = torch.stack([b[1] for b in batch]).to(device)
            labels = torch.tensor([b[2] for b in batch], device=device)
            masks = torch.stack([b[3] for b in batch]).unsqueeze(1).to(device)

            optimizer.zero_grad()
            cls_logit, seg_map = model(rgb, freq)
            loss = bce(cls_logit, labels) + bce(seg_map, masks)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * len(batch)
            tr_ok += ((torch.sigmoid(cls_logit) > 0.5).float() == labels).sum().item()

        model.eval()
        va_loss, va_ok = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(val_data), batch_size):
                batch = val_data[i:i + batch_size]
                rgb = torch.stack([b[0] for b in batch]).to(device)
                freq = torch.stack([b[1] for b in batch]).to(device)
                labels = torch.tensor([b[2] for b in batch], device=device)
                masks = torch.stack([b[3] for b in batch]).unsqueeze(1).to(device)
                cls_logit, seg_map = model(rgb, freq)
                loss = bce(cls_logit, labels) + bce(seg_map, masks)
                va_loss += loss.item() * len(batch)
                va_ok += ((torch.sigmoid(cls_logit) > 0.5).float() == labels).sum().item()

        va_loss /= len(val_data)
        tr_acc = tr_ok / len(train_data) * 100.0
        va_acc = va_ok / len(val_data) * 100.0
        print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {tr_loss/len(train_data):.4f} Acc: {tr_acc:.1f}% | Val Loss: {va_loss:.4f} Acc: {va_acc:.1f}%")

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(model.state_dict(), out_path)

    print(f"Saved best weights (val_loss={best_val_loss:.4f}) to {out_path}")


if __name__ == "__main__":
    train()
