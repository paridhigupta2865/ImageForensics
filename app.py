import os
import io
import time
import base64
import numpy as np
import torch
from flask import Flask, request, render_template
from PIL import Image
import matplotlib
matplotlib.use("Agg")
from matplotlib import colormaps
from forensics import DualStreamNet, preprocess, SIZE

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "tamper_model.pth")

model = DualStreamNet(use_freq=True, pretrained=False)
if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
model.eval()


def to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")
        if not file or file.filename == "":
            error = "Please select an image file to analyze."
        else:
            try:
                t0 = time.perf_counter()
                img = Image.open(file.stream).convert("RGB")
                rgb, freq = preprocess(img)
                with torch.no_grad():
                    cls_logit, seg_map = model(rgb[None], freq[None])

                prob = torch.sigmoid(cls_logit).item()
                heat = torch.sigmoid(seg_map)[0, 0].numpy()
                heat_rgb = (colormaps["jet"](heat)[:, :, :3] * 255).astype(np.uint8)
                heat_img = Image.fromarray(heat_rgb)

                base = img.resize((SIZE, SIZE))
                overlay = Image.blend(base, heat_img, alpha=0.5)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                conf = max(prob, 1.0 - prob) * 100.0
                total_px = float(heat.size)
                high_px = int((heat > 0.5).sum())
                mod_px = int(((heat >= 0.2) & (heat <= 0.5)).sum())
                low_px = int((heat < 0.2).sum())

                high_pct = high_px / total_px * 100.0
                mod_pct = mod_px / total_px * 100.0
                low_pct = max(0.0, 100.0 - high_pct - mod_pct)

                # SVG arc circumference = 251.3 (r=40, semi-circle or full circle)
                # Using 270-deg arc (len=188.5) for confidence gauge
                arc_len = 188.5
                gauge_offset = arc_len * (1.0 - conf / 100.0)

                # Donut circumference = 2 * pi * 36 = 226.2
                c_donut = 226.2
                d_low = c_donut * (low_pct / 100.0)
                d_mod = c_donut * (mod_pct / 100.0)
                d_high = c_donut * (high_pct / 100.0)

                result = {
                    "filename": file.filename,
                    "verdict": "TAMPERED" if prob > 0.5 else "AUTHENTIC",
                    "confidence": f"{conf:.1f}",
                    "conf_num": conf,
                    "conf_label": "High Confidence" if conf >= 80 else ("Moderate Confidence" if conf >= 60 else "Low Confidence"),
                    "tamper_prob": f"{prob * 100:.1f}",
                    "elapsed_ms": f"{elapsed_ms:.0f}",
                    "high_px": f"{high_px:,}",
                    "mod_px": f"{mod_px:,}",
                    "low_px": f"{low_px:,}",
                    "high_pct": f"{high_pct:.1f}",
                    "mod_pct": f"{mod_pct:.1f}",
                    "low_pct": f"{low_pct:.1f}",
                    "gauge_offset": f"{gauge_offset:.1f}",
                    "d_low": f"{d_low:.1f}",
                    "d_mod": f"{d_mod:.1f}",
                    "d_high": f"{d_high:.1f}",
                    "off_mod": f"{-d_low:.1f}",
                    "off_high": f"{-(d_low + d_mod):.1f}",
                    "original": to_b64(base),
                    "heatmap": to_b64(heat_img),
                    "overlay": to_b64(overlay),
                }
            except Exception as exc:
                error = f"Could not process image: {exc}"

    return render_template("index.html", r=result, error=error)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
