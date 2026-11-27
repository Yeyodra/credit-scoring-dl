"""
Web app sederhana: prediksi probabilitas gagal bayar (Flask + PyTorch).

Jalankan:  python app.py   ->  buka http://127.0.0.1:5000
"""
import json
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request

from model import CreditMLP

HERE = Path(__file__).resolve().parent
ARTIFACT = HERE / "artifacts"

app = Flask(__name__)

metrics = json.load(open(ARTIFACT / "metrics.json", encoding="utf-8"))
FITUR = metrics["features"]
RATA_RATA = np.array(metrics["mean"], dtype=np.float32)
STANDAR_DEVIASI = np.array(metrics["std"], dtype=np.float32)
BASE_RATE = float(metrics["base_rate"])
# Koreksi prior Bayes karena training memakai pos_weight = (1 - base_rate) / base_rate
LOG_POS_WEIGHT = float(np.log((1.0 - BASE_RATE) / BASE_RATE))

# Model dimuat sekali saat server mulai.
model = CreditMLP(len(FITUR))
model.load_state_dict(torch.load(ARTIFACT / "model.pt", map_location="cpu"))
model.eval()


def prediksi_risiko(data_nasabah: dict) -> float:
    """Hitung probabilitas gagal bayar (0..1) dari satu profil nasabah."""
    x = np.array([[float(data_nasabah[f]) for f in FITUR]], dtype=np.float32)
    x = (x - RATA_RATA) / STANDAR_DEVIASI
    x = np.clip(x, -5.0, 5.0)  # jaga input ekstrem agar tidak mentok 0%/100%
    with torch.no_grad():
        logit = model(torch.from_numpy(x)) - LOG_POS_WEIGHT
    return float(torch.sigmoid(logit).item())


@app.route("/")
def index():
    return render_template("index.html", metrics=metrics)


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        p = prediksi_risiko(request.get_json(force=True))
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify({"error": f"Input tidak valid: {exc}"}), 400
    return jsonify({"probability": p, "percent": round(p * 100, 1)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
