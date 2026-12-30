"""Faz 7: Kaydedilen Model, Scaler ve Config ile Eğitim Yapmadan Tahmin ve Doğrulama."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import joblib
import tensorflow as tf

from validation import predict_single_record, run_validation_scenarios


def load_artifacts(
    model_path: str = "anomaly_model.keras",
    scaler_path: str = "scaler.pkl",
    config_path: str = "config.json",
) -> tuple[tf.keras.Model, Any, dict[str, Any]]:
    """Kaydedilmiş model, scaler ve config.json dosyalarını yükler."""
    for p in (model_path, scaler_path, config_path):
        if not Path(p).exists():
            raise FileNotFoundError(f"Gerekli dosya bulunamadı: {p}")

    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    return model, scaler, config


def main() -> None:
    model, scaler, config = load_artifacts()
    threshold = float(config["threshold"])
    features = list(config["features"])

    print("=== Faz 7: Bağımsız Tahmin Modülü (predict.py) ===")
    print(f"Yüklenen Model : {config['best_model_name']}")
    print(f"Kayıp Fonksiyon: {config['loss_function']}")
    print(f"Eşik Değeri    : {threshold:.6f}")
    print(f"Özellik Sırası : {features}")

    # Örnek tekil tahmin
    sample = {
        "Temperature": 54.2,
        "Vibration": 0.9,
        "Pressure": 3.2,
        "Motor_RPM": 1480.0,
        "Current": 11.4,
        "Working_Hours": 8.0,
    }
    sample_res = predict_single_record(sample, model, scaler, threshold, features)
    print(
        f"\nÖrnek Tahmin -> {sample_res['label']} "
        f"(MSE={sample_res['error_mse']:.6f})"
    )

    # Faz 6: 8 zorunlu doğrulama senaryosu
    run_validation_scenarios(model, scaler, threshold, features)


if __name__ == "__main__":
    main()
