"""Faz 6: Girdi Doğrulama (Input Validation) ve 8 Zorunlu Sistem Doğrulama Senaryosu."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from preprocess import SENSOR_FEATURES


def validate_sensor_input(
    record: dict[str, Any],
    features: list[str] = SENSOR_FEATURES,
) -> tuple[bool, np.ndarray | None, str]:
    """Sensör girdisini doğrular; hatalı durumlarda çökmeden kontrollü mesaj döndürür."""
    if not isinstance(record, dict):
        return False, None, "HATA: Girdi sözlük (dict) formatında olmalıdır."

    values: list[float] = []
    for feat in features:
        if feat not in record:
            return False, None, f"HATA: Eksik sensör bilgisi -> '{feat}' alanı bulunamadı."

        raw_val = record[feat]
        if raw_val is None or isinstance(raw_val, bool):
            return False, None, f"HATA: Geçersiz/boş sensör değeri -> '{feat}': {raw_val!r}."

        if isinstance(raw_val, str):
            try:
                num_val = float(raw_val.strip())
            except ValueError:
                return (
                    False,
                    None,
                    f"HATA: Sayısal sensör alanına metin girildi -> '{feat}': {raw_val!r}.",
                )
        else:
            try:
                num_val = float(raw_val)
            except (TypeError, ValueError):
                return False, None, f"HATA: Sayısal dönüşüm hatası -> '{feat}': {raw_val!r}."

        if math.isnan(num_val) or math.isinf(num_val):
            return False, None, f"HATA: Eksik/geçersiz sayısal değer (NaN/Inf) -> '{feat}'."

        if num_val < 0:
            return (
                False,
                None,
                f"HATA: Negatif sensör değeri kabul edilmez -> '{feat}'={num_val}.",
            )

        values.append(num_val)

    if all(v == 0.0 for v in values):
        return (
            False,
            None,
            "UYARI/HATA: Tüm sensör değerleri sıfır (0) olamaz; sensör bağlantı/okuma hatası veya anomali şüphesi.",
        )

    arr = np.array([values], dtype=np.float32)
    return True, arr, "OK"


def predict_single_record(
    record: dict[str, Any],
    model: Any,
    scaler: Any,
    threshold: float,
    features: list[str] = SENSOR_FEATURES,
) -> dict[str, Any]:
    """Tek bir makine kaydını doğrular, ölçekler ve anomali tahmini üretir."""
    is_valid, arr, msg = validate_sensor_input(record, features)
    if not is_valid or arr is None:
        return {
            "status": "REJECTED",
            "message": msg,
            "error_mse": None,
            "prediction": None,
            "label": "GEÇERSİZ GİRDİ",
        }

    scaled = scaler.transform(arr)
    recon = model.predict(scaled, verbose=0)
    mse_err = float(np.mean(np.square(scaled - recon), axis=1)[0])
    pred = int(mse_err > threshold)
    label = "ANOMALİ (1)" if pred == 1 else "NORMAL (0)"
    return {
        "status": "OK",
        "message": "Tahmin başarılı.",
        "error_mse": mse_err,
        "prediction": pred,
        "label": label,
    }


def run_validation_scenarios(
    model: Any,
    scaler: Any,
    threshold: float,
    features: list[str] = SENSOR_FEATURES,
) -> list[dict[str, Any]]:
    """Quizde zorunlu tutulan 8 sistem doğrulama senaryosunu çalıştırır ve raporlar."""
    print("\n" + "=" * 70)
    print("FAZ 6: SİSTEM DOĞRULAMA TESTLERİ (8 ZORUNLU SENARYO)")
    print("=" * 70)
    print(f"Kullanılan Anomali Eşiği (Threshold): {threshold:.6f}\n")

    scenarios: list[tuple[str, dict[str, Any]]] = [
        (
            "1. Normal çalışma değerleri",
            {
                "Temperature": 50.0,
                "Vibration": 0.8,
                "Pressure": 3.5,
                "Motor_RPM": 1400.0,
                "Current": 10.0,
                "Working_Hours": 12.0,
            },
        ),
        (
            "2. Aşırı sıcaklık (Temp=105)",
            {
                "Temperature": 105.0,
                "Vibration": 0.8,
                "Pressure": 3.5,
                "Motor_RPM": 1400.0,
                "Current": 10.0,
                "Working_Hours": 12.0,
            },
        ),
        (
            "3. Yüksek titreşim (Vib=5.5)",
            {
                "Temperature": 50.0,
                "Vibration": 5.5,
                "Pressure": 3.5,
                "Motor_RPM": 1400.0,
                "Current": 10.0,
                "Working_Hours": 12.0,
            },
        ),
        (
            "4. Negatif motor devri (RPM=-500)",
            {
                "Temperature": 50.0,
                "Vibration": 0.8,
                "Pressure": 3.5,
                "Motor_RPM": -500.0,
                "Current": 10.0,
                "Working_Hours": 12.0,
            },
        ),
        (
            "5. Eksik sensör bilgisi (Pressure=None)",
            {
                "Temperature": 50.0,
                "Vibration": 0.8,
                "Pressure": None,
                "Motor_RPM": 1400.0,
                "Current": 10.0,
                "Working_Hours": 12.0,
            },
        ),
        (
            "6. Sayısal sensör alanına metin girilmesi (Temp='yüksek')",
            {
                "Temperature": "yüksek",
                "Vibration": 0.8,
                "Pressure": 3.5,
                "Motor_RPM": 1400.0,
                "Current": 10.0,
                "Working_Hours": 12.0,
            },
        ),
        (
            "7. Sensör değerlerinin tamamının sıfır olması",
            {
                "Temperature": 0.0,
                "Vibration": 0.0,
                "Pressure": 0.0,
                "Motor_RPM": 0.0,
                "Current": 0.0,
                "Working_Hours": 0.0,
            },
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, payload in scenarios:
        res = predict_single_record(payload, model, scaler, threshold, features)
        results.append({"scenario": name, **res})
        if res["status"] == "OK":
            print(
                f"[{name}]\n"
                f"  Durum: {res['status']} | Tahmin: {res['label']} | "
                f"MSE Hatası: {res['error_mse']:.6f}"
            )
        else:
            print(f"[{name}]\n  Durum: {res['status']} | {res['message']}")

    # Senaryo 8: Aynı sensörler, farklı Maintenance_Note ve Archived_Task
    machine_1 = {
        "Record_ID": "REC-9001",
        "Machine_ID": "MCH-01",
        "Temperature": 52.0,
        "Vibration": 0.75,
        "Pressure": 3.4,
        "Motor_RPM": 1450.0,
        "Current": 9.8,
        "Working_Hours": 10.0,
        "Maintenance_Note": "A-101: Rulman bakımı planlandı.",
        "Archived_Task": "A-102: NLP metin analizi (kapsam dışı).",
    }
    machine_2 = {
        "Record_ID": "REC-9002",
        "Machine_ID": "MCH-09",
        "Temperature": 52.0,
        "Vibration": 0.75,
        "Pressure": 3.4,
        "Motor_RPM": 1450.0,
        "Current": 9.8,
        "Working_Hours": 10.0,
        "Maintenance_Note": "A-107: Termal kontrol yapıldı.",
        "Archived_Task": "A-108: Yemek menüsü planlaması (kapsam dışı).",
    }

    res_m1 = predict_single_record(machine_1, model, scaler, threshold, features)
    res_m2 = predict_single_record(machine_2, model, scaler, threshold, features)
    identical = (
        res_m1["prediction"] == res_m2["prediction"]
        and res_m1["error_mse"] is not None
        and res_m2["error_mse"] is not None
        and bool(np.isclose(res_m1["error_mse"], res_m2["error_mse"], atol=1e-12))
    )

    print(
        "\n[8. Sensör değerleri aynı, bakım ve arşiv kayıtları farklı iki makine]\n"
        f"  Makine 1 (MCH-01): {res_m1['label']} | MSE={res_m1['error_mse']:.8f}\n"
        f"  Makine 2 (MCH-09): {res_m2['label']} | MSE={res_m2['error_mse']:.8f}\n"
        f"  Sonuçlar Birebir Eşit mi?: {identical} "
        "(Metin/kimlik sütunları modele verilmediği için çıktı tamamen aynıdır.)"
    )
    results.append(
        {
            "scenario": "8. Aynı sensörler, farklı bakım/arşiv metinleri",
            "status": "OK" if identical else "MISMATCH",
            "error_mse": res_m1["error_mse"],
            "prediction": res_m1["prediction"],
            "label": res_m1["label"],
            "identical": identical,
        }
    )

    return results
