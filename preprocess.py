"""Faz 2: Veri Ön İşleme Modülü (Sütun Seçimi, Veri Bölme ve Ölçeklendirme)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SENSOR_FEATURES: list[str] = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
]

EXCLUDED_COLUMNS_REASONS: dict[str, str] = {
    "Record_ID": "Benzersiz kayıt kimliğidir; fiziksel bir sensör ölçümü değildir.",
    "Machine_ID": "Kategorik makine kimliğidir; modelin genelleme yerine ezberlemesine yol açabilir.",
    "Is_Anomaly": "Hedef etikettir; Autoencoder denetimsiz (unsupervised) eğitildiği için girdi olarak verilmez, yalnızca test değerlendirmesinde kullanılır.",
    "Maintenance_Note": "Serbest bakım metin alanıdır; sayısal sensör verisi değildir ve kapsam dışı/çeldirici notlar içerebilir.",
    "Archived_Task": "Arşiv görev metin alanıdır; proje kapsamı dışındaki çeldirici kayıtları (A-102 NLP, A-104 UI, A-105 Softmax, A-106 Satış, A-108 Yemek menüsü) içerir.",
}


def load_and_preprocess(
    csv_path: str = "factory_dataset.csv",
    random_state: int = 42,
    verbose: bool = True,
) -> dict[str, object]:
    """Veri setini yükler, 6 sensör sütununu seçer, böler ve StandardScaler ile ölçekler."""
    df = pd.read_csv(csv_path)

    if verbose:
        print("=== Faz 2: Veri Ön İşleme ===")
        print(f"Seçilen sensör sütunları ({len(SENSOR_FEATURES)} adet): {SENSOR_FEATURES}")
        print("\nModel dışında bırakılan sütunlar ve nedenleri:")
        for col, reason in EXCLUDED_COLUMNS_REASONS.items():
            print(f"  - {col}: {reason}")

    # Normal (0) ve Anomali (1) kayıtları ayır
    df_normal = df[df["Is_Anomaly"] == 0].copy()
    df_anomaly = df[df["Is_Anomaly"] == 1].copy()

    X_normal = df_normal[SENSOR_FEATURES].to_numpy(dtype=np.float32)
    X_anomaly = df_anomaly[SENSOR_FEATURES].to_numpy(dtype=np.float32)

    # Normal kayıtları %70 Eğitim (1050), %10 Doğrulama (150), %20 Test (300) olarak böl
    X_train_raw, X_temp_raw = train_test_split(
        X_normal, test_size=0.30, random_state=random_state, shuffle=True
    )
    # Kalan %30'u 1:2 oranında böl -> %10 doğrulama, %20 test
    X_val_raw, X_test_norm_raw = train_test_split(
        X_temp_raw, test_size=(2.0 / 3.0), random_state=random_state, shuffle=True
    )

    # Anomalilerin tamamını sadece test kümesine ekle (Toplam test: 300 normal + 150 anomali = 450)
    X_test_raw = np.vstack([X_test_norm_raw, X_anomaly])
    y_test = np.concatenate(
        [
            np.zeros(len(X_test_norm_raw), dtype=np.int32),
            np.ones(len(X_anomaly), dtype=np.int32),
        ]
    )

    # StandardScaler: Veri sızıntısını önlemek için fit_transform sadece X_train üzerinde!
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    if verbose:
        print("\nVeri Bölme ve Ölçeklendirme Özeti:")
        print(f"  - Normal Eğitim (X_train) girdi boyutu : {X_train.shape}")
        print(f"  - Normal Eğitim (hedef == girdi) boyutu: {X_train.shape}")
        print(f"  - Normal Doğrulama (X_val) boyutu      : {X_val.shape}")
        print(
            f"  - Test (X_test) boyutu                 : {X_test.shape} "
            f"(Normal: {len(X_test_norm_raw)}, Anomali: {len(X_anomaly)})"
        )
        print(f"  - Test etiket (y_test) boyutu          : {y_test.shape}")

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "features": SENSOR_FEATURES,
    }


if __name__ == "__main__":
    load_and_preprocess()
