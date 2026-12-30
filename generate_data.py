"""Faz 1: Sentetik Endüstriyel Sensör Veri Seti Oluşturma (factory_dataset.csv)."""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_NORMAL = 1500
N_ANOMALY_PER_SCENARIO = 50
N_SCENARIOS = 3
N_TOTAL = N_NORMAL + (N_ANOMALY_PER_SCENARIO * N_SCENARIOS)  # 1650

ARCHIVE_TEXTS = [
    "A-101: Yüksek titreşim ve mekanik gevşeklik kontrolü (rulman/mil bakımı).",
    "A-102: Bakım notları üzerinde NLP metin madenciliği (kapsam dışı arşiv).",
    "A-103: Periyodik sensör kalibrasyonu ve genel hat kontrolü.",
    "A-104: Personel devam takip sistemi arayüz (UI) güncellemesi (kapsam dışı).",
    "A-105: Softmax/Crossentropy 2 sınıflı eski sınıflandırma ayarı (kapsam dışı).",
    "A-106: Aylık ürün satış tahmini ve talep planlaması (kapsam dışı).",
    "A-107: Aşırı ısınma ve yüksek akım koruması / termal kontrol.",
    "A-108: Fabrika yemekhanesi haftalık yemek menüsü düzenlemesi (kapsam dışı).",
]

NORMAL_NOTES = [
    "Rutin vardiya kontrolü tamamlandı; değerler normal aralıkta.",
    "A-103: Periyodik sensör kalibrasyonu onaylandı.",
    "Önleyici bakım sonrası normal çalışma gözlemlendi.",
    "Vardiya devri: tüm hat parametreleri stabil.",
]


def _generate_normal_features(rng: np.random.Generator, count: int) -> dict[str, np.ndarray]:
    """Normal çalışma aralıklarında sensör verileri üretir."""
    return {
        "Temperature": rng.uniform(35.0, 65.0, count),
        "Vibration": rng.uniform(0.1, 1.5, count),
        "Pressure": rng.uniform(2.0, 5.0, count),
        "Motor_RPM": rng.uniform(1000.0, 1800.0, count),
        "Current": rng.uniform(5.0, 15.0, count),
        "Working_Hours": rng.uniform(1.0, 24.0, count),
    }


def generate_dataset(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """1.500 normal ve 150 anomalili (3 senaryo) toplam 1.650 kayıt üretir."""
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # 1. Normal kayıtlar (1.500)
    normal_data = _generate_normal_features(rng, N_NORMAL)
    df_normal = pd.DataFrame(normal_data)
    df_normal["Is_Anomaly"] = 0
    df_normal["Maintenance_Note"] = rng.choice(NORMAL_NOTES, size=N_NORMAL)

    # 2. Anomali Senaryosu 1: Aşırı Isınma (80-110) ve Yüksek Akım (18-30) (A-107)
    s1 = _generate_normal_features(rng, N_ANOMALY_PER_SCENARIO)
    s1["Temperature"] = rng.uniform(80.0, 110.0, N_ANOMALY_PER_SCENARIO)
    s1["Current"] = rng.uniform(18.0, 30.0, N_ANOMALY_PER_SCENARIO)
    df_s1 = pd.DataFrame(s1)
    df_s1["Is_Anomaly"] = 1
    df_s1["Maintenance_Note"] = "A-107: Aşırı ısınma ve yüksek akım uyarısı tespit edildi."

    # 3. Anomali Senaryosu 2: Yüksek Titreşim / Mekanik Gevşeklik (2.5-6.0) (A-101)
    s2 = _generate_normal_features(rng, N_ANOMALY_PER_SCENARIO)
    s2["Vibration"] = rng.uniform(2.5, 6.0, N_ANOMALY_PER_SCENARIO)
    df_s2 = pd.DataFrame(s2)
    df_s2["Is_Anomaly"] = 1
    df_s2["Maintenance_Note"] = "A-101: Yüksek titreşim ve mekanik gevşeklik bildirimi."

    # 4. Anomali Senaryosu 3: Basınç Düşüşü (0.5-1.5) ve Aşırı Motor Devri (2000-2600)
    s3 = _generate_normal_features(rng, N_ANOMALY_PER_SCENARIO)
    s3["Pressure"] = rng.uniform(0.5, 1.5, N_ANOMALY_PER_SCENARIO)
    s3["Motor_RPM"] = rng.uniform(2000.0, 2600.0, N_ANOMALY_PER_SCENARIO)
    df_s3 = pd.DataFrame(s3)
    df_s3["Is_Anomaly"] = 1
    df_s3["Maintenance_Note"] = "Basınç düşüşü ve aşırı motor devri tespit edildi."

    # Tüm kayıtları birleştir ve karıştır
    df = pd.concat([df_normal, df_s1, df_s2, df_s3], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Kimlik ve arşiv sütunlarını ekle
    df["Record_ID"] = [f"REC-{i:04d}" for i in range(1, len(df) + 1)]
    machines = [f"MCH-{i:02d}" for i in range(1, 11)]
    df["Machine_ID"] = rng.choice(machines, size=len(df))
    df["Archived_Task"] = [ARCHIVE_TEXTS[i % len(ARCHIVE_TEXTS)] for i in range(len(df))]

    # Sayısal sütunları okunabilir ondalık hassasiyete yuvarla
    for col in ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]:
        df[col] = df[col].round(3)

    column_order = [
        "Record_ID",
        "Machine_ID",
        "Temperature",
        "Vibration",
        "Pressure",
        "Motor_RPM",
        "Current",
        "Working_Hours",
        "Is_Anomaly",
        "Maintenance_Note",
        "Archived_Task",
    ]
    return df[column_order]


def main() -> None:
    df = generate_dataset(RANDOM_SEED)
    output_path = "factory_dataset.csv"
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"Veri seti '{output_path}' olarak kaydedildi.")
    print(f"Toplam satır sayısı: {len(df)}")
    print("\nAnomali dağılımı (Is_Anomaly):")
    print(df["Is_Anomaly"].value_counts().sort_index())
    print("\nİlk 5 satır:")
    print(df.head(5).to_string())


if __name__ == "__main__":
    main()
