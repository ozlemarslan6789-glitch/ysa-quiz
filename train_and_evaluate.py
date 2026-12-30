"""Faz 3, 4, 5, 6, 7: Autoencoder Mimarisi, Kayıp Deneyleri, Analiz, Testler ve Kayıt."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from preprocess import SENSOR_FEATURES, load_and_preprocess
from validation import run_validation_scenarios

RANDOM_SEED = 42
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
THRESHOLD_PERCENTILE = 95.0
PLOTS_DIR = Path("plots")


def build_autoencoder(input_dim: int = 6) -> tf.keras.Model:
    """Quiz mimarisine uygun 6.217 parametreli Autoencoder modelini oluşturur."""
    inputs = tf.keras.Input(shape=(input_dim,), name="sensor_input")
    # Encoder
    x = tf.keras.layers.Dense(64, activation="relu", name="enc_dense_64")(inputs)
    x = tf.keras.layers.Dense(32, activation="relu", name="enc_dense_32")(x)
    x = tf.keras.layers.Dense(16, activation="relu", name="enc_dense_16")(x)
    # Bottleneck
    bottleneck = tf.keras.layers.Dense(3, activation="relu", name="bottleneck_3")(x)
    # Decoder
    x = tf.keras.layers.Dense(16, activation="relu", name="dec_dense_16")(bottleneck)
    x = tf.keras.layers.Dense(32, activation="relu", name="dec_dense_32")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="dec_dense_64")(x)
    outputs = tf.keras.layers.Dense(input_dim, activation="linear", name="recon_output")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="Industrial_Autoencoder")


def compute_mse_errors(x_true: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    """Ortak yeniden oluşturma hatası (örnek bazlı MSE) hesaplar."""
    return np.mean(np.square(x_true - x_pred), axis=1)


def plot_training_losses(histories: dict[str, dict[str, list[float]]], out_path: Path) -> None:
    """3 modelin eğitim ve doğrulama kayıp eğrilerini tek grafikte kaydeder."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    epochs_range = range(1, EPOCHS + 1)

    for ax, (model_name, hist) in zip(axes, histories.items()):
        ax.plot(epochs_range, hist["loss"], label="Eğitim Kaybı (Train)", linewidth=2)
        ax.plot(epochs_range, hist["val_loss"], label="Doğrulama Kaybı (Val)", linewidth=2, linestyle="--")
        ax.set_title(model_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Kayıp (Loss)")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.suptitle("Kayıp Fonksiyonlarına Göre Eğitim ve Doğrulama Eğrileri", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """Tek bir model için Confusion Matrix grafiği çizer ve kaydeder."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal (0)", "Anomali (1)"],
        yticklabels=["Normal (0)", "Anomali (1)"],
        ax=ax,
    )
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Tahmin Edilen")
    ax.set_ylabel("Gerçek Değer")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Faz 2: Veri Ön İşleme
    data = load_and_preprocess("factory_dataset.csv", random_state=RANDOM_SEED, verbose=True)
    X_train: np.ndarray = data["X_train"]
    X_val: np.ndarray = data["X_val"]
    X_test: np.ndarray = data["X_test"]
    y_test: np.ndarray = data["y_test"]
    scaler = data["scaler"]

    # Faz 3: Autoencoder Mimarisi ve 6.217 Parametre Doğrulaması
    print("\n" + "=" * 70)
    print("FAZ 3: AUTOENCODER MİMARİSİ VE PARAMETRE DOĞRULAMASI")
    print("=" * 70)
    model_a = build_autoencoder(input_dim=len(SENSOR_FEATURES))
    model_a.summary()
    total_params = model_a.count_params()
    assert total_params == 6217, f"Beklenen parametre sayısı 6217, bulunan {total_params}"
    print(f"\nDoğrulama başarılı: model.count_params() == {total_params}")

    # Faz 4: Kayıp Fonksiyonu Deneyleri (Model A, B, C)
    print("\n" + "=" * 70)
    print("FAZ 4: KAYIP FONKSİYONU DENEYLERİ (Aynı Başlangıç Ağırlıkları)")
    print("=" * 70)
    initial_weights = model_a.get_weights()

    experiments = [
        {
            "key": "model_a",
            "name": "Model A (MSE)",
            "loss_name": "MSE",
            "loss_fn": tf.keras.losses.MeanSquaredError(),
            "cm_path": PLOTS_DIR / "cm_model_a.png",
        },
        {
            "key": "model_b",
            "name": "Model B (MAE)",
            "loss_name": "MAE",
            "loss_fn": tf.keras.losses.MeanAbsoluteError(),
            "cm_path": PLOTS_DIR / "cm_model_b.png",
        },
        {
            "key": "model_c",
            "name": "Model C (Huber delta=1.0)",
            "loss_name": "Huber(delta=1.0)",
            "loss_fn": tf.keras.losses.Huber(delta=1.0),
            "cm_path": PLOTS_DIR / "cm_model_c.png",
        },
    ]

    trained_models: dict[str, tf.keras.Model] = {}
    histories: dict[str, dict[str, list[float]]] = {}
    results_rows: list[dict[str, object]] = []

    for exp in experiments:
        model = model_a if exp["key"] == "model_a" else build_autoencoder(input_dim=len(SENSOR_FEATURES))
        model.set_weights(initial_weights)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss=exp["loss_fn"],
        )

        start_time = time.time()
        history = model.fit(
            X_train,
            X_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_data=(X_val, X_val),
            shuffle=True,
            verbose=0,
        )
        train_time = time.time() - start_time

        final_train_loss = float(history.history["loss"][-1])
        final_val_loss = float(history.history["val_loss"][-1])
        print(
            f"{exp['name']:<28} | Son Train Loss: {final_train_loss:.6f} | "
            f"Son Val Loss: {final_val_loss:.6f} | Süre: {train_time:.3f} sn"
        )

        trained_models[exp["key"]] = model
        histories[exp["name"]] = history.history

        # Faz 5: Doğrulama hatası -> %95 eşik -> Test tahmini & metrikler
        val_pred = model.predict(X_val, verbose=0)
        val_errors = compute_mse_errors(X_val, val_pred)
        mean_val_mse = float(np.mean(val_errors))
        threshold = float(np.percentile(val_errors, THRESHOLD_PERCENTILE))

        test_pred_recon = model.predict(X_test, verbose=0)
        test_errors = compute_mse_errors(X_test, test_pred_recon)
        y_pred = (test_errors > threshold).astype(int)

        test_mse = float(np.mean(np.square(X_test - test_pred_recon)))
        test_mae = float(np.mean(np.abs(X_test - test_pred_recon)))

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))

        plot_confusion_matrix(
            y_test,
            y_pred,
            f"Confusion Matrix - {exp['name']}",
            exp["cm_path"],
        )

        results_rows.append(
            {
                "Model": exp["name"],
                "Loss_Function": exp["loss_name"],
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1_Score": round(f1, 4),
                "Test_MSE": round(test_mse, 6),
                "Test_MAE": round(test_mae, 6),
                "Val_MSE": round(mean_val_mse, 6),
                "Threshold_95pct": round(threshold, 6),
                "Train_Time_Sec": round(train_time, 3),
                "_key": exp["key"],
            }
        )

    plot_training_losses(histories, PLOTS_DIR / "training_loss_comparison.png")

    # Faz 5: results.csv ve Markdown tablo
    print("\n" + "=" * 70)
    print("FAZ 5: ANOMALİ TESPİTİ VE PERFORMANS KARŞILAŞTIRMASI")
    print("=" * 70)
    df_results = pd.DataFrame(results_rows)
    df_export = df_results.drop(columns=["_key"])
    df_export.to_csv("results.csv", index=False, encoding="utf-8")

    print("\nMarkdown Karşılaştırma Tablosu:")
    headers = list(df_export.columns)
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df_export.iterrows():
        print("| " + " | ".join(str(row[h]) for h in headers) + " |")

    print(
        "\nKayıp Fonksiyonu Yorumu: MSE büyük yeniden oluşturma hatalarını karesel olarak "
        "cezalandırırken, MAE doğrusal ceza uygular ve aykırı değerlere karşı daha dayanıklıdır; "
        "Huber Loss (delta=1.0) ise küçük hatalarda MSE, büyük hatalarda MAE gibi davranarak "
        "ikisi arasında dengeli bir öğrenme sağlar."
    )

    # Faz 7: En iyi modeli seç (en düşük Val_MSE), kaydet ve np.allclose ile doğrula
    print("\n" + "=" * 70)
    print("FAZ 7: EN İYİ MODELİ KAYDETME VE YENİDEN YÜKLEME DOĞRULAMASI")
    print("=" * 70)
    best_row = df_results.loc[df_results["Val_MSE"].idxmin()]
    best_key = str(best_row["_key"])
    best_model = trained_models[best_key]
    best_threshold = float(best_row["Threshold_95pct"])

    # Eşik değerini tam hassasiyetle yeniden al
    best_val_errors = compute_mse_errors(X_val, best_model.predict(X_val, verbose=0))
    exact_threshold = float(np.percentile(best_val_errors, THRESHOLD_PERCENTILE))

    best_model.save("anomaly_model.keras")
    joblib.dump(scaler, "scaler.pkl")

    config_data = {
        "best_model_name": str(best_row["Model"]),
        "loss_function": str(best_row["Loss_Function"]),
        "threshold": exact_threshold,
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "error_metric": "MSE",
        "features": SENSOR_FEATURES,
        "val_mse": float(np.mean(best_val_errors)),
    }
    with open("config.json", "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2, ensure_ascii=False)

    print(f"En iyi model (en düşük Val MSE): {config_data['best_model_name']}")
    print("Kaydedilen dosyalar: anomaly_model.keras, scaler.pkl, config.json")

    preds_before = best_model.predict(X_test, verbose=0)
    reloaded_model = tf.keras.models.load_model("anomaly_model.keras")
    preds_after = reloaded_model.predict(X_test, verbose=0)

    is_close = bool(np.allclose(preds_before, preds_after, atol=1e-6))
    assert is_close, "Kaydetme öncesi ve sonrası tahminler eşleşmiyor!"
    print(f"Yeniden yükleme doğrulaması (np.allclose): {is_close}")

    # Faz 6: 8 Zorunlu Doğrulama Testi
    run_validation_scenarios(reloaded_model, scaler, exact_threshold, SENSOR_FEATURES)


if __name__ == "__main__":
    main()
