# Faz 4: Kayıp Fonksiyonu Deneyleri (Model A, B, C)

## Hedef (20 Puan)
Aynı mimariye ve **birebir aynı başlangıç ağırlıklarına** sahip üç bağımsız Autoencoder modelini farklı kayıp fonksiyonlarıyla eğitmek ve süre/kayıp değerlerini kaydetmek.

## Modeller
| Model | Kayıp Fonksiyonu | Detay |
| :--- | :--- | :--- |
| **Model A** | MSE | `tf.keras.losses.MeanSquaredError()` |
| **Model B** | MAE | `tf.keras.losses.MeanAbsoluteError()` |
| **Model C** | Huber Loss | `tf.keras.losses.Huber(delta=1.0)` *(delta=1.0 belirtilmelidir)* |

## Ortak Eğitim Parametreleri
- **Optimizer:** `Adam(learning_rate=0.001)`
- **Epoch:** `20`
- **Batch size:** `32`
- **Veri:** Aynı `X_train` (girdi ve hedef) ve `X_val` (doğrulama).

> **İterasyon Hesabı (README Sorusu 4 için):**  
> `1.050 / 32 = 32.81 -> epoch başı 33 iterasyon`  
> `33 × 20 epoch = 660 iterasyon / model`  
> `3 model toplam = 1.980 iterasyon`

## Antigravity Prompt'u
```text
Şimdi Faz 4'ü uygula:
- İlk modeli oluşturduktan sonra ağırlıklarını `initial_weights = model_a.get_weights()` ile kaydet.
- Model A (MSE), Model B (MAE) ve Model C (Huber(delta=1.0)) olmak üzere 3 bağımsız model oluştur ve her birine `set_weights(initial_weights)` ile aynı başlangıç ağırlıklarını yükle.
- Hepsi için Optimizer=Adam(learning_rate=0.001), epochs=20, batch_size=32 ve aynı X_train/X_val verilerini kullan.
- `time.time()` kullanarak her modelin eğitim süresini ölç.
- Eğitim ve doğrulama kayıp grafiklerini `plots/training_loss_comparison.png` olarak kaydet.
- Her modelin son eğitim kaybı, doğrulama kaybı ve eğitim süresini ekrana yazdır.
```
