# Faz 3: Autoencoder Mimarisi ve Parametre Hesabı

## Hedef (15 Puan)
Quizde belirtilen katman yapılarına uygun Autoencoder modelini oluşturmak, toplam parametre sayısını matematiksel olarak hesaplamak ve `model.summary()` çıktısıyla doğrulamak.

## Katman Yapısı
- **Giriş Katmanı:** 6 nöron (`Input(shape=(6,))`)
- **Encoder:**
  - `Dense(64, activation='relu')`
  - `Dense(32, activation='relu')`
  - `Dense(16, activation='relu')`
- **Bottleneck:**
  - `Dense(3, activation='relu')`
- **Decoder:**
  - `Dense(16, activation='relu')`
  - `Dense(32, activation='relu')`
  - `Dense(64, activation='relu')`
- **Çıkış Katmanı:**
  - `Dense(6, activation='linear')` *(StandardScaler için `linear`; MinMaxScaler kullanırsanız `sigmoid`)*

## Matematiksel Parametre Hesabı
Formül: $\text{Parametre} = (\text{Giriş Nöron} \times \text{Çıkış Nöron}) + \text{Bias}$

| Katman | Hesaplama | Parametre Sayısı |
| :--- | :--- | :---: |
| Dense 64 (Encoder) | (6 × 64) + 64 | 448 |
| Dense 32 (Encoder) | (64 × 32) + 32 | 2.080 |
| Dense 16 (Encoder) | (32 × 16) + 16 | 528 |
| Bottleneck 3 | (16 × 3) + 3 | 51 |
| Dense 16 (Decoder) | (3 × 16) + 16 | 64 |
| Dense 32 (Decoder) | (16 × 32) + 32 | 544 |
| Dense 64 (Decoder) | (32 × 64) + 64 | 2.112 |
| Çıkış Dense 6 | (64 × 6) + 6 | 390 |
| **TOPLAM** | | **6.217** |

## Antigravity Prompt'u
```text
Şimdi Faz 3'ü uygula: TensorFlow/Keras kullanarak belirtilen Autoencoder mimarisini oluşturan `build_autoencoder(input_dim=6)` fonksiyonunu yaz.
- Encoder: Dense(64, relu) -> Dense(32, relu) -> Dense(16, relu)
- Bottleneck: Dense(3, relu)
- Decoder: Dense(16, relu) -> Dense(32, relu) -> Dense(64, relu) -> Dense(6, linear)
- `model.summary()` çıktısını ekrana yazdır ve toplam parametre sayısının matematiksel olarak hesaplanan 6.217 ile birebir eşleştiğini doğrula (assert model.count_params() == 6217).
```
