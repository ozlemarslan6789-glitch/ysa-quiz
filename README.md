# Endüstriyel Makine Anomali Tespit Sistemi (Autoencoder)

Bu proje, **Bartın Üniversitesi / Bartın MYO Uygulamalı Quiz** yönergeleri doğrultusunda geliştirilmiş, denetimsiz (unsupervised) **Derin Autoencoder** tabanlı bir endüstriyel sensör anomali tespit sistemidir.

---

## Proje Yapısı

- `generate_data.py` — 1.500 normal + 150 anomalili (3 farklı arıza senaryosu) toplam 1.650 kayıtlık `factory_dataset.csv` veri setini üretir.
- `preprocess.py` — 6 sensör sütununu seçer, veriyi %70/%10/%20 (+ anomaliler testte) olarak böler ve yalnızca eğitim verisine `StandardScaler` uygular.
- `train_and_evaluate.py` — 6.217 parametreli Autoencoder mimarisini kurar; aynı başlangıç ağırlıklarıyla Model A (MSE), Model B (MAE) ve Model C (Huber `delta=1.0`) modellerini eğitir, değerlendirir, grafikleri/sonuçları kaydeder ve en iyi modeli dışa aktarır.
- `validation.py` — Girdi doğrulama (`validate_sensor_input`) ve 8 zorunlu sistem doğrulama senaryosunu içerir.
- `predict.py` — Kaydedilen `anomaly_model.keras`, `scaler.pkl` ve `config.json` dosyalarını yükleyerek yeniden eğitim yapmadan tahmin ve 8 doğrulama testini çalıştırır.
- `factory_dataset.csv` — Üretilen sentetik veri seti (1.650 satır).
- `results.csv` — 3 modelin performans ve süre karşılaştırma tablosu.
- `anomaly_model.keras`, `scaler.pkl`, `config.json` — En iyi model ve ön işleme/eşik meta verileri.
- `plots/` — Eğitim/doğrulama kayıp grafiği (`training_loss_comparison.png`) ve 3 modele ait Confusion Matrix grafikleri (`cm_model_a.png`, `cm_model_b.png`, `cm_model_c.png`).

---

## Kurulum ve Çalıştırma

```powershell
# 1. Veri setini oluştur
.\.venv\Scripts\python.exe generate_data.py

# 2. Modelleri eğit, değerlendir, kaydet ve test et
.\.venv\Scripts\python.exe train_and_evaluate.py

# 3. Kaydedilen model ile bağımsız tahmin ve doğrulama testlerini çalıştır
.\.venv\Scripts\python.exe predict.py
```

---

## Deney Sonuçları (`results.csv`)

| Model | Loss Function | Accuracy | Precision | Recall | F1-Score | Test MSE | Test MAE | Val MSE | Threshold (95%) | Süre (sn) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A (MSE)** | `MSE` | **0.9756** | **0.9317** | **1.0000** | **0.9646** | **2.336446** | 0.990048 | **0.477643** | 1.107105 | 2.404 |
| **Model B (MAE)** | `MAE` | 0.9622 | 0.9030 | 0.9933 | 0.9460 | 3.261435 | **0.945476** | 0.572148 | 1.233318 | 2.274 |
| **Model C (Huber)** | `Huber(delta=1.0)` | 0.9733 | 0.9259 | 1.0000 | 0.9615 | 2.703156 | 1.031502 | 0.532685 | 1.160674 | 2.237 |

### Grafikler
- Eğitim ve Doğrulama Kayıp Eğrileri: [`plots/training_loss_comparison.png`](plots/training_loss_comparison.png)
- Confusion Matrix Grafikleri: [`plots/cm_model_a.png`](plots/cm_model_a.png), [`plots/cm_model_b.png`](plots/cm_model_b.png), [`plots/cm_model_c.png`](plots/cm_model_c.png)

---

## Teknik Değerlendirme (7 Quiz Sorusu)

### 1. Autoencoder mimarisinde Bottleneck katmanının görevi nedir?
Bottleneck (`Dense(3, activation='relu')`) katmanı, 6 boyutlu giriş verisini daha düşük boyutlu (3 nöronlu) gizli bir temsile (latent space) sıkıştırır. Bu bilgi darboğazı sayesinde model, veriyi birebir ezberlemek yerine normal çalışma düzenine ait temel örüntüleri ve sensörler arası ilişkileri öğrenmek zorunda kalır. Anomalili veriler bu normal temsile uymadığı için Decoder çıkışında yüksek yeniden oluşturma hatası üretir.

### 2. MSE, MAE ve Huber Loss arasındaki fark nedir?
- **MSE (Mean Squared Error):** Hataların karesini alır. Büyük sapmaları karesel olarak daha sert cezalandırır; bu sayede belirgin sensör anomalilerine karşı oldukça hassastır.
- **MAE (Mean Absolute Error):** Hataların mutlak değerini alır. Tüm sapmalara doğrusal ceza uygular ve aykırı değerlere karşı MSE'ye kıyasla daha dayanıklıdır (robust).
- **Huber Loss (`delta=1.0`):** `|hata| <= delta` iken MSE gibi karesel, `|hata| > delta` iken MAE gibi doğrusal davranır. Hem küçük hatalarda pürüzsüz gradyan sağlar hem de aşırı uç değerlerin eğitimi bozmasını sınırlar.

### 3. Hangi kayıp fonksiyonu sizin deneyinizde daha başarılı olmuştur?
Deneyimizde **Model A (MSE)** en başarılı model olmuştur. Doğrulama kümesindeki ortalama MSE yeniden oluşturma hatası en düşük değerdedir (`0.477643`). Test kümesinde de **Accuracy = `0.9756`**, **Precision = `0.9317`**, **Recall = `1.0000`** ve **F1-Score = `0.9646`** ile hem Model C'nin (`F1 = 0.9615`) hem de Model B'nin (`F1 = 0.9460`) önünde yer almıştır.

### 4. Üç modelin toplam iterasyon sayısı kaçtır?
Eğitim kümesi 1.050 normal kayıttan oluşmaktadır ve `batch_size = 32` kullanılmıştır:
- Epoch başına iterasyon: $\lceil 1050 / 32 \rceil = 33$ iterasyon
- Model başına toplam iterasyon (20 epoch): $33 \times 20 = 660$ iterasyon
- **Üç model toplam iterasyon:** $660 \times 3 = \mathbf{1.980}$ **iterasyon**

### 5. Veri setindeki hangi sütunlar model dışında bırakılmıştır? Neden?
Model yalnızca 6 sayısal sensör özelliğinden (`Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`) öğrenmiştir. Dışarıda bırakılan sütunlar:
- `Record_ID`: Benzersiz kayıt kimliğidir; fiziksel bir ölçüm değildir.
- `Machine_ID`: Kategorik makine kimliğidir; modelin genelleme yerine makine ID'sini ezberlemesine yol açabilir.
- `Is_Anomaly`: Hedef etikettir; Autoencoder denetimsiz (unsupervised) eğitildiği için girdi olarak verilemez, yalnızca test değerlendirmesinde kullanılır.
- `Maintenance_Note` ve `Archived_Task`: Serbest metin/arşiv alanlarıdır; proje kapsamı dışındaki çeldirici görevleri içerir ve sensör fiziğini temsil etmez.

### 6. Fabrika arşivindeki teknik gereksinimlerden hangileri mevcut projeye uygun değildir?
Fabrika arşivindeki şu 5 kayıt mevcut proje kapsamı dışındadır (tuzak/çeldirici maddeler):
- **A-102:** Bakım notları üzerinde NLP metin madenciliği
- **A-104:** Personel devam takip sistemi UI güncellemesi
- **A-105:** Softmax / Crossentropy ile 2 sınıflı eski sınıflandırma ayarı (mevcut proje denetimsiz Autoencoder ve MSE/MAE/Huber kullanmaktadır)
- **A-106:** Aylık ürün satış tahmini
- **A-108:** Fabrika yemekhanesi haftalık yemek menüsü düzenlemesi

### 7. Anomali eşik değeri yükseltildiğinde sistemin davranışı nasıl değişir?
Eşik değeri (ör. 95. yüzdelikten 99. yüzdeliğe) yükseltildiğinde model yalnızca çok yüksek yeniden oluşturma hatasına sahip kayıtları anomali olarak işaretler. Bunun sonucunda:
- **Yanlış alarmlar (False Positive) azalır**, dolayısıyla **Precision artar**.
- Ancak hafif veya sınırda kalan gerçek arızalar normal kabul edilebileceğinden **kaçan arıza sayısı (False Negative) artar** ve **Recall düşer**.
