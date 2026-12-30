# Faz 2: Veri Ön İşleme

## Hedef (10 Puan)
Modelin sadece anlamlı sensör verilerinden öğrenmesini sağlamak, veri sızıntısını (data leakage) önlemek ve veriyi eğitim/doğrulama/test kümelerine doğru şekilde bölmek.

## Gereksinimler
1. **Model için gerekli sütunlar (6 adet):**
   `Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`
2. **Model dışında bırakılacak sütunlar ve nedenleri:**
   - `Record_ID`: Benzersiz kayıt kimliğidir; fiziksel bir ölçüm değildir.
   - `Machine_ID`: Kategorik kimlik bilgisidir; genelleme yerine ezberlemeye yol açabilir.
   - `Is_Anomaly`: Hedef etikettir; Autoencoder denetimsiz (unsupervised) eğitildiği için girdi olarak verilemez, sadece test değerlendirmesinde kullanılır.
   - `Maintenance_Note` & `Archived_Task`: Serbest metin/arşiv alanlarıdır; bazıları proje kapsamı dışındaki çeldirici görevleri (NLP, yemek menüsü, satış tahmini vb.) içerir.
3. **Veri Bölme (Split):**
   - Sadece **normal (1.500)** kayıtları ayır:
     - %70 Eğitim (1.050 kayıt)
     - %10 Doğrulama (150 kayıt)
     - %20 Test (300 kayıt)
   - **Anomalili (150)** kayıtların tamamını Test kümesine ekle (Toplam Test: **450 kayıt** -> 300 normal + 150 anomali).
4. **Ölçeklendirme (Scaling):**
   - `MinMaxScaler()` veya `StandardScaler()` kullan.
   - `fit_transform()` **sadece eğitim (X_train)** verisine uygulanır.
   - Doğrulama (`X_val`) ve test (`X_test`) verilerine sadece `transform()` uygulanır.
5. **Boyutların Gösterilmesi:**
   - `X_train.shape` ve hedef dizisi (`X_train.shape`, çünkü Autoencoder girdi == hedef olacak şekilde eğitilir) ekrana yazdırılmalıdır.

## Antigravity Prompt'u
```text
Şimdi Faz 2'yi uygula: Veri ön işleme modülünü (preprocess.py veya train_and_evaluate.py içinde fonksiyon olarak) oluştur.
- `factory_dataset.csv` dosyasını oku.
- Sadece 6 sensör sütununu seç: Temperature, Vibration, Pressure, Motor_RPM, Current, Working_Hours.
- Dışarıda bırakılan her sütun için yorum satırlarında ve terminal çıktısında neden dışarıda bırakıldığını açıkla.
- Normal kayıtları (1500) %70 eğitim (1050), %10 doğrulama (150), %20 test (300) olarak böl (random_state=42).
- 150 anomali kaydını sadece test kümesine ekle (Toplam test: 450).
- StandardScaler kullan: sadece X_train üzerinde fit_transform, X_val ve X_test üzerinde transform uygula.
- Eğitimde kullanılacak girdi ve hedef dizilerinin boyutlarını (shape) ekrana yazdır.
```
