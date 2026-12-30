# Yapay Zekâ Kullanım ve Geliştirme Günlüğü (`AI_LOG.md`)

## 1. Kullanılan Yapay Zekâ Aracı
- **Araç:** Antigravity (Google DeepMind agentic kodlama asistanı)
- **Uygulama Yöntemi:** Proje, `00_GENEL_BAKIS_VE_PROJE_YAPISI.md` ve `faz_01`–`faz_08` rehberleri takip edilerek adım adım, modüler yapıda geliştirilmiş ve her faz sonunda doğrudan çalıştırılarak doğrulanmıştır.

---

## 2. Üretilen Kodlar ve Yapılan Düzenlemeler
- `generate_data.py`: `np.random.seed(42)` ile tekrarlanabilir 1.650 kayıtlık veri seti (1.500 normal, 3 farklı senaryoda 50'şer toplam 150 anomali) üretildi.
- `preprocess.py`: 6 sensör sütunu seçildi; `Record_ID`, `Machine_ID`, `Is_Anomaly`, `Maintenance_Note` ve `Archived_Task` sütunlarının dışarıda bırakılma gerekçeleri hem kod yorumlarında hem terminal çıktısında açıklandı. Veri sızıntısını önlemek için `StandardScaler.fit_transform()` yalnızca `X_train` üzerinde çalıştırıldı.
- `train_and_evaluate.py`: `build_autoencoder(input_dim=6)` fonksiyonu ile `6 -> 64 -> 32 -> 16 -> 3 -> 16 -> 32 -> 64 -> 6` mimarisi kuruldu. Üç modelin adil karşılaştırılması için `initial_weights = model_a.get_weights()` ile aynı başlangıç ağırlıkları yüklendi.
- `validation.py` ve `predict.py`: Girdi doğrulama mantığı tekilleştirildi; `predict.py` yeniden eğitim yapmadan `anomaly_model.keras`, `scaler.pkl` ve `config.json` dosyalarını yükleyerek 8 doğrulama senaryosunu çalıştıracak şekilde düzenlendi.

---

## 3. Karşılaşılan Sorunlar ve Çözümleri
1. **Python 3.15 / TensorFlow Uyumluluğu:** Varsayılan `python` komutu Python 3.15.3'ü gösterdiği ve TensorFlow tekerlekleri Python 3.14 için mevcut olduğu için Python 3.14 tabanlı izole bir `.venv` sanal ortamı oluşturuldu.
2. **NumPy 2.6.0 & TensorFlow 2.22.1 Çakışması:** `numpy 2.6.0` sürümünde `np.issubdtype` yerleşik fonksiyonu üzerinde `tf_export` öznitelik ataması `AttributeError` verdi. Sanal ortamda `numpy<2.5` (`numpy 2.4.6`) kurularak sorun giderildi.
3. **Windows `git` PATH Çakışması:** `C:\Windows\system32\git` konumundaki 0 baytlık dosya sistemdeki gerçek Git'i gölgelediği için Git işlemleri doğrudan `C:\Program Files\Git\bin\git.exe` üzerinden yürütüldü.

---

## 4. Uygulanan Doğrulama Yöntemleri
- **Mimari Doğrulaması:** `assert model.count_params() == 6217` ile katman parametre sayısı matematiksel hesapla birebir doğrulandı.
- **Model Kaydetme / Yeniden Yükleme Doğrulaması:** Kaydetme öncesi tahminler ile `tf.keras.models.load_model("anomaly_model.keras")` sonrası tahminlerin eşitliği `np.allclose(preds_before, preds_after, atol=1e-6)` ile doğrulandı (`True`).
- **8 Zorunlu Sistem Doğrulama Senaryosu:**
  1. Normal değerler → `NORMAL (0)` (`MSE=0.077021`)
  2. Aşırı sıcaklık (`Temp=105`) → `ANOMALİ (1)` (`MSE=4.427032`)
  3. Yüksek titreşim (`Vib=5.5`) → `ANOMALİ (1)` (`MSE=14.587422`)
  4. Negatif motor devri (`RPM=-500`) → Kontrollü hata (`REJECTED`)
  5. Eksik sensör bilgisi (`Pressure=None`) → Kontrollü hata (`REJECTED`)
  6. Sayısal alana metin (`Temp='yüksek'`) → Kontrollü hata (`REJECTED`)
  7. Tüm sensörlerin sıfır olması → Kontrollü uyarı/ret (`REJECTED`)
  8. Sensörleri aynı, `Maintenance_Note` ve `Archived_Task` metinleri farklı iki makine → Birebir aynı çıktı (`MSE=0.10835352`, `identical=True`)

---

## 5. Kapsam Dışı (Çeldirici) Kayıtlara Karşı Alınan Önlemler
Fabrika arşivindeki **A-102 (NLP)**, **A-104 (Personel devam UI)**, **A-105 (Softmax/Crossentropy 2 sınıflı eski ayar)**, **A-106 (Satış tahmini)** ve **A-108 (Yemek menüsü)** kayıtları veri setinde yalnızca metin sütunlarında (`Archived_Task` / `Maintenance_Note`) yer almış, ön işleme adımında model girdisinden tamamen hariç tutulmuştur.
