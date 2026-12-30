# Endüstriyel Anomali Tespit Sistemi — Faz Bazlı Uygulama Rehberi

Bu paket, **Bartın Üniversitesi / Bartın MYO Uygulamalı Quiz** yönergelerine göre hazırlanmış, Antigravity veya benzeri bir yapay zekâ kodlama ortamında adım adım uygulanabilecek **faz faz ayrılmış prompt ve rehber dosyalarını** içerir.

## Dosya Listesi
1. `faz_01_veri_seti_olusturma.md` — 1.650 kayıtlık `factory_dataset.csv` ve en az 3 arıza senaryosu.
2. `faz_02_veri_on_isleme.md` — Sütun seçimi, veri bölme (%70/%10/%20 + anomaliler) ve ölçeklendirme.
3. `faz_03_autoencoder_mimarisi.md` — Encoder/Bottleneck/Decoder mimarisi ve 6.217 parametre doğrulaması.
4. `faz_04_kayip_fonksiyonu_deneyleri.md` — Aynı başlangıç ağırlıklarıyla MSE, MAE ve Huber Loss deneyleri.
5. `faz_05_anomali_tespiti_ve_analiz.md` — Ortak hata hesabı, %95 eşik değeri, metrikler, Confusion Matrix ve `results.csv`.
6. `faz_06_sistem_dogrulama_testleri.md` — 8 zorunlu test senaryosu ve kontrollü hata yönetimi.
7. `faz_07_model_kaydetme_ve_predict.md` — En iyi modelin kaydedilmesi, `config.json`, `predict.py` ve yeniden yükleme doğrulaması.
8. `faz_08_dokumantasyon_ve_github.md` — `README.md` (7 teknik soru), `AI_LOG.md` ve GitHub teslim kontrol listesi.

## Kullanım Önerisi
Her faz dosyasını sırayla Antigravity'ye vererek ilgili çıktıyı üretin, test edin ve bir sonraki faza geçin.

> **Önemli Hatırlatma (Tuzak/Çeldirici Kayıtlar):**  
> Fabrika arşiv kayıtları içerisindeki **A-102 (NLP)**, **A-104 (Personel devam UI)**, **A-105 (Softmax/Crossentropy 2 sınıflı eski ayar)**, **A-106 (Satış tahmini)** ve **A-108 (Yemek menüsü)** maddeleri mevcut proje kapsamı dışındadır. Model yalnızca 6 sensör özelliğinden öğrenmelidir.
