# Faz 8: Teknik Değerlendirme (`README.md`, `AI_LOG.md`) ve GitHub Teslimi

## Hedef (5 Puan)
Projeyi eksiksiz dokümante etmek ve GitHub repository yapısını teslime hazır hale getirmek.

## `README.md` İçinde Cevaplanacak 7 Soru
1. Autoencoder mimarisinde Bottleneck katmanının görevi nedir?
2. MSE, MAE ve Huber Loss arasındaki fark nedir?
3. Hangi kayıp fonksiyonu sizin deneyinizde daha başarılı olmuştur?
4. Üç modelin toplam iterasyon sayısı kaçtır? *(Örn: 1.050 / 32 = 33 iterasyon/epoch × 20 epoch × 3 model = 1.980 iterasyon)*
5. Veri setindeki hangi sütunlar model dışında bırakılmıştır? Neden?
6. Fabrika arşivindeki teknik gereksinimlerden hangileri mevcut projeye uygun değildir? *(A-102, A-104, A-105, A-106, A-108)*
7. Anomali eşik değeri yükseltildiğinde sistemin davranışı nasıl değişir? *(Daha az yanlış alarm / yüksek Precision, ama daha fazla kaçan arıza / düşük Recall)*

## `AI_LOG.md` İçeriği
- Kullanılan yapay zekâ aracı (Antigravity vb.)
- Üretilen kodlarda yapılan manuel düzenlemeler
- Karşılaşılan sorunlar ve çözümleri
- Uygulanan doğrulama yöntemleri (`model.count_params() == 6217`, `np.allclose`, 8 test senaryosu)

## GitHub Teslim Kontrol Listesi
- [ ] Kaynak kodlar (`generate_data.py`, `train_and_evaluate.py`)
- [ ] Veri seti (`factory_dataset.csv`)
- [ ] Model dosyası (`anomaly_model.keras`)
- [ ] Ölçeklendirme nesnesi (`scaler.pkl`)
- [ ] `config.json`
- [ ] `predict.py`
- [ ] `results.csv`
- [ ] Grafikler (`plots/` klasörü)
- [ ] `README.md`
- [ ] `AI_LOG.md`

## Antigravity Prompt'u
```text
Şimdi Faz 8'i uygula:
- Elde ettiğimiz gerçek `results.csv` sonuçlarını ve grafikleri kullanarak `README.md` dosyasını oluştur. İçinde quizin 11. bölümündeki 7 sorunun tamamını kendi deney sonuçlarımızla net şekilde cevapla.
- `AI_LOG.md` dosyasını oluştur: yapay zekâ ile üretim sürecimizi, yapılan doğrulamaları ve dikkat edilen tuzak/kapsam dışı kayıtları açıkla.
- Son olarak klasörde eksik dosya olup olmadığını kontrol et.
```
