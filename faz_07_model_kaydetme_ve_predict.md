# Faz 7: Model Kaydetme, Yeniden Yükleme ve `predict.py`

## Hedef (10 Puan)
Doğrulama kümesindeki ortak yeniden oluşturma hatasına göre en başarılı modeli kaydetmek ve eğitimi tekrarlamadan tahmin yapabilen `predict.py` scriptini oluşturmak.

## Kaydedilecek Dosyalar
1. `anomaly_model.keras` — En düşük doğrulama hatasına sahip model.
2. `scaler.pkl` — Eğitim verisiyle fit edilmiş ölçeklendirme nesnesi (`joblib.dump`).
3. `config.json` — Model adı, kullanılan kayıp fonksiyonu, `threshold` (anomali eşiği) ve sensör özellik sırası (`features`).
4. `predict.py` — Dışarıdan veri alıp kaydedilen model/scaler/config ile yeniden yükleme yaparak tahmin döndüren bağımsız script.

## Doğrulama Şartı
- Kaydetme **öncesi** ve yeniden yükleme **sonrası** test tahminlerinin eşleştiğini `np.allclose(...)` ile doğrula.

## Antigravity Prompt'u
```text
Şimdi Faz 7'yi uygula:
- Doğrulama kümesindeki ortalama MSE yeniden oluşturma hatasına göre en başarılı modeli seç.
- Modeli `anomaly_model.keras`, scaler'ı `scaler.pkl`, eşik değerini ve metadata bilgilerini `config.json` olarak kaydet.
- `predict.py` dosyasını oluştur: `anomaly_model.keras`, `scaler.pkl` ve `config.json` dosyalarını yükleyip eğitim yapmadan tahmin gerçekleştirsin ve Faz 6'daki 8 doğrulama testini çalıştırsın.
- Kaydetme öncesi ve `load_model` ile yeniden yükleme sonrası tahminlerin birebir eşleştiğini `np.allclose` ile doğrula ve ekrana yazdır.
```
