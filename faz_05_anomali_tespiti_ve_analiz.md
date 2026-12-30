# Faz 5: Anomali Tespiti ve Model Performans Analizi

## Hedef (20 Puan = 10 + 10)
Üç modelin doğrulama hatalarına göre ayrı anomali eşik değerleri (95. yüzdelik) belirlemek, test kümesinde anomali tespiti yapmak ve performanslarını karşılaştırmak.

## Gereksinimler
1. **Ortak Hata Yöntemi:** Her 3 model için yeniden oluşturma hatasını aynı formülle hesapla (ör. **MSE**: `np.mean(np.square(X - X_pred), axis=1)`).
2. **Eşik Değeri (Threshold):** Doğrulama verileri üzerindeki hataların **95. yüzdelik** değeri: `np.percentile(val_errors, 95)`. *(Test verisi kesinlikle eşik belirlemede kullanılmamalıdır!)*
3. **Test Tahminleri:** Test hatası `> threshold` ise `1` (Anomali), değilse `0` (Normal).
4. **Hesaplanacak Metrikler:**
   - Accuracy, Precision, Recall, F1-Score
   - Test MSE, Test MAE
   - Eğitim Süresi (sn)
   - Anomali Eşik Değeri
5. **Görselleştirme ve Kayıt:**
   - Her model için ayrı Confusion Matrix çiz ve `plots/` klasörüne kaydet.
   - Tüm metrikleri tek bir karşılaştırma tablosunda göster ve `results.csv` olarak kaydet.

## Antigravity Prompt'u
```text
Şimdi Faz 5'i uygula:
- 3 modelin doğrulama kümesi (X_val) üzerindeki ortak MSE yeniden oluşturma hatasını hesapla.
- Her model için 95. yüzdelik değerini (np.percentile(val_errors, 95)) anomali eşiği olarak belirle.
- Test kümesinde (X_test) tahmin yap ve y_test (300 normal + 150 anomali) ile karşılaştır.
- Accuracy, Precision, Recall, F1-Score, MSE, MAE, Eğitim Süresi ve Eşik Değerini hesaplayıp `results.csv` dosyasına kaydet.
- Her model için Confusion Matrix grafiği çiz (`plots/cm_model_a.png`, `cm_model_b.png`, `cm_model_c.png`).
- Terminalde tek bir Markdown karşılaştırma tablosu yazdır ve farklı kayıp fonksiyonlarının etkisini kısaca yorumla.
```
