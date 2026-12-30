# Faz 6: Sistem Doğrulama Testleri (8 Senaryo)

## Hedef (10 Puan)
Modelin sadece normal ve anomalili sayısal verilerde değil, hatalı/geçersiz kullanıcı girdilerinde de kontrollü ve güvenli çalıştığını kanıtlamak.

## Zorunlu 8 Test Senaryosu
1. **Normal çalışma değerleri** (ör. Temp=50, Vib=0.8, Press=3.5, RPM=1400, Current=10, Hours=12)
2. **Aşırı sıcaklık** (ör. Temp=105)
3. **Yüksek titreşim** (ör. Vib=5.5)
4. **Negatif motor devri** (ör. RPM=-500) → *Kontrollü hata mesajı verilmeli!*
5. **Eksik sensör bilgisi** (ör. `None` veya `NaN` veya eksik sütun) → *Kontrollü hata mesajı verilmeli!*
6. **Sayısal sensör alanına metin girilmesi** (ör. Temp="yüksek") → *Kontrollü hata mesajı verilmeli!*
7. **Sensör değerlerinin tamamının sıfır olması** (tümü `0`) → *Kontrollü hata/uyarı verilmeli veya anomali olarak ele alınmalı!*
8. **Sensör değerleri aynı, bakım ve arşiv kayıtları farklı olan iki makine** → İki makinenin tahmin sonuçları karşılaştırılmalı ve **tamamen aynı** çıktıyı verdiği (çünkü metin alanlarının modele verilmediği) açıklanmalıdır.

## Antigravity Prompt'u
```text
Şimdi Faz 6'yı uygula: Girdi doğrulama (input validation) fonksiyonu yaz ve quizdeki 8 test senaryosunu tek tek çalıştırıp sonuçlarını ekrana yazdıran bir test bloğu ekle.
- Negatif devir, eksik veri, metin girişi gibi geçersiz durumlarda program çökmeden kontrollü hata mesajı döndürmeli.
- Son senaryoda sensörleri birebir aynı ama Maintenance_Note ve Archived_Task metinleri farklı olan 2 makineyi test et ve skorlarının eşit olduğunu göster.
```
