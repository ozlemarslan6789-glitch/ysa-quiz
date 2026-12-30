# Faz 1: Veri Seti Oluşturma (`generate_data.py` & `factory_dataset.csv`)

## Hedef (10 Puan)
1.500 normal ve 150 anomalili olmak üzere toplam **1.650 kayıt** içeren sentetik bir endüstriyel sensör veri seti oluşturmak ve `factory_dataset.csv` olarak kaydetmek.

## Normal Değer Aralıkları
| Değişken | Normal Değer Aralığı |
| :--- | :--- |
| `Temperature` | 35 - 65 |
| `Vibration` | 0.1 - 1.5 |
| `Pressure` | 2 - 5 |
| `Motor_RPM` | 1000 - 1800 |
| `Current` | 5 - 15 |
| `Working_Hours` | 1 - 24 |

## Ek Sütunlar
- `Record_ID` (ör. `REC-0001` ... `REC-1650`)
- `Machine_ID` (ör. `MCH-01` ... `MCH-10`)
- `Is_Anomaly` (`0` = Normal, `1` = Anomali)
- `Maintenance_Note` (bakım notları; A-101, A-103, A-107 dahil)
- `Archived_Task` (arşiv kayıtları; A-101'den A-108'e kadar tüm metinler dağıtılmış şekilde)

## En Az 3 Arıza Senaryosu
1. **Aşırı Isınma ve Yüksek Akım (A-107 ile uyumlu):** `Temperature` (80-110), `Current` (18-30)
2. **Yüksek Titreşim / Mekanik Gevşeklik (A-101 ile uyumlu):** `Vibration` (2.5-6.0)
3. **Basınç Düşüşü ve Aşırı Motor Devri:** `Pressure` (0.5-1.5), `Motor_RPM` (2000-2600)

## Antigravity Prompt'u
```text
Şimdi Faz 1'i uygula: `generate_data.py` dosyasını yaz ve çalıştırarak `factory_dataset.csv` dosyasını oluştur.
- Toplam 1.650 satır: 1.500 normal (Is_Anomaly=0), 150 anomali (Is_Anomaly=1).
- Rastgelelik tekrarlanabilir olsun (np.random.seed(42)).
- Normal aralıklar: Temperature [35,65], Vibration [0.1,1.5], Pressure [2,5], Motor_RPM [1000,1800], Current [5,15], Working_Hours [1,24].
- 150 anomaliyi 3 farklı arıza senaryosuna eşit dağıt (50'şer kayıt):
  1) Aşırı sıcaklık (80-110) ve yüksek akım (18-30)
  2) Yüksek titreşim (2.5-6.0)
  3) Düşük basınç (0.5-1.5) ve yüksek devir (2000-2600)
- Sütunlar: Record_ID, Machine_ID, Temperature, Vibration, Pressure, Motor_RPM, Current, Working_Hours, Is_Anomaly, Maintenance_Note, Archived_Task.
- Maintenance_Note ve Archived_Task sütunlarına Bartın MYO quizindeki A-101'den A-108'e kadar olan arşiv metinlerini dağıt.
- Sonunda satır sayısını, anomali dağılımını ve ilk 5 satırı ekrana yazdır.
```
