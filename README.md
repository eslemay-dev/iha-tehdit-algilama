# Otonom Hava Sistemlerinde Görüntü Tabanlı Tehdit Algılama ve Durumsal Farkındalık

Lisans tezi projesi. İHA görüntülerinde nesne tespiti yapılır, sis ve düşük ışık altında başarım kaybı ölçülür, düşük güvenli tespitler operatöre işaretlenir.

## Kapsam
- **Veri seti:** VisDrone2019-DET (Ultralytics `VisDrone.yaml`), hazır train/val/test-dev ayrımı
- **Model:** YOLO11n, tek eğitim konfigürasyonu (`imgsz=640`, `batch=16`, `seed=0`)
- **Bozulmalar:** Sis ve düşük ışık, şiddet seviyeleri 3 ve 5 (sabit rastgele tohum)
- **Model A:** Temiz veriyle eğitilir
- **Model B:** Bozulmuş verilerle, Model A ile aynı ayarlarla eğitilir
- **Metrikler:** mAP50, mAP50-95, precision, recall
- **Yorumlama:** Sınıf eşlemesi ve güven skoruna dayalı kural tablosu ile dost/nötr/tehdit etiketi (gerçek bir tehdit kararı değil, kural tabanlı bir varsayımdır)
- **Anomali:** Kare başına ortalama güvenin ani düşüşünü işaretleyen basit kural
- **Arayüz:** Tek sayfalık Streamlit uygulaması

> **Not:** Kök dizindeki `args.yaml`, `best.pt`, `confusion_matrix*.png`, `labels.jpg`, `results.csv` ve `results.png` dosyaları Kaggle'daki eski `yolo11n` ön denemesine aittir. Asıl tez modeli olan **Model A (`yolo11s`)** baseline sonuçları `results/model_A_s/baseline_summary.csv` dosyasındadır; ağırlıklar Google Drive'dadır.

| Split | mAP50 | mAP50-95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| clean | 0.3809 | 0.2246 | 0.5016 | 0.3924 |
| fog3 | 0.3193 | 0.1843 | 0.4527 | 0.3395 |
| fog5 | 0.2582 | 0.1462 | 0.4054 | 0.2859 |
| lowlight3 | 0.3594 | 0.2110 | 0.5095 | 0.3587 |
| lowlight5 | 0.2904 | 0.1664 | 0.4610 | 0.3047 |

## Klasörler
- `notebooks/`: Colab notebook'ları
- `results/`: Metrik tabloları
- `docs/`: Deney notları

## Durum
- [x] Veri seti seçildi
- [ ] Model A eğitimi
- [ ] Bozulmuş test setleri
- [ ] Model B eğitimi ve karşılaştırma
- [ ] Yorumlama katmanı
- [ ] Streamlit arayüzü

## Sonuçlar
(Model A ve B sonuçları buraya eklenecek.)
