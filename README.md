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
