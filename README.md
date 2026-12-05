# İmza Görüntülerinde Adaptif Eşikleme ve Morfolojik İnceltme ile Mürekkep Kalınlığı ve Tereddüt Analiz Sistemi

**YZM209 – Sayısal Görüntü İşleme Bireysel Projesi (1. Hafta Sürümü)**

Bu proje, el yazısı imza görüntülerinde klasik sayısal görüntü işleme yöntemleri (`OpenCV`, `NumPy`, `SciPy`, `scikit-image`, `Matplotlib`, `Streamlit`) kullanarak ön işleme, gölgeye dayanıklı adaptif eşikleme, morfolojik inceleme ve tereddüt analizi gerçekleştirmeyi amaçlamaktadır.

---

## Proje İlerleme Durumu — Genel İlerleme: %30 (1. Hafta)

- [x] **H1 (%80):** Düzensiz aydınlatmalı ve gölgeli imza görüntülerinde arka plan temizleme ve ön işleme hattının kurulması. (Sentetik gölgeli testlerde 8.9 ms ön işleme süresi ve Global Otsu'ya göre %97.3 arka plan FP azalması doğrulandı; gerçek imza fotoğraflarıyla doğrulama 2. haftada yapılacak.)
- [ ] **H2 (%15):** Morfolojik inceltme, uzaklık dönüşümü ve yoğunluk analizi ile mürekkep kalınlığı/basınç ısı haritası üretilmesi. (`src/morphology.py` ve `src/features.py` arayüzleri oluşturuldu; kodlama 2. haftada tamamlanacak.)
- [ ] **H3 (%10):** Açık kaynaklı CEDAR veri kümesi ve gerçek ortam (mobil kamera) test seti üzerinde akıcı/tereddütlü sınıflandırma başarımının değerlendirilmesi. (`src/scoring.py` arayüzü tanımlandı; değerlendirme 3. haftada yapılacak.)
- [ ] **H4 (%15):** Etkileşimli kullanıcı arayüzünün (Streamlit) geliştirilmesi, deneysel karşılaştırmaların ve final raporunun tamamlanması. (1. hafta Streamlit ekranı ve H1 doğrulama testleri eklendi.)

---

## Klasör Yapısı

```text
YZM209_Imza_Analiz/
├── README.md
├── requirements.txt
├── app.py                  # Streamlit arayüzü (1. Hafta: Ön İşleme & Eşikleme)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py    # H1: CIELAB L*, kontrast germe, medyan/Gauss, Black-Hat
│   ├── thresholding.py     # H1: Global Otsu vs Adaptif Gauss eşikleme
│   ├── morphology.py       # H2 taslağı (TODO: Hafta 2)
│   ├── features.py         # H2-H3 taslağı (TODO: Hafta 2-3)
│   ├── scoring.py          # H3 taslağı (TODO: Hafta 3)
│   ├── pipeline.py         # 1. Hafta analiz akışı (ön işleme + eşikleme)
│   └── samples.py          # Sentetik imza test üreticisi
└── tests/
    ├── __init__.py
    └── test_pipeline.py    # H1 doğrulama testleri
```

---

## Kurulum ve Çalıştırma

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 1. Hafta (H1) Testlerini Çalıştırma

```powershell
python tests/test_pipeline.py
```

### Streamlit Arayüzünü Başlatma

```powershell
streamlit run app.py
```
