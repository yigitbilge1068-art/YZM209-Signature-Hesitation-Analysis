# İmza Görüntülerinde Adaptif Eşikleme ve Morfolojik İnceltme ile Mürekkep Kalınlığı ve Tereddüt Analiz Sistemi

**YZM209 – Sayısal Görüntü İşleme Bireysel Projesi (2. Hafta Sürümü)**

Bu proje, el yazısı imza görüntülerinde yalnızca klasik sayısal görüntü işleme yöntemlerini (`OpenCV`, `NumPy`, `SciPy`, `scikit-image`, `Matplotlib`, `Streamlit`) kullanarak ön işleme, gölgeye dayanıklı adaptif eşikleme, morfolojik inceltme, Öklid uzaklık tabanlı kalınlık/blob/titreme analizi ve basınç ısı haritası üretimi gerçekleştirmektedir.

---

## Proje İlerleme Durumu — Genel İlerleme: %60 (2. Hafta)

- [x] **H1 (%95):** Düzensiz aydınlatmalı ve gölgeli imza görüntülerinde arka plan temizleme ve ön işleme hattının kurulması. (Sentetik gölgeli ve sıcak-ışık mobil benzetimli testlerde `< 15 ms` ön işleme süresi ve Global Otsu'ya göre `%97+` arka plan FP azalması doğrulandı; gerçek CEDAR/mobil kamera test seti doğrulaması 3. haftada birleştirilecek.)
- [x] **H2 (%85):** Morfolojik inceltme, uzaklık dönüşümü ve yoğunluk analizi ile mürekkep kalınlığı/basınç ısı haritası üretilmesi. (`src/morphology.py`, `src/features.py` ve `src/scoring.py` modüllerinde `MORPH_OPEN`/`CLOSE`, `binary_fill_holes`, `beta(A)` sınır çıkarımı, 1-px `thin`/`skeletonize` [%0.00 kopukluk], `EDT` kalınlık profili, blob tespiti, Sobel/Canny titreme indeksi ve `COLORMAP_JET`/`HOT` basınç ısı haritası tamamlandı.)
- [ ] **H3 (%25):** Açık kaynaklı CEDAR veri kümesi ve gerçek ortam (mobil kamera) test seti üzerinde akıcı/tereddütlü sınıflandırma başarımının değerlendirilmesi. (`src/scoring.py` ön puanlama mantığı eklendi; CEDAR ve gerçek mobil kamera test seti üzerinde Doğruluk/F1/ROC değerlendirmesi 3. haftada yapılacak.)
- [ ] **H4 (%35):** Etkileşimli kullanıcı arayüzünün (Streamlit) geliştirilmesi, deneysel karşılaştırmaların ve final raporunun tamamlanması. (Streamlit arayüzünde Morfoloji, 1-px İskelet, EDT, Sobel/Canny ve Basınç Isı Haritası sekmeleri aktif hale getirildi; deneysel kıyaslama tabloları ve final raporu 4. haftada tamamlanacak.)

---

## Klasör Yapısı

```text
YZM209_Imza_Analiz/
├── README.md
├── requirements.txt
├── app.py                  # Streamlit arayüzü (2. Hafta: H1 + H2 sekmeleri aktif)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py    # H1: CIELAB L*, kontrast germe, medyan/Gauss, Black-Hat
│   ├── thresholding.py     # H1: Global Otsu vs Adaptif Gauss eşikleme
│   ├── morphology.py       # H2: Açma/kapama, delik doldurma, beta(A), thin/skeletonize, EDT
│   ├── features.py         # H2: Kalınlık varyansı, yoğunluk, blob, Sobel/Canny titreme
│   ├── scoring.py          # H2/H3: COLORMAP_JET/HOT basınç ısı haritası ve ön skor
│   ├── pipeline.py         # 2. Hafta tam analiz akışı ve süre ölçümü
│   └── samples.py          # Sentetik akıcı/tereddütlü ve gölgeli imza üreticisi
└── tests/
    ├── __init__.py
    └── test_pipeline.py    # H1 + H2 doğrulama ve süre testleri
```

---

## Kurulum ve Çalıştırma

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Hafta (H1 + H2) Testlerini Çalıştırma

```powershell
python tests/test_pipeline.py
```

### Streamlit Arayüzünü Başlatma

```powershell
streamlit run app.py
```
