# Sistem Mimarisi (`ARCHITECTURE.md`)

**Proje:** İmza Görüntülerinde Adaptif Eşikleme ve Morfolojik İnceltme ile Mürekkep Kalınlığı ve Tereddüt Analiz Sistemi  
**Ders:** YZM209 – Sayısal Görüntü İşleme  
**Yaklaşım:** %100 Klasik Sayısal Görüntü İşleme (OpenCV, NumPy, SciPy `scipy.ndimage`, scikit-image `skimage.morphology`, Matplotlib ve Streamlit)

---

## 1. Uçtan Uca Klasik Görüntü İşleme Akışı

```text
[Girdi İmza (BGR/Gri/BGRA)]
        │
        ▼
[1. src/preprocessing.py -> on_isleme_uygula()]
   ├── Ders 2: BGR -> Gri ton & boyutlandırma
   ├── Ders 4: BGR -> CIELAB (L* kanalı)
   ├── Ders 5: Doğrusal kontrast germe ((img - mn)/(mx - mn)*255) & Negatif (255 - L)
   ├── Ders 6: Histogram hesabı (cv2.calcHist) & isteğe bağlı equalizeHist
   ├── Ders 8: Medyan filtre (medianBlur) + Gauss filtresi (GaussianBlur)
   └── Ders 11: Black-Hat (MORPH_BLACKHAT) ile gölgeden bağımsız mürekkep koyuluğu
        │
        ▼
[2. src/thresholding.py -> esikleme_karsilastir()]
   └── Ders 10: Global Otsu (THRESH_OTSU) vs Adaptif Gauss (ADAPTIVE_THRESH_GAUSSIAN_C)
        │
        ▼
[3. src/morphology.py -> morfolojik_analiz_yap()]
   ├── Ders 11: MORPH_OPEN, MORPH_CLOSE, binary_fill_holes, MORPH_GRADIENT
   ├── Ders 11: Sınır çıkarımı beta(A) = A - (A erode B)
   ├── Ders 11: İnceltme / İskeletleştirme (thin / skeletonize)
   ├── Ders 7: cv2.filter2D ile uç nokta, 1-px kalınlık ve kopukluk (< %2) denetimi
   └── SciPy: distance_transform_edt ile iskelet kalınlığı (w = 2 * EDT)
        │
        ▼
[4. src/features.py -> oznitelik_cikar()]
   ├── Kalınlık ortalaması, varyansı, CV & iskelet mürekkep yoğunluğu
   ├── Ders 7 & 11: Kavşak korumalı bağlı bileşen analiziyle duraksama (blob) tespiti
   └── Ders 8 & 9: Çizgi kalınlığına uyarlı (5x5/7x7) Sobel & Canny kenar titreme indeksi
        │
        ▼
[5. src/scoring.py -> tereddut_skoru_hesapla()]
   ├── 4 ağırlıklı bileşenle açıklanabilir 0–100 Tereddüt Skoru
   └── Ders 4: COLORMAP_JET / COLORMAP_HOT basınç/tereddüt ısı haritası
        │
        ▼
[6. src/pipeline.py -> imza_analiz_et()] ──► [app.py], [evaluate_h3.py], [tests/test_pipeline.py]
```

---

## 2. Dizin Yapısı

```text
YZM209_Imza_Analiz/
├── ARCHITECTURE.md          # Sistem mimarisi ve ders slaytı akışı
├── KOD_ACIKLAMASI.md        # Sözlü savunma çalışma rehberi ve 10 soru-cevap
├── README.md                # Kurulum, kullanım, H1–H4 sonuçları ve ilerleme (%100)
├── requirements.txt         # OpenCV, NumPy, SciPy, scikit-image, Matplotlib, Streamlit
├── packages.txt             # Streamlit Cloud Linux OpenCV sistem paketleri (libgl1, libglib2.0-0)
├── app.py                   # Ana Doğrulama Ekranı + Gelişmiş Teknik Analiz (H1–H4)
├── evaluate_h3.py           # H3 sınıflandırma ve CEDAR/mobil kamera kıyaslama betiği
├── src/
│   ├── __init__.py
│   ├── preprocessing.py     # H1: Ön işleme fonksiyonları
│   ├── thresholding.py      # H1: Global Otsu vs Adaptif Gauss kıyaslaması
│   ├── morphology.py        # H2: Morfoloji, sınır, iskelet ve EDT
│   ├── features.py          # H2: Kalınlık, yoğunluk, blob ve Sobel/Canny titreme
│   ├── scoring.py           # H3: 0–100 Tereddüt Skoru ve ısı haritası
│   ├── comparison.py        # Canlı Doğrulama: Çoklu referanslı klasik imza karşılaştırma
│   ├── pipeline.py          # Ana akış, süre ölçümü ve H1–H3 doğrulama
│   └── samples.py           # Sentetik akıcı/titrek ve mobil-ışık test üreticisi
└── tests/
    ├── __init__.py
    └── test_pipeline.py     # H1–H3 ve çoklu referans birim/entegrasyon testleri (7 test)
```
