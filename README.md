# İmza Görüntülerinde Adaptif Eşikleme ve Morfolojik İnceltme ile Mürekkep Kalınlığı ve Tereddüt Analiz Sistemi

**YZM209 – Sayısal Görüntü İşleme Bireysel Projesi (2. Hafta — %95 Genel İlerleme)**  
**Öğrenci:** `251478059` – Yiğit Bilge

Bu proje, el yazısı imza görüntülerindeki **mürekkep kalınlığı değişimlerini**, **kalem duraksama (blob) noktalarını** ve **yüksek frekanslı el titremesini** yalnızca ders kapsamında işlenen klasik sayısal görüntü işleme yöntemleriyle (`OpenCV`, `NumPy`, `SciPy`, `scikit-image`, `Matplotlib`, `Streamlit`) analiz ederek açıklanabilir bir **0–100 Tereddüt Skoru** ve renkli **Basınç/Tereddüt Isı Haritası** üretir.

> **Kütüphane ve Mimari İlkesi:** Derin öğrenme, yapay sinir ağı veya GPU bağımlılığı **yoktur**. Yalnızca ders slaytlarında (**Ders 2 – Ders 11**) yer alan klasik sayısal görüntü işleme teknikleri kullanılmıştır.

---

## Proje İlerleme Durumu — Genel İlerleme: %95 (2. Hafta — Yazılım Tamamlandı)

- [x] **H1 (%100):** Düzensiz aydınlatmalı ve gölgeli imza görüntülerinde arka plan temizleme ve ön işleme hattının kurulması. (`CIELAB L*`, doğrusal kontrast germe, `255 - L*` negatif, `medianBlur`, `GaussianBlur`, `MORPH_BLACKHAT`, `ADAPTIVE_THRESH_GAUSSIAN_C` ve ışık/gölge dengeleme ile gölgeli testlerde `~6 ms` ön işleme ve Global Otsu'ya göre **`%97.67`** arka plan FP azalması; CEDAR 2.200 imzada **`4.76 ms`** ortalama ön işleme doğrulanmıştır.)
- [x] **H2 (%100):** Morfolojik inceltme, uzaklık dönüşümü ve yoğunluk analizi ile mürekkep kalınlığı/basınç ısı haritası üretilmesi. (`MORPH_OPEN`/`CLOSE`, küçük `binary_fill_holes`, $\beta(A) = A - (A \ominus B)$ sınır çıkarımı, 1-px `thin`/`skeletonize`, `distance_transform_edt`, kavşak korumalı blob tespiti, Sobel/Canny kenar titreme indeksi ve `COLORMAP_JET`/`HOT` basınç ısı haritası tamamlandı; CEDAR 2.200 imzada `%100.00` 1-px uyum ve `%0.0019` kopukluk elde edildi.)
- [ ] **H3 (%95):** Açık kaynaklı CEDAR veri kümesi ve gerçek ortam (mobil kamera) test seti üzerinde akıcı/tereddütlü sınıflandırma başarımının değerlendirilmesi. (80 örnekli Akıcı/Tereddütlü + Mobil Kamera Benzetimi setinde **`%100.00` Doğruluk / F1** ve `123.61 ms` ortalama toplam süre; 55 yazarlı / 2.200 imzalı gerçek **CEDAR** veri kümesinde `75.77 ms` ortalama analiz süresi ve yazar-bağımlı klasik DIP doğrulamada **`%84.72` Doğruluk / `%84.57` F1** ölçüldü. Farklı kalem/ışık koşullarında son saha doğrulaması 3. haftada eklenecektir.)
- [ ] **H4 (%85):** Etkileşimli kullanıcı arayüzünün (Streamlit) geliştirilmesi, deneysel karşılaştırmaların ve final raporunun tamamlanması. (3 ekranlı mobil/web uyumlu `app.py`, Streamlit Cloud canlı yayını, 7/7 birim testi, `ARCHITECTURE.md` ve `README.md` tamamlandı; final raporu ve sunum 3. haftada tamamlanacaktır.)

---

## Deneysel Sonuç Özeti

| Değerlendirme Seti | Kapsam | Ön İşleme | Toplam Süre | İskelet (1-px / Kopukluk) | Başarım |
|---|---|---|---|---|---|
| **Akıcı/Tereddütlü + Mobil Benzetim** | 80 örnek (40 akıcı, 40 tereddütlü) | `6.17 ms` | `123.61 ms` | `%100.0` / `%0.0000` | Doğruluk **`%100.00`**, F1 **`%100.00`**, Gölge FP Azalma **`%97.67`** |
| **Açık Kaynaklı CEDAR Veri Kümesi** | 55 yazar, 2.200 gerçek PNG (880 org + 880 sahte test) | `4.76 ms` | `75.77 ms` | `%100.0` / `%0.0019` | Yazar-bağımlı klasik ayrım: Doğruluk **`%84.72`**, F1 **`%84.57`** |

---

## Klasör Yapısı

```text
YZM209_Imza_Analiz/
├── ARCHITECTURE.md         # Sistem mimarisi ve ders slaytı akışı
├── KOD_ACIKLAMASI.md       # Sözlü savunma çalışma rehberi ve 15 soru-cevap
├── README.md               # Kurulum, kullanım ve H1–H4 doğrulama özeti
├── requirements.txt        # Klasik DIP ve Streamlit bağımlılıkları
├── packages.txt            # Streamlit Community Cloud (Linux) OpenCV sistem kütüphaneleri
├── app.py                  # Sade Doğrulama Ana Ekranı + Teknik Analiz (H1–H4) Arayüzü
├── evaluate_h3.py          # H3 sınıflandırma ve CEDAR kıyaslama betiği
├── src/
│   ├── __init__.py
│   ├── preprocessing.py    # H1: CIELAB L*, kontrast germe, medyan/Gauss, Black-Hat
│   ├── thresholding.py     # H1: Global Otsu vs Adaptif Gauss eşikleme
│   ├── morphology.py       # H2: Açma/kapama, delik doldurma, beta(A), thin/skeletonize, EDT
│   ├── features.py         # H2: Kalınlık varyansı, yoğunluk, blob, Sobel/Canny titreme
│   ├── scoring.py          # H3: 0–100 Tereddüt Skoru ve COLORMAP_JET/HOT ısı haritası
│   ├── comparison.py       # Canlı Doğrulama (v4.5): Kağıt ayıklama, ışık dengeleme, basış haritası, halka, Sobel
│   ├── pipeline.py         # Ana analiz akışı, süre ölçümü ve H1–H3 denetimi
│   └── samples.py          # Sentetik akıcı/tereddütlü ve gölgeli imza üreticisi
└── tests/
    ├── __init__.py
    └── test_pipeline.py    # H1–H3 ve çoklu referans birim/entegrasyon testleri (7 test)
```

---

## Kurulum ve Çalıştırma

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Birim Testlerini Çalıştırma

```powershell
python tests/test_pipeline.py
# veya
pytest -v
```

### H3 Değerlendirme ve CEDAR Kıyaslamasını Çalıştırma

```powershell
python evaluate_h3.py
# Yerel CEDAR klasörü (full_org, full_forg) mevcutsa:
python evaluate_h3.py --cedar-dir "YOL\cedar" --maks-yazar 55
```

### Streamlit Arayüzünü Başlatma (Yerel veya Telefon / Web)

```powershell
# Sadece bilgisayar:
streamlit run app.py

# Aynı Wi-Fi / iPhone Hotspot üzerinden telefondan erişim:
streamlit run app.py --server.address 0.0.0.0
```

> **Ücretsiz Web Yayını (Streamlit Community Cloud):** Bu depo `requirements.txt` ve `packages.txt` dosyalarıyla doğrudan [share.streamlit.io](https://share.streamlit.io) üzerinde 1 dakikada `https://` adresli web uygulaması olarak yayınlanabilir (iPhone Safari'den *"Ana Ekrana Ekle"* ile uygulama gibi açılabilir).

Ayrıntılı satır ve slayt açıklamaları ile sözlü savunma soru-cevapları için [KOD_ACIKLAMASI.md](KOD_ACIKLAMASI.md) dosyasına bakabilirsiniz.
