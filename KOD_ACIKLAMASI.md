# Kod Açıklaması ve Sözlü Savunma Çalışma Rehberi (`KOD_ACIKLAMASI.md`)

**Ders:** YZM209 – Sayısal Görüntü İşleme  
**Proje:** İmza Görüntülerinde Adaptif Eşikleme ve Morfolojik İnceltme ile Mürekkep Kalınlığı ve Tereddüt Analiz Sistemi

Bu belge, projedeki her dosya ve fonksiyonun ne yaptığını, hangi kod satırının hangi ders slaytına (**Ders 2 – Ders 11**) dayandığını ve hocamızın sözlü savunmada sorabileceği muhtemel soruların net cevaplarını özetler.

---

## 1. Dosya ve Fonksiyon Özetleri

### `src/preprocessing.py` (Ön İşleme Modülü)
- **`goruntu_hazirla(goruntu, maks_boyut)`**: Girdi görüntüsünü tek tip 3 kanallı `BGR uint8` formatına getirir ve saydam PNG arka planını beyaz kağıtla birleştirir. Çok büyük telefon fotoğraflarını `cv2.resize` ile küçülterek ön işlemenin 150 ms altında kalmasını sağlar.
- **`dogrusal_kontrast_germe(kanal)`**: Ders 5 slaytındaki `(img - mn) / (mx - mn) * 255` formülünü uygulayarak dar parlaklık aralığındaki sönük taramaları tüm `0–255` gri aralığına yayar.
- **`on_isleme_uygula(...)`**: Görüntüyü gri tona (`COLOR_BGR2GRAY`) ve CIELAB `L*` parlaklık kanalına (`COLOR_BGR2LAB`) ayırır; kontrast germe, `cv2.calcHist` histogram hesabı, `medianBlur` ve `GaussianBlur` gürültü giderme uygular. Ardından `255 - L` ile negatifi ve `MORPH_BLACKHAT` ile gölgeden bağımsız mürekkep koyuluğu haritasını üretir.

### `src/thresholding.py` (Eşikleme Modülü)
- **`gecerli_blok_boyutu_sec(goruntu_sekli, blok_boyutu)`**: Adaptif eşikleme için pencere boyutunun tek sayı ve görüntü boyutundan küçük olmasını garantiler.
- **`esikleme_karsilastir(...)`**: Aynı `gurultusuz_l` görüntüsüne hem Global Otsu (`cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU`) hem de Adaptif Gauss (`cv2.ADAPTIVE_THRESH_GAUSSIAN_C`) uygular. İki yöntemin arka plan yanlış pozitif piksel oranlarını (FPR) karşılaştırarak Adaptif eşiklemenin gölge altındaki başarımını hesaplar.

### `src/morphology.py` (Morfoloji ve İskelet Modülü)
- **`kucuk_bilesenleri_sil(ikili_maske, min_alan)`**: `cv2.connectedComponentsWithStats` ile 10 pikselden küçük izole gürültü noktalarını temizler.
- **`kucuk_delikleri_doldur(ikili_maske, maks_delik_alani)`**: `scipy.ndimage.binary_fill_holes` ile kağıt lifi kaynaklı küçük iç boşlukları doldurur ancak 'o', 'e' gibi büyük harf gözlerini korumak için sadece küçük delikleri ekler.
- **`kopukluk_orani_hesapla(iskelet_bool)`**: `cv2.filter2D` konvolüsyonuyla iskelette tek komşusu olan uç noktaları bulur ve birbirine 4 pikselden yakın kopuk uç çiftlerini sayarak yüzde kopukluk oranını hesaplar.
- **`bir_piksel_uyumu_hesapla(iskelet_bool)`**: `2×2` çekirdekle `cv2.filter2D` uygulayarak iskelette kalın `2×2` blok kalmadığını (%100 1 piksel incelik) doğrular.
- **`morfolojik_analiz_yap(ikili_maske, yontem)`**: Açma (`MORPH_OPEN`), kapama (`MORPH_CLOSE`), küçük delik doldurma, sınır çıkarımı (`beta(A) = A - (A erode B)`), morfolojik gradyan (`MORPH_GRADIENT`), `thin`/`skeletonize` ve `distance_transform_edt` işlemlerini sırayla yürütür.

### `src/features.py` (Öznitelik Çıkarım Modülü)
- **`duraksama_noktalarini_bul(...)`**: Öklid uzaklık haritasında taban yarıçapın 1.38 katını aşan şişme bölgelerini seçer; `cv2.filter2D` ile normal X/T kesişim (kavşak) noktalarını ayırır ve `cv2.connectedComponentsWithStats` ile her duraksama blobunun merkez ve şiddetini listeler.
- **`kenar_titremesi_hesapla(...)`**: `cv2.Sobel` (`gx, gy`, büyüklük ve `arctan2` yön açısı) ile `cv2.Canny` kenar haritasını hem ham görüntüye hem de çizgi kalınlığına uyarlı (`5×5` veya `7×7`) `cv2.GaussianBlur` ile yumuşatılmış görüntüye uygular. İki ölçek arasındaki açı salınımı, Canny kenar fazlalığı ve morfolojik sınır pürüzlülüğünü birleştirerek 0–1 arası titreme indeksi üretir.
- **`oznitelik_cikar(...)`**: Çizgi kalınlığı ortalaması/varyansı/CV'sini, iskelet boyunca mürekkep yoğunluğunu, duraksama blob sayısını ve kenar titreme indeksini tek sözlükte toplar.

### `src/scoring.py` (Tereddüt Puanlama ve Isı Haritası)
- **`tereddut_seviyesi_belirle(skor)`**: 0–100 arasındaki toplam skoru 4 Türkçe risk seviyesine ve renk koduna eşler.
- **`isi_haritasi_olustur(...)`**: Kalınlık aşımı, mürekkep koyuluğu, kenar salınımı ve duraksama odaklarını `cv2.GaussianBlur` ile birleştirip Ders 4'teki `cv2.COLORMAP_JET` veya `COLORMAP_HOT` ile renklendirir ve `cv2.addWeighted` ile imza üzerine bindirir.
- **`tereddut_skoru_hesapla(...)`**: Kalınlık değişkenliği (%25), duraksama blob yoğunluğu (%30), kenar titremesi (%30) ve mürekkep/kopukluk (%15) alt skorlarından 0–100 Tereddüt Skoru ve Türkçe yorum maddeleri üretir.

### `src/comparison.py`, `src/pipeline.py`, `src/samples.py`, `evaluate_h3.py`, `app.py` ve `tests/test_pipeline.py`
- **`beyaz_kagit_bolgesi_bul` / `aydinlatma_dengele` / `imza_profili_cikar` / `imzalari_karsilastir` (`src/comparison.py` — v4.5)**: 400px ön-tarama ile Ders 4 (`HSV`/`CIELAB`), Ders 9 (`Sobel`), Ders 11 (`MORPH_OPEN`, `binary_fill_holes`, `findContours`, `dilate`) ve `EDT` kullanarak masa/kitap kapağı üzerindeki beyaz kağıdı tam 1400px kalitesinden otomatik ayıklar; ardından `aydinlatma_dengele` ile CIELAB `L*` kanalında geniş elips kapama (`MORPH_CLOSE`) yaparak telefon/lamba gölgelerini yumuşakça dengeler. Sonrasında **Ders 9 Bölgesel Sobel Yön Izgarası (`4×6×8`)**, **Uzamsal Basış Noktası Haritası (`4×6` `EDT × Black-Hat`)**, **Ders 11 Kapalı Halka Topolojisi (`binary_fill_holes`)**, **Ders 2 Üst/Alt Zarf Profili**, kayma-toleranslı `8×16` harita ve `cv2.HuMoments` ile 1 veya çoklu referansta `%0–%100` uyum ve 3 kademeli (`Uyuşuyor / Riskli / Uyuşmuyor`) karar verir.
- **`imza_analiz_et(...)` (`src/pipeline.py`)**: Ön işleme, eşikleme, morfoloji, öznitelik çıkarımı ve puanlama fonksiyonlarını sırayla çağırır, her adımın süresini ölçer ve H1–H3 başarı hedeflerini denetler.
- **`akici_imza_uret` / `tereddutlu_imza_uret` (`src/samples.py`)**: Testler ve demo ekranı için kontrollü temiz/gölgeli, akıcı/titrek sentetik imza görüntüleri oluşturur.
- **`evaluate_h3.py`**: Akıcı/tereddütlü ve mobil kamera benzetimli test seti ile (mevcutsa) CEDAR veri kümesi üzerinde H1–H3 sınıflandırma başarımını (Doğruluk, Kesinlik, Duyarlılık, F1, karmaşıklık matrisi ve ortalama ms) ölçer.
- **`main()` (`app.py`)**: Ana ekranda telefon/sunum dostu çoklu referanslı imza doğrulama akışını (`Referans Ekle → Test Ekle → Sonuçlandır`), ikinci modda ise tüm H1–H4 teknik aşamalarını (`Matplotlib` histogram, Otsu vs Adaptif, Morfoloji, Sobel/Canny, yakınlaştırma ve H3 doğrulaması) sunar; `PIL.ImageOps.exif_transpose` ile iPhone fotoğraf yönünü otomatik düzeltir.
- **`tests/test_pipeline.py`**: Tüm modüllerin matematiksel doğruluğunu, çoklu referans karşılaştırma ayrımını ve H1 (`<150 ms`, `>=%30` FP azalma), H2 (`<%2` kopukluk), H3 (`<1 sn`, sınıflandırma ayrımı) hedeflerini doğrular (7 test).

---

## 2. Ders Slaytları (Ders 2–11) ile Kod Eşleşme Tablosu

| Ders Slaytı | Konu / Yöntem | Projede Kullanıldığı Yer (Dosya ve İşlem) |
|---|---|---|
| **Ders 2** | `cv2.imread` / `imdecode`, `COLOR_BGR2GRAY`, matris dilimleme | `src/preprocessing.py` (`goruntu_hazirla`, `cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)`), `app.py` (`yuklenen_dosyayi_oku`, `bgr_to_rgb`) |
| **Ders 4** | `COLOR_BGR2LAB` (`L` kanalı) ve `cv2.applyColorMap` (`JET`/`HOT`) | `src/preprocessing.py` (`lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)`, `l_ham = lab[:, :, 0]`), `src/scoring.py` (`COLORMAP_JET` / `COLORMAP_HOT`) |
| **Ders 5** | Doğrusal kontrast germe ve görüntü negatifi (`255 - img`) | `src/preprocessing.py` (`dogrusal_kontrast_germe`: `(img - mn)/(mx - mn) * 255`, `negatif_l = 255 - gurultusuz_l`) |
| **Ders 6** | Histogram hesabı (`cv2.calcHist`) ve eşitleme (`cv2.equalizeHist`) | `src/preprocessing.py` (`cv2.calcHist`, `cv2.equalizeHist`), `app.py` (`histogram_grafigi_ciz`) |
| **Ders 7** | 2B konvolüsyon (`cv2.filter2D`) | `src/morphology.py` (uç nokta ve 2×2 blok sayımı), `src/features.py` (kavşak komşuluk sayımı) |
| **Ders 8** | Uzamsal gürültü giderme (`cv2.medianBlur`, `cv2.GaussianBlur`) | `src/preprocessing.py` (`medianBlur` + `GaussianBlur`), `src/features.py` ve `src/scoring.py` (`GaussianBlur`) |
| **Ders 9** | Sobel (`gx, gy`, büyüklük, `atan2` yön) ve `cv2.Canny` | `src/features.py` (`kenar_titremesi_hesapla`: `cv2.Sobel`, `np.sqrt(gx**2 + gy**2)`, `np.arctan2(gy, gx)`, `cv2.Canny`) |
| **Ders 10** | Global Otsu (`THRESH_OTSU`) vs Adaptif Gauss (`ADAPTIVE_THRESH_GAUSSIAN_C`) ve `THRESH_BINARY_INV` | `src/thresholding.py` (`esikleme_karsilastir`: Otsu ve Adaptif kıyaslaması) |
| **Ders 11** | Yapısal eleman, `erode`, `dilate`, `MORPH_OPEN`, `MORPH_CLOSE`, `MORPH_GRADIENT`, `MORPH_BLACKHAT`, `beta(A)=A-(A erode B)`, `thin`/`skeletonize`, `binary_fill_holes` | `src/preprocessing.py` (`MORPH_BLACKHAT`), `src/morphology.py` (tüm morfolojik adımlar, sınır çıkarımı, `thin`/`skeletonize`, `binary_fill_holes`) |

---

## 3. Sözlü Savunma İçin Muhtemel 15 Soru ve İnsan Diliyle Net Cevaplar

### 1) Neden RGB/Gri yerine CIELAB `L*` kanalını kullandın?
İmzalar mavi, siyah veya kırmızı kalemle ve bazen sarımsı ışık altındaki kağıtlara atılır. CIELAB renk uzayı parlaklığı (`L*`) renk bilgisinden (`a*, b*`) ayırdığı için kalem ya da ışık rengi değişse bile kağıt ile mürekkep arasındaki parlaklık farkını bozulmadan yakalar.

### 2) Tuz-biber gürültüsü mü kullandın, nasıl temizledin?
Sentetik test görüntülerinde gerçek kamera bozulmasını test etmek için tuz-biber gürültüsü ekledik. Ön işleme aşamasında ise bunu temizlemek için **Medyan filtre (`cv2.medianBlur`)** kullandık. Çünkü ortalama veya Gauss filtresi siyah/beyaz nokta gürültüsünü etrafa yayıp bulanıklaştırır; Medyan filtre ise komşuluktaki ortanca değeri seçtiği için aykırı noktaları kenarları bozmadan tamamen siler. Ardından hafif bir **Gauss filtresi (`cv2.GaussianBlur`)** ile kağıt dokusu yumuşatılır.

### 3) Sensörün yok, kağıt fotoğrafından basınç noktalarını (`D1..Dn`) nasıl aldın?
Kalem sensörü olmadan fiziksel basınç kağıtta iki görsel iz bırakır: (1) kalem bastırılıp yavaşladıkça **çizgi kalınlaşır**, (2) aynı yerde bekledikçe **mürekkep koyulaşır**. Biz 1 piksel iskelet üzerinde **Öklid Uzaklık Dönüşümü (`distance_transform_edt`)** ile çizgi kalınlığını (`w = 2 × EDT`), **Black-Hat (`MORPH_BLACKHAT`)** ile de gölgeden bağımsız mürekkep koyuluğunu ölçüyoruz. Normal kalınlığı `%38` (`1.38×`) aşan şişkin bölgeleri `cv2.connectedComponentsWithStats` ile ayrı ayrı bulup basınç/duraksama noktası (`D1..Dn`) olarak işaretliyoruz.

### 4) Normal iki çizgi kesişimi (X-kavşağı) neden yanlışlıkla basınç noktası çıkmıyor?
İki çizgi üst üste geçtiğinde geometrik olarak genişlik artar ama bu her zaman duraksama değildir. `cv2.filter2D` konvolüsyonuyla iskelette 3 veya daha fazla komşusu olan kesişim (kavşak) noktalarını tespit ediyoruz; kavşak bölgesinde yalnızca çok aşırı kalınlık şişmesi (`>= 1.65×`) veya ekstra mürekkep koyulaşması varsa duraksama sayıyoruz.

### 5) Neden `cv2.THRESH_BINARY` yerine `cv2.THRESH_BINARY_INV` kullandın?
OpenCV ve morfoloji fonksiyonları beyaz (`255`) pikselleri nesne, siyah (`0`) pikselleri arka plan kabul eder. Kağıt beyaz, mürekkep koyu olduğu için `THRESH_BINARY_INV` ile koyu mürekkebi beyaz (`255`) ön plana çevirdik.

### 6) Neden Global Otsu yerine Adaptif Gauss eşiklemeyi tercih ettin?
Global Otsu tüm resim için tek bir eşik değeri (`T`) seçer. Kağıdın bir köşesine gölge düştüğünde gölgeli kağıt Otsu eşiğinin altında kalıp mürekkep gibi beyaz işaretlenir (`~%32` hata). `ADAPTIVE_THRESH_GAUSSIAN_C` ise her pikselin `51×51` çevresine Gauss ağırlıklı kendi yerel eşiğini hesaplayarak gölgeyi eler (arka plan hatasında `%97+` azalma).

### 7) `MORPH_OPEN` (Açma) ile `MORPH_CLOSE` (Kapama) arasındaki fark nedir?
Açma (`önce aşındırma, sonra genleşme`) arka plandaki küçük izole beyaz gürültü noktalarını siler. Kapama (`önce genleşme, sonra aşındırma`) ise kağıt lifi nedeniyle çizgi içinde oluşan 1–2 piksellik mikro kopuklukları birleştirir.

### 8) Sınır çıkarımında hangi formülü kullandın ve neden `cv2.subtract` seçtin?
Ders 11'deki $\beta(A) = A - (A \ominus B)$ formülünü kullandım: temiz maskeden `3×3` çekirdekle aşındırılmış hâlini çıkardım. `cv2.subtract` negatif değerleri otomatik `0` yaptığı için `uint8` matriste taşma (wrap-around) hatası oluşmaz.

### 9) `binary_fill_holes` uygularken 'o' veya 'e' gibi harflerin içi neden dolmadı?
`scipy.ndimage.binary_fill_holes` tüm kapalı boşlukları doldurur; biz orijinal maskeyle farkını alıp sadece `45 piksel` ve altındaki küçük iğne deliklerini doldurduk. Harf gözleri büyük olduğu için açık kaldı.

### 10) İskeletin gerçekten 1 piksel kalınlığında ve kopuksuz olduğunu nasıl doğruladın?
`skimage.morphology.thin` uyguladıktan sonra `cv2.filter2D` ile `2×2` tam dolu blok taraması yaptık (hiç `2×2` blok yoksa `%100` 1-px uyumlu). Kopukluk için de `3×3` komşuluk çekirdeğiyle tek komşulu uç noktaları bulup birbirine 4 pikselden yakın kırık uç çiftlerini saydık (CEDAR 2.200 imzada `%0.0019 < %2`).

### 11) El titremesini Sobel ve Canny ile nasıl ölçtün, `atan2` ne işe yaradı?
Ders 9'daki `cv2.Sobel` ile yatay (`gx`) ve dikey (`gy`) türevlerden hem gradyan büyüklüğünü ($\sqrt{g_x^2+g_y^2}$) hem de `np.arctan2(gy, gx)` ile kenarın yön açısını bulduk. Görüntüyü çizgi kalınlığına göre `5×5` veya `7×7` Gauss ile hafifçe yumuşatıp tekrar Sobel/Canny aldık. Akıcı imzada açı yönü neredeyse değişmez; titrek imzada ise tırtıklar eridiği için açı sapması ve Canny kenar farkı yükselir.

### 12) Aynı kişi birebir aynı imzayı atamaz; el kayması ve farklı bastırmaya nasıl tolerans verdin?
Piksel-piksel üst üste çakıştırma yapmıyoruz. Önce imzayı otomatik kırpıp standart `64×128` boyuta alıyoruz (telefonu yakın/uzak tutma etkisini siler). `8×16` yoğunluk haritasını `cv2.GaussianBlur` ile yumuşatıp `±1` hücre kaydırarak en iyi uyumu buluyoruz (harf biraz kaysa bile eşleşir). Ayrıca dairesel yumuşatmalı **8-yönlü Sobel yazı eğimi histogramı** `±10°` bilek eğimini, esnek baskı toleransı da hafif sert/hafif bastırmayı tolere ediyor.

### 13) Fotoğrafta masa veya kitap kapağı varken sadece beyaz kağıdı nasıl ayırdın?
Ders 4'teki `HSV` (doygunluk `S`) ve `CIELAB` (`L*`) kanallarını birlikte kullandık: beyaz kağıt hem parlak (`L*` yüksek) hem renksizdir (`S` düşük). Ders 9 Sobel ile kağıt kenar duvarlarını ayırıp Ders 11 açma, `binary_fill_holes` ve `EDT` iç yarıçapıyla en büyük düz kağıt dikdörtgenini bulup otomatik kırptık.

### 14) Neden derin öğrenme (CNN/AI) kullanmadın?
YZM209 dersinin amacı temel sayısal görüntü işleme yöntemlerini kavramak. Derin öğrenme kara kutudur ve GPU ister; bizim sistemimiz tamamen klasik yöntemlerle her pikselin neden puan aldığını ısı haritası ve metriklerle açıklayabiliyor ve CPU'da `~75–125 ms` gibi çok hızlı çalışıyor.

### 15) `app.py` içindeki `st.session_state` ve `ImageOps.exif_transpose` ne işe yarıyor?
Streamlit her buton tıklamasında kodu baştan çalıştırır; kullanıcının eklediği çoklu referans fotoğraflarının silinmemesi için bunları `st.session_state` hafızasında saklıyoruz. `ImageOps.exif_transpose` ise iPhone kamerasından gelen fotoğrafların yan veya ters dönmesini otomatik düzeltiyor.
