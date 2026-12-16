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
- **`beyaz_kagit_bolgesi_bul` / `imza_profili_cikar` / `imzalari_karsilastir` (`src/comparison.py`)**: Ders 4 (`HSV`/`CIELAB`), Ders 9 (`Sobel`), Ders 11 (`MORPH_OPEN`, `binary_fill_holes`, `findContours`, `dilate`) ve `EDT` kullanarak masa veya kitap kapağı üzerindeki beyaz kağıdı/not kağıdını otomatik ayıklar, uzak küçük lekeleri temizler ve imzayı kırpar. Kamera uzaklığına, hafif eğime ve doğal el kaymalarına dayanıklı kayma-toleranslı 8×16 harita (Ders 8 `GaussianBlur`), yatay/dikey projeksiyon, Ders 9 Sobel 8-yön yazı eğimi histogramı ve Ders 11 `cv2.HuMoments` çıkararak 1 veya çoklu (2–4+) referansla `%0–%100` uyum ve 3 kademeli (`Uyuşuyor / Riskli / Uyuşmuyor`) karar verir.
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

## 3. Sözlü Savunma İçin Muhtemel 10 Soru ve Net Cevaplar

### 1) Neden RGB/Gri yerine CIELAB `L*` kanalını kullandın?
İmzalar mavi, siyah veya kırmızı tükenmez kalemle ve bazen hafif sararmış kağıtlara atılır. CIELAB renk uzayı parlaklığı (`L*`) renk bilgisinden (`a*, b*`) ayırdığı için mürekkep rengi ne olursa olsun kağıt-mürekkep parlaklık farkını bozulmadan yakalar.

### 2) Neden `cv2.THRESH_BINARY` yerine `cv2.THRESH_BINARY_INV` kullandın?
Ders 11'de gördüğümüz gibi OpenCV ve morfolojik işlemler beyaz (`255`) pikselleri nesne, siyah (`0`) pikselleri arka plan kabul eder. İmza beyaz kağıt üzerinde koyu mürekkepten oluştuğu için `THRESH_BINARY_INV` kullanarak koyu mürekkebi beyaz (`255`) ön plana çevirdik.

### 3) Neden Global Otsu yerine Adaptif Gauss eşiklemeyi tercih ettin?
Global Otsu tüm resim için tek bir eşik değeri (`T`) seçer. Kağıdın bir köşesine gölge düştüğünde gölgeli kağıt pikselleri Otsu eşiğinin altında kalıp mürekkep gibi beyaz işaretlenir. `ADAPTIVE_THRESH_GAUSSIAN_C` ise her pikselin `51×51` komşuluğuna Gauss ağırlıklı ayrı yerel eşik hesaplayarak gölgeyi eler.

### 4) Eşiklemeden önce neden sırasıyla `medianBlur` ve `GaussianBlur` uyguladın?
Ders 8'de işlendiği gibi, tuz-biber (noktasal) gürültülerde ortalama/Gauss filtreleri noktayı yayarak bulanıklaştırır; `medianBlur` ise aykırı 0/255 noktalarını kenarları bozmadan tamamen siler. Ardından uygulanan hafif `GaussianBlur` ince kağıt dokusu ve sensör grenini yumuşatarak adaptif eşiklemede nokta gürültüsü çıkmasını önler.

### 5) `MORPH_OPEN` (Açma) ile `MORPH_CLOSE` (Kapama) arasındaki fark nedir ve projede ne işe yaradılar?
Açma (`(A ⊖ B) ⊕ B`) önce aşındırma sonra genleşme yapar; arka planda kalmış küçük izole beyaz gürültü noktalarını siler. Kapama (`(A ⊕ B) ⊖ B`) ise önce genleşme sonra aşındırma yapar; kağıt lifi yüzünden çizgi içinde oluşan 1–2 piksellik mikro kopuklukları birleştirir.

### 6) Sınır çıkarımında hangi formülü kullandın ve neden `cv2.subtract` seçtin?
Ders 11'deki $\beta(A) = A - (A \ominus B)$ formülünü kullandım: temizlenmiş maskeden `3×3` çekirdekle aşındırılmış halini çıkardım. `cv2.subtract` fonksiyonu taşmayı (underflow) otomatik olarak 0'da kestiği için `uint8` matriste negatif taşma hatası oluşmaz.

### 7) `binary_fill_holes` uygularken 'o' veya 'e' gibi harflerin içi neden dolmadı?
`scipy.ndimage.binary_fill_holes` tüm kapalı boşlukları doldurur. Bu yüzden yalnızca orijinal maskeyle farkından çıkan küçük (`<= 45 piksel`) kapalı iğne deliklerini maskeye ekledik; geniş harf halkaları ise açık bırakıldı.

### 8) İskelet çıkardıktan sonra çizgi kalınlığını nasıl ölçtün?
`skimage.morphology.thin` ile 1 piksel kalınlığında orta eksen iskeletini çıkardık. Ardından `scipy.ndimage.distance_transform_edt` ile her mürekkep pikselinin en yakın kenara Öklid uzaklığını (yarıçapı) hesaplayıp iskelet üzerindeki değerleri 2 ile çarparak piksel cinsinden gerçek çizgi kalınlığını bulduk.

### 9) El titremesini `Sobel` ve `Canny` ile nasıl ölçtün ve neden kalınlığa göre `5×5`/`7×7` pencere seçtin?
Ders 9'daki `cv2.Sobel` (büyüklük $\sqrt{g_x^2+g_y^2}$ ve yön $\text{atan2}(g_y, g_x)$) ve `cv2.Canny` kenar çıkarımını hem normal görüntüye hem de `GaussianBlur` ile yumuşatılmış görüntüye uyguladık. İnce 4–5 piksellik kalem çizgilerinde `9×9` bulanıklaştırma çizginin kendisini erittiği için ortalama kalınlık 6.5 px altındaysa `5×5`, üzerinde ise `7×7` pencere seçtik; böylece her kalınlıkta yüksek frekanslı tırtıkları doğru yakaladık.

### 10) Duraksama noktası (blob) ile normal iki çizgi kesişimini (X-kavşağı) nasıl ayırt ettin?
İki çizgi kesiştiğinde geometrik olarak genişlik biraz artar ama her kesişim duraksama değildir. `cv2.filter2D` ile iskelette 3 veya daha fazla komşusu olan kavşak noktalarını bulduk; kavşak bölgelerinde yalnızca çok belirgin kalınlık şişmesi veya Black-Hat mürekkep koyuluğu birikmesi varsa duraksama (blob) olarak kabul ettik.
