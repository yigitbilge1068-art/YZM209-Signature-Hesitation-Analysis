"""
Morfolojik İşlemler ve İskeletleştirme Modülü (`src/morphology.py`).

Ders 7, 11 ve SciPy slaytlarındaki temel morfolojik araçları kullanır:
- Yapısal eleman oluşturma (np.ones, cv2.getStructuringElement)
- Morfolojik açma ve kapama (MORPH_OPEN, MORPH_CLOSE)
- Küçük kapalı deliklerin doldurulması (scipy.ndimage.binary_fill_holes)
- Sınır çıkarımı: beta(A) = A - (A erode B) (cv2.erode + cv2.subtract)
- Morfolojik gradyan (MORPH_GRADIENT)
- 1 piksel kalınlığında inceltme/iskeletleştirme (skimage.morphology.thin / skeletonize)
- Öklid uzaklık dönüşümü (scipy.ndimage.distance_transform_edt)
"""

import time

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from skimage.morphology import skeletonize, thin


# [Ders 11 - Bağlı Bileşen Gürültü Temizliği]: Küçük izole beyaz gürültü parçalarını maskeden temizler.
def kucuk_bilesenleri_sil(ikili_maske: np.ndarray, min_alan: int = 10) -> np.ndarray:
    """Belirtilen piksel alanından küçük izole beyaz parçaları siler."""
    if min_alan <= 1 or np.count_nonzero(ikili_maske) == 0:
        return ikili_maske.copy()

    etiket_sayisi, etiketler, istatistikler, _ = cv2.connectedComponentsWithStats(
        ikili_maske, connectivity=8
    )
    temiz = np.zeros_like(ikili_maske)
    for etiket in range(1, etiket_sayisi):
        alan = int(istatistikler[etiket, cv2.CC_STAT_AREA])
        if alan >= min_alan:
            temiz[etiketler == etiket] = 255
    return temiz


# [Ders 11 - Delik Doldurma]: binary_fill_holes ile harf halkalarını kapatmadan küçük mürekkep boşluklarını doldurur.
def kucuk_delikleri_doldur(ikili_maske: np.ndarray, maks_delik_alani: int = 45) -> np.ndarray:
    """Mürekkep çizgisi içindeki yalnızca küçük iğne deliklerini doldurur."""
    maske_bool = ikili_maske > 0
    tum_dolu = binary_fill_holes(maske_bool)
    delikler_u8 = np.where(tum_dolu & (~maske_bool), np.uint8(255), np.uint8(0))

    if np.count_nonzero(delikler_u8) == 0:
        return ikili_maske.copy()

    sonuc = ikili_maske.copy()
    etiket_sayisi, etiketler, istatistikler, _ = cv2.connectedComponentsWithStats(
        delikler_u8, connectivity=8
    )
    for etiket in range(1, etiket_sayisi):
        alan = int(istatistikler[etiket, cv2.CC_STAT_AREA])
        if alan <= maks_delik_alani:
            sonuc[etiketler == etiket] = 255
    return sonuc


# [Ders 7 & Ders 11 - Kopukluk Analizi]: filter2D ile iskelet uçlarını bulup yakın kırık çiftlerini sayar.
def kopukluk_orani_hesapla(iskelet_bool: np.ndarray, maks_mesafe: float = 4.0) -> tuple[int, int, float]:
    """İskelet bileşen sayısını, yakın kırık uç çiftlerini ve yüzde kopukluk oranını döndürür."""
    toplam_iskelet_px = int(np.count_nonzero(iskelet_bool))
    if toplam_iskelet_px == 0:
        return 0, 0, 0.0

    iskelet_u8 = np.where(iskelet_bool, np.uint8(1), np.uint8(0))
    etiket_sayisi, etiketler = cv2.connectedComponents(iskelet_u8, connectivity=8)
    bilesen_sayisi = max(0, etiket_sayisi - 1)
    if bilesen_sayisi <= 1:
        return bilesen_sayisi, 0, 0.0

    # [Ders 7 - 2B Konvolüsyon ile Komşuluk Sayımı]: Bir pikselin çevresindeki 8 komşu sayısını hesaplar.
    komsu_cekirdek = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    komsu_sayisi = cv2.filter2D(iskelet_u8, cv2.CV_16U, komsu_cekirdek)
    uc_noktalar = np.argwhere(iskelet_bool & (komsu_sayisi == 1))

    kirik_ciftler: set[tuple[int, int]] = set()
    for i in range(len(uc_noktalar)):
        y1, x1 = int(uc_noktalar[i, 0]), int(uc_noktalar[i, 1])
        e1 = int(etiketler[y1, x1])
        for j in range(i + 1, len(uc_noktalar)):
            y2, x2 = int(uc_noktalar[j, 0]), int(uc_noktalar[j, 1])
            e2 = int(etiketler[y2, x2])
            if e1 != e2 and e1 > 0 and e2 > 0:
                mesafe = float(np.sqrt((y1 - y2) ** 2 + (x1 - x2) ** 2))
                if mesafe <= maks_mesafe:
                    kirik_ciftler.add((min(e1, e2), max(e1, e2)))

    kirik_sayisi = len(kirik_ciftler)
    kopukluk_yuzde = (kirik_sayisi / float(toplam_iskelet_px)) * 100.0
    return bilesen_sayisi, kirik_sayisi, float(kopukluk_yuzde)


# [Ders 7 - 1 Piksel Kalınlık Kontrolü]: 2x2 tam dolu blok olup olmadığını konvolüsyonla denetler.
def bir_piksel_uyumu_hesapla(iskelet_bool: np.ndarray) -> float:
    """İskeletin 2x2 kalın blok içermeme (1 piksel incelik) oranını yüzde olarak verir."""
    toplam_px = int(np.count_nonzero(iskelet_bool))
    if toplam_px == 0:
        return 100.0

    # 2x2'lik bir karede 4 pikselin tamamı beyazsa (toplam == 4) iskelet orada 1 pikselden kalındır
    iskelet_u8 = np.where(iskelet_bool, np.uint8(1), np.uint8(0))
    kare_2x2 = np.ones((2, 2), dtype=np.uint8)
    blok_toplam = cv2.filter2D(iskelet_u8, cv2.CV_16U, kare_2x2, anchor=(0, 0))
    ihlal_sayisi = int(np.sum(blok_toplam[:-1, :-1] == 4))
    return float(max(0.0, 100.0 * (1.0 - ihlal_sayisi / float(toplam_px))))


# [Ders 11 - Tam Morfoloji ve İnceltme Akışı]: Açma, kapama, delik doldurma, sınır, iskelet ve EDT uygular.
def morfolojik_analiz_yap(ikili_maske: np.ndarray, yontem: str = "thin") -> dict:
    """İkili imza maskesine morfolojik işlemler, inceltme ve uzaklık dönüşümü uygular."""
    baslangic = time.perf_counter()
    maske_u8 = np.where(ikili_maske > 0, np.uint8(255), np.uint8(0))

    # [Ders 11 - Yapısal Elemanlar]: Açma, kapama ve sınır çıkarımı için küçük şablonlar tanımlanır.
    acma_cekirdek = np.ones((2, 2), dtype=np.uint8)
    kapama_cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sinir_cekirdek = np.ones((3, 3), dtype=np.uint8)

    # [Ders 11 - Morfolojik Açma]: Önce 10 pikselden küçük nokta gürültülerini ve ince çıkıntıları siler.
    # Çok ince tükenmez kalem imzalarında açma çizginin yarısından fazlasını eritirse açmayı atlayıp çizgiyi korur.
    temiz_nokta = kucuk_bilesenleri_sil(maske_u8, min_alan=10)
    acma_aday = cv2.morphologyEx(temiz_nokta, cv2.MORPH_OPEN, acma_cekirdek)
    if np.count_nonzero(temiz_nokta) > 0 and (
        np.count_nonzero(acma_aday) >= 0.45 * np.count_nonzero(temiz_nokta)
    ):
        acilmis_maske = acma_aday
    else:
        acilmis_maske = temiz_nokta

    # [Ders 11 - Morfolojik Kapama]: Çizgi üzerindeki mikro boşlukları birleştirir.
    kapanmis_maske = cv2.morphologyEx(acilmis_maske, cv2.MORPH_CLOSE, kapama_cekirdek)

    # [Ders 11 - Delik Doldurma]: Çizgi içindeki kapalı küçük boşlukları doldurur.
    temiz_maske = kucuk_delikleri_doldur(kapanmis_maske, maks_delik_alani=45)
    temiz_maske = kucuk_bilesenleri_sil(temiz_maske, min_alan=10)

    # [Ders 11 - Sınır Çıkarımı]: beta(A) = A - (A erode B) formülü ile dış sınırı çıkarır.
    asinma = cv2.erode(temiz_maske, sinir_cekirdek)
    sinir_maskesi = cv2.subtract(temiz_maske, asinma)

    # [Ders 11 - Morfolojik Gradyan]: (A dilate B) - (A erode B) ile kalın konturu üretir.
    morfolojik_gradyan = cv2.morphologyEx(temiz_maske, cv2.MORPH_GRADIENT, sinir_cekirdek)

    # [Ders 11 - İnceltme / İskeletleştirme]: skimage.morphology.thin veya skeletonize ile 1 px iskelet çıkarır.
    temiz_bool = temiz_maske > 0
    if not np.any(temiz_bool):
        iskelet_bool = np.zeros_like(temiz_bool, dtype=bool)
    elif yontem == "skeletonize":
        iskelet_bool = skeletonize(temiz_bool).astype(bool)
    else:
        iskelet_bool = thin(temiz_bool).astype(bool)

    iskelet_maskesi = np.where(iskelet_bool, np.uint8(255), np.uint8(0))

    # [Ders 11 - Bütünlük ve İncelik Kontrolü]: İskelet kopukluk oranı (< %2) ve 1-px uyumu ölçülür.
    etiket_sayisi, _ = cv2.connectedComponents(temiz_maske, connectivity=8)
    maske_bilesen_sayisi = max(0, etiket_sayisi - 1)
    iskelet_bilesen_sayisi, kirik_sayisi, kopukluk_yuzde = kopukluk_orani_hesapla(iskelet_bool)
    fazla_parca = max(0, iskelet_bilesen_sayisi - maske_bilesen_sayisi)
    iskelet_piksel_sayisi = int(np.count_nonzero(iskelet_bool))
    if iskelet_piksel_sayisi > 0 and fazla_parca > 0:
        kopukluk_yuzde = ((kirik_sayisi + fazla_parca) / float(iskelet_piksel_sayisi)) * 100.0
    bir_piksel_uyum = bir_piksel_uyumu_hesapla(iskelet_bool)

    # [Uzaklık Dönüşümü - EDT]: Her mürekkep pikselinin en yakın kenara uzaklığını (yarıçapı) hesaplar.
    # İskelet tam ortadan geçtiği için yarıçapı 2 ile çarpınca gerçek çizgi kalınlığını (piksel) buluruz.
    uzaklik_haritasi = distance_transform_edt(temiz_bool).astype(np.float32)
    iskelet_kalinliklari = (2.0 * uzaklik_haritasi[iskelet_bool]).astype(np.float32)

    sure_ms = (time.perf_counter() - baslangic) * 1000.0
    return {
        "acilmis_maske": acilmis_maske,
        "temiz_maske": temiz_maske,
        "sinir_maskesi": sinir_maskesi,
        "morfolojik_gradyan": morfolojik_gradyan,
        "iskelet_maskesi": iskelet_maskesi,
        "uzaklik_haritasi": uzaklik_haritasi,
        "iskelet_kalinliklari": iskelet_kalinliklari,
        "maske_bilesen_sayisi": maske_bilesen_sayisi,
        "iskelet_bilesen_sayisi": iskelet_bilesen_sayisi,
        "iskelet_piksel_sayisi": iskelet_piksel_sayisi,
        "kirik_sayisi": kirik_sayisi,
        "kopukluk_yuzde": float(kopukluk_yuzde),
        "bir_piksel_uyum_yuzde": bir_piksel_uyum,
        "sure_ms": sure_ms,
    }
