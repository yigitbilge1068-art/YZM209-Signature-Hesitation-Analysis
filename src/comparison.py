"""
Klasik İmza Karşılaştırma ve Doğrulama Modülü (`src/comparison.py`).

Yalnızca Ders 2–11 klasik sayısal görüntü işleme yöntemleriyle:
- Masa, kitap kapağı veya renkli arka plan üzerindeki beyaz kağıt/not kağıdını
  otomatik tespit edip kırpar (Ders 4 HSV/CIELAB, Ders 9 Sobel, Ders 11 Morfoloji + EDT).
- Kamera uzaklığından ve küçük el kaymalarından bağımsız şekil, kayma-toleranslı
  8×16 uzamsal yoğunluk haritası, yatay/dikey projeksiyonlar, Ders 9 Sobel 8-yön
  yazı eğimi histogramı ve Ders 11 Hu momentleri çıkarır.
- 1 veya çoklu (2–5+) referans imza profiline karşı yeni bir test imzasının
  uyum yüzdesini (%0–%100), tereddüt farkını ve açıklanabilir kararını üretir.
"""

import time

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

from src.pipeline import imza_analiz_et
from src.preprocessing import goruntu_hazirla


# [Ders 4, 9 & 11 - Otomatik Beyaz Kağıt Ayıklama]: Masa/kitap kapağı içindeki beyaz kağıt bölgesini ayırır.
def beyaz_kagit_bolgesi_bul(goruntu_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Renkli/karmaşık arka plandaki beyaz kağıt veya not kağıdını otomatik tespit edip kırpar."""
    bgr, _ = goruntu_hazirla(goruntu_bgr, maks_boyut=1400)
    h, w = bgr.shape[:2]

    # [Ders 4 - HSV ve CIELAB Dönüşümü]: Parlaklık (L*) ve renk doygunluğunu (S) ayırır.
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    s_ch = hsv[:, :, 1]

    # Görüntünün neredeyse tamamı zaten temiz beyaz kağıtsa (CEDAR veya yakın çekim), dokunma
    beyaz_oran = float(np.mean((l_ch >= 175) & (s_ch <= 40)))
    koyu_renkli_oran = float(np.mean((l_ch < 110) | (s_ch > 65)))
    if beyaz_oran > 0.78 and koyu_renkli_oran < 0.12:
        return bgr, False

    # [Ders 9 - Sobel Gradyan]: Kağıt kenar çizgilerini arka plan köprülerini kesmek için kullanır.
    l_yum = cv2.GaussianBlur(l_ch, (3, 3), 0)
    gx = cv2.Sobel(l_yum.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_yum.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx ** 2 + gy ** 2)

    # Nötr beyaz ve pürüzsüz kağıt aday pikselleri
    l_esik = max(160.0, float(np.percentile(l_ch, 55)))
    saf_kagit = np.where((l_ch >= l_esik) & (s_ch <= 40) & (grad < 48.0), np.uint8(255), np.uint8(0))

    # [Ders 11 - Morfolojik Açma]: Kağıt ile arka plandaki beyaz yazılar arasındaki ince köprüleri koparır.
    k_ac = max(5, int(round(min(h, w) * 0.015)))
    if k_ac % 2 == 0:
        k_ac += 1  # Çekirdek boyutu tek sayı olmalı
    saf_kagit = cv2.morphologyEx(
        saf_kagit, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ac, k_ac))
    )

    etiket_s, etiketler, istat, merkez = cv2.connectedComponentsWithStats(saf_kagit, connectivity=8)
    toplam_alan = float(h * w)
    en_iyi_maske = None
    en_iyi_puan = -1.0

    for e in range(1, etiket_s):
        alan = int(istat[e, cv2.CC_STAT_AREA])
        oran = alan / toplam_alan
        if oran < 0.04 or oran > 0.88:
            continue

        bx = int(istat[e, cv2.CC_STAT_LEFT])
        by = int(istat[e, cv2.CC_STAT_TOP])
        bw = int(istat[e, cv2.CC_STAT_WIDTH])
        bh = int(istat[e, cv2.CC_STAT_HEIGHT])

        # [Ders 11 - Delik Doldurma]: Yalnızca kağıdın içindeki mürekkep boşluklarını kapatır.
        dolu_bool = binary_fill_holes(etiketler == e)
        dolu_alan = int(np.count_nonzero(dolu_bool))
        dikdortgenlik = dolu_alan / float(max(bw * bh, 1))
        if dikdortgenlik < 0.60:
            continue

        # EDT ile en büyük iç daire yarıçapı (düz not kağıdı ile dar kitap şeridini ayırır)
        ic_edt = float(np.max(distance_transform_edt(dolu_bool)))
        ic_oran = ic_edt / float(min(h, w))

        kenar_temas = int(bx <= 2) + int(by <= 2) + int(bx + bw >= w - 2) + int(by + bh >= h - 2)
        kenar_carpan = 1.0 if kenar_temas == 0 else (0.75 if kenar_temas == 1 else 0.35)
        cx = float(merkez[e][0]) / float(w)
        cy = float(merkez[e][1]) / float(h)
        merkez_carpan = max(0.30, 1.0 - float(np.hypot(cx - 0.5, cy - 0.5)))

        puan = (dolu_alan / toplam_alan) * (dikdortgenlik ** 2) * ic_oran * kenar_carpan * merkez_carpan
        if puan > en_iyi_puan:
            en_iyi_puan = puan
            en_iyi_maske = dolu_bool

    if en_iyi_maske is None:
        return bgr, False

    maske_u8 = np.where(en_iyi_maske, np.uint8(255), np.uint8(0))
    konturlar, _ = cv2.findContours(maske_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not konturlar:
        return bgr, False

    cnt = max(konturlar, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    (rcx, rcy), (rw, rh), aci = rect
    if rw < rh:
        aci += 90.0
        rw, rh = rh, rw
    if aci > 45.0:
        aci -= 90.0

    kirpilmis = None
    if abs(aci) <= 25.0:
        mat = cv2.getRotationMatrix2D((rcx, rcy), aci, 1.0)
        duz = cv2.warpAffine(bgr, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        pad_x = int(round(rw * 0.05))
        pad_y = int(round(rh * 0.05))
        x0 = max(0, int(round(rcx - rw / 2.0)) + pad_x)
        x1 = min(w, int(round(rcx + rw / 2.0)) - pad_x)
        y0 = max(0, int(round(rcy - rh / 2.0)) + pad_y)
        y1 = min(h, int(round(rcy + rh / 2.0)) - pad_y)
        if (x1 - x0) >= 60 and (y1 - y0) >= 40:
            kirpilmis = duz[y0:y1, x0:x1]

    if kirpilmis is None:
        x, y, bw, bh = cv2.boundingRect(cnt)
        pad_x = int(round(bw * 0.05))
        pad_y = int(round(bh * 0.05))
        if (bw - 2 * pad_x) >= 60 and (bh - 2 * pad_y) >= 40:
            kirpilmis = bgr[y + pad_y : y + bh - pad_y, x + pad_x : x + bw - pad_x]
        else:
            return bgr, False

    # Küçük kırpılmış not kağıdı ise ince kalem çizgilerini korumak için temizce büyüt
    ky, kg = kirpilmis.shape[:2]
    en_uzun = max(ky, kg)
    if en_uzun < 680:
        olcek = 680.0 / float(en_uzun)
        kirpilmis = cv2.resize(
            kirpilmis,
            (int(round(kg * olcek)), int(round(ky * olcek))),
            interpolation=cv2.INTER_CUBIC,
        )

    return kirpilmis, True


# [Ders 11 - Çerçeve Kenarı Temizliği]: Fotoğrafın en dış %10 şeridine yapışan kenar gölgelerini eler.
def kenar_artiklarini_temizle(ikili_maske: np.ndarray) -> np.ndarray:
    """Görüntü dış şeridine sınırlı gölge/kenar çizgilerini ayıklar, merkezdeki imzayı korur."""
    if np.count_nonzero(ikili_maske) == 0:
        return ikili_maske.copy()

    yukseklik, genislik = ikili_maske.shape[:2]
    etiket_sayisi, etiketler, istatistikler, _ = cv2.connectedComponentsWithStats(
        ikili_maske, connectivity=8
    )
    if etiket_sayisi <= 2:
        return ikili_maske.copy()

    ic_bilesen_var = False
    gecerli_etiketler: list[int] = []
    for etiket in range(1, etiket_sayisi):
        x = int(istatistikler[etiket, cv2.CC_STAT_LEFT])
        y = int(istatistikler[etiket, cv2.CC_STAT_TOP])
        w = int(istatistikler[etiket, cv2.CC_STAT_WIDTH])
        h = int(istatistikler[etiket, cv2.CC_STAT_HEIGHT])
        alan = int(istatistikler[etiket, cv2.CC_STAT_AREA])

        kenar_bant_sol = (x <= 2) and (x + w <= int(0.10 * genislik))
        kenar_bant_sag = (x + w >= genislik - 2) and (x >= int(0.90 * genislik))
        kenar_bant_ust = (y <= 2) and (y + h <= int(0.10 * yukseklik))
        kenar_bant_alt = (y + h >= yukseklik - 2) and (y >= int(0.90 * yukseklik))
        kenar_seridi = kenar_bant_sol or kenar_bant_sag or kenar_bant_ust or kenar_bant_alt

        if not kenar_seridi and alan >= 12:
            gecerli_etiketler.append(etiket)
            if not (x <= 2 or y <= 2 or x + w >= genislik - 2 or y + h >= yukseklik - 2):
                ic_bilesen_var = True

    if not gecerli_etiketler or not ic_bilesen_var:
        return ikili_maske.copy()

    temiz = np.zeros_like(ikili_maske)
    for etiket in gecerli_etiketler:
        temiz[etiketler == etiket] = 255

    # [Ders 11 - Genleşme ile Ana İmza Kümesi Seçimi]: Kağıt üzerindeki uzak küçük toz/gölge beneklerini ayıklar.
    k_grup = max(15, int(round(min(yukseklik, genislik) * 0.08)))
    if k_grup % 2 == 0:
        k_grup += 1  # Genleşme çekirdeği tek sayı olmalı
    kume_maske = cv2.dilate(temiz, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_grup, k_grup)))
    g_sayisi, g_etiketler, _, _ = cv2.connectedComponentsWithStats(kume_maske, connectivity=8)
    if g_sayisi > 2:
        toplam_murekkep = int(np.count_nonzero(temiz))
        kume_alanlari: list[tuple[int, int]] = []
        for g_e in range(1, g_sayisi):
            gercek_alan = int(np.count_nonzero((g_etiketler == g_e) & (temiz > 0)))
            kume_alanlari.append((gercek_alan, g_e))
        en_buyuk_kume = max(a for a, _ in kume_alanlari)
        filtreli = np.zeros_like(temiz)
        for gercek_alan, g_e in kume_alanlari:
            # Ana imza gövdesini ve anlamlı ikinci harf/kelime kümelerini koru, uzak küçük lekeleri sil
            if gercek_alan >= max(25, int(0.06 * en_buyuk_kume), int(0.04 * toplam_murekkep)):
                filtreli[(g_etiketler == g_e) & (temiz > 0)] = 255
        if np.count_nonzero(filtreli) > 0:
            temiz = filtreli

    return temiz


# [Ders 9 - Sobel Çizgi Yön Histogramı]: Yazarın kalem eğimi dağılımını açısal toleransla 8 bölgede özetler.
def yon_histogrami_cikar(gurultusuz_l: np.ndarray, sinir_maskesi: np.ndarray) -> np.ndarray:
    """Sınır piksellerindeki Sobel yön açılarını 8-dilimli dairesel-yumuşatılmış histograma çevirir."""
    sinir_bool = sinir_maskesi > 0
    if not np.any(sinir_bool):
        return np.zeros(8, dtype=np.float64)

    lum_f = gurultusuz_l.astype(np.float64)
    gx = cv2.Sobel(lum_f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum_f, cv2.CV_64F, 0, 1, ksize=3)
    buyukluk = np.sqrt(gx ** 2 + gy ** 2)[sinir_bool]
    acilar = np.mod(np.arctan2(gy, gx)[sinir_bool], np.pi)

    hist, _ = np.histogram(acilar, bins=8, range=(0.0, np.pi), weights=buyukluk)
    # Küçük kamera/bilek eğim farklarını (±10°) tolere etmek için dairesel komşuluk yumuşatması
    hist_yum = 0.64 * hist + 0.18 * np.roll(hist, 1) + 0.18 * np.roll(hist, -1)
    toplam = float(np.sum(hist_yum))
    return hist_yum / toplam if toplam > 1e-8 else np.zeros(8, dtype=np.float64)


# [Ders 2, 8 & 11 - İmza Kırpma ve Kayma-Toleranslı Şekil Vektörleri]: İmzayı çerçeveleyip profil çıkarır.
def sekil_ozellikleri_cikar(temiz_maske: np.ndarray) -> dict:
    """İkili imza maskesini kırpar; yumuşatılmış 8×16 harita, projeksiyon ve Hu momentlerini hesaplar."""
    maske = kenar_artiklarini_temizle(temiz_maske)
    ys, xs = np.where(maske > 0)

    if ys.size < 20:
        return {
            "gecerli": False,
            "kutu_g": 1,
            "kutu_y": 1,
            "en_boy_log": 0.0,
            "doluluk": 0.0,
            "cx_norm": 0.5,
            "cy_norm": 0.5,
            "harita_8x16": np.zeros((8, 16), dtype=np.float64),
            "yatay_proj": np.zeros(32, dtype=np.float64),
            "dikey_proj": np.zeros(16, dtype=np.float64),
            "hu_vektor": np.zeros(4, dtype=np.float64),
            "kirpilmis_maske": np.zeros((64, 128), dtype=np.uint8),
        }

    # [Ders 2 - Matris Dilimleme]: Sadece mürekkebin bulunduğu en dar dikdörtgeni keser.
    y0, y1 = int(np.min(ys)), int(np.max(ys))
    x0, x1 = int(np.min(xs)), int(np.max(xs))
    kirpilmis = maske[y0 : y1 + 1, x0 : x1 + 1]
    kutu_y, kutu_g = kirpilmis.shape[:2]

    en_boy_log = float(np.log(max(kutu_g, 1) / float(max(kutu_y, 1))))
    doluluk = float(np.count_nonzero(kirpilmis)) / float(max(kutu_g * kutu_y, 1))
    cx_norm = float(np.mean(xs) - x0) / float(max(kutu_g, 1))
    cy_norm = float(np.mean(ys) - y0) / float(max(kutu_y, 1))

    # [Ders 2 - Standart Boyutlandırma]: Kamera yakın/uzak farkını silmek için 64×128 matrise çeker.
    norm_u8 = cv2.resize(kirpilmis, (128, 64), interpolation=cv2.INTER_AREA)
    norm_f = norm_u8.astype(np.float64) / 255.0

    # [Ders 8 - Gauss Yumuşatmalı 8×16 Uzamsal Harita]:
    # 64×128 maskeyi 8 satır × 16 sütunluk küçük kutucuklara bölüp her kutunun mürekkep ortalamasını alır,
    # sonra 3×3 Gauss ile hafifçe yayarak küçük harf kaymalarına esnek tolerans kazandırır.
    ham_8x16 = norm_f.reshape(8, 8, 16, 8).mean(axis=(1, 3)).astype(np.float32)
    harita_8x16 = cv2.GaussianBlur(ham_8x16, (3, 3), 0).astype(np.float64)

    # [Ders 2 & Ders 7 - Yatay/Dikey Projeksiyon Profilleri]: Küçük kaymalar için yumuşatılır.
    yatay_ham = norm_f.reshape(64, 32, 4).mean(axis=(0, 2))
    dikey_ham = norm_f.reshape(16, 4, 128).mean(axis=(1, 2))
    yumusak_1b = np.array([0.20, 0.60, 0.20], dtype=np.float64)
    yatay_proj = np.convolve(yatay_ham, yumusak_1b, mode="same")
    dikey_proj = np.convolve(dikey_ham, yumusak_1b, mode="same")

    # [Ders 11 - Hu Momentleri]: Ölçek, öteleme ve dönmeden bağımsız şekil özetini hesaplar.
    momentler = cv2.moments(kirpilmis, binaryImage=True)
    hu = cv2.HuMoments(momentler).flatten()[:4]
    hu_vektor = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)

    return {
        "gecerli": True,
        "kutu_g": kutu_g,
        "kutu_y": kutu_y,
        "en_boy_log": en_boy_log,
        "doluluk": doluluk,
        "cx_norm": cx_norm,
        "cy_norm": cy_norm,
        "harita_8x16": harita_8x16,
        "yatay_proj": yatay_proj,
        "dikey_proj": dikey_proj,
        "hu_vektor": hu_vektor,
        "kirpilmis_maske": norm_u8,
    }


# [Klasik İmza Profili]: Kağıt ayıklama + tam H1–H3 analizi + ölçekten bağımsız profil üretir.
def imza_profili_cikar(
    goruntu_bgr: np.ndarray,
    blok_boyutu: int = 51,
    c_sabiti: float = 13.0,
    inceltme_yontemi: str = "thin",
    renk_haritasi_turu: str = "JET",
    otomatik_kagit_kirp: bool = True,
) -> dict:
    """Gerekirse beyaz kağıdı arka plandan ayıklayıp tüm H1–H3 analizini ve karşılaştırma profilini döndürür."""
    kagit_kirpildi = False
    islenen_bgr = goruntu_bgr
    if otomatik_kagit_kirp:
        islenen_bgr, kagit_kirpildi = beyaz_kagit_bolgesi_bul(goruntu_bgr)

    analiz = imza_analiz_et(
        goruntu_bgr=islenen_bgr,
        blok_boyutu=blok_boyutu,
        c_sabiti=c_sabiti,
        inceltme_yontemi=inceltme_yontemi,
        renk_haritasi_turu=renk_haritasi_turu,
    )
    on = analiz["on_isleme"]
    morf = analiz["morfoloji"]
    ozn = analiz["oznitelikler"]
    skor = analiz["skorlama"]

    sekil = sekil_ozellikleri_cikar(morf["temiz_maske"])
    yon_hist = yon_histogrami_cikar(on["gurultusuz_l"], morf["sinir_maskesi"])

    olcek_carpani = max(float(np.sqrt(sekil["kutu_g"] * sekil["kutu_y"])), 1.0)
    cevre_olcegi = max(float(sekil["kutu_g"] + sekil["kutu_y"]), 1.0)

    goreli_kalinlik = ozn["kalinlik_ortalama"] / olcek_carpani
    goreli_iskelet = float(morf["iskelet_piksel_sayisi"]) / cevre_olcegi

    return {
        "analiz": analiz,
        "sekil": sekil,
        "yon_hist": yon_hist,
        "kagit_kirpildi": kagit_kirpildi,
        "goreli_kalinlik": float(goreli_kalinlik),
        "goreli_iskelet": float(goreli_iskelet),
        "kalinlik_ortalama": float(ozn["kalinlik_ortalama"]),
        "kalinlik_cv": float(ozn["kalinlik_cv"]),
        "murekkep_yogunluk_ort": float(ozn["murekkep_yogunluk_ort"]),
        "murekkep_yogunluk_std": float(ozn["murekkep_yogunluk_std"]),
        "kenar_titreme_indeksi": float(ozn["kenar_titreme_indeksi"]),
        "sobel_yon_salinimi": float(ozn["sobel_yon_salinimi"]),
        "canny_fazlalik": float(ozn["canny_fazlalik"]),
        "bin_px_basina_blob": float(ozn["bin_px_basina_blob"]),
        "blob_sayisi": int(ozn["blob_sayisi"]),
        "tereddut_skoru": float(skor["tereddut_skoru"]),
    }


def _pearson_benzerligi(a: np.ndarray, b: np.ndarray) -> float:
    """Ortalaması çıkarılmış Pearson korelasyonunu [0, 1] benzerlik aralığına dönüştürür."""
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    na = float(np.linalg.norm(a0))
    nb = float(np.linalg.norm(b0))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    r = float(np.dot(a0, b0) / (na * nb))
    return float(np.clip((r + 0.15) / 1.15, 0.0, 1.0))


def _kaymali_harita_benzerligi(ref_harita: np.ndarray, test_harita: np.ndarray) -> float:
    """Aynı kişi imzasını atarken harfler hafif kayabildiği için ±1 hücre kaydırıp en iyi uyumu bulur."""
    en_iyi = _pearson_benzerligi(ref_harita.flatten(), test_harita.flatten())
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            r_y0 = max(0, dy)
            r_y1 = ref_harita.shape[0] + min(0, dy)
            r_x0 = max(0, dx)
            r_x1 = ref_harita.shape[1] + min(0, dx)

            t_y0 = max(0, -dy)
            t_y1 = test_harita.shape[0] + min(0, -dy)
            t_x0 = max(0, -dx)
            t_x1 = test_harita.shape[1] + min(0, -dx)

            skor = _pearson_benzerligi(
                ref_harita[r_y0:r_y1, r_x0:r_x1].flatten(),
                test_harita[t_y0:t_y1, t_x0:t_x1].flatten(),
            )
            if skor > en_iyi:
                en_iyi = skor
    return en_iyi


def _histogram_kesisimi(h1: np.ndarray, h2: np.ndarray) -> float:
    """İki normalize yön histogramının kesişim benzerliğini [0, 1] aralığında döndürür."""
    kesisim = float(np.sum(np.minimum(h1, h2)))
    return float(np.clip((kesisim - 0.55) / 0.45, 0.0, 1.0))


def _sekil_cift_benzerligi(
    ref_sekil: dict, ref_yon: np.ndarray, test_sekil: dict, test_yon: np.ndarray
) -> float:
    """Kayma-toleranslı 8×16 harita, projeksiyon, Sobel yazı eğimi, oran ve Hu uyumunu hesaplar."""
    grid_sim = _kaymali_harita_benzerligi(ref_sekil["harita_8x16"], test_sekil["harita_8x16"])
    yatay_sim = _pearson_benzerligi(ref_sekil["yatay_proj"], test_sekil["yatay_proj"])
    dikey_sim = _pearson_benzerligi(ref_sekil["dikey_proj"], test_sekil["dikey_proj"])
    yon_sim = _histogram_kesisimi(ref_yon, test_yon)

    en_boy_fark = abs(ref_sekil["en_boy_log"] - test_sekil["en_boy_log"])
    en_boy_sim = float(np.exp(-en_boy_fark / 0.34))

    merkez_fark = float(
        np.sqrt(
            (ref_sekil["cx_norm"] - test_sekil["cx_norm"]) ** 2
            + (ref_sekil["cy_norm"] - test_sekil["cy_norm"]) ** 2
        )
    )
    merkez_sim = float(np.exp(-merkez_fark / 0.16))

    hu_fark = float(np.mean(np.abs(ref_sekil["hu_vektor"] - test_sekil["hu_vektor"])))
    hu_sim = float(np.exp(-hu_fark / 1.35))

    toplam = (
        0.30 * grid_sim
        + 0.14 * yatay_sim
        + 0.12 * dikey_sim
        + 0.20 * yon_sim
        + 0.12 * en_boy_sim
        + 0.06 * merkez_sim
        + 0.06 * hu_sim
    )
    return float(np.clip(toplam * 100.0, 0.0, 100.0))


# [Klasik İmza Karşılaştırma]: 1 veya çoklu referans profili ile test imzasını karşılaştırıp karar üretir.
def imzalari_karsilastir(referans_profilleri: list[dict], test_profili: dict) -> dict:
    """Referans imzalarla test imzasının şekil, yapı, baskı ve akıcılık uyumunu hesaplar."""
    baslangic = time.perf_counter()

    if not referans_profilleri:
        raise ValueError("Karşılaştırma için en az 1 referans imza gereklidir.")

    gecerli_refler = [p for p in referans_profilleri if p["sekil"]["gecerli"]]
    if not gecerli_refler or not test_profili["sekil"]["gecerli"]:
        return {
            "uyum_yuzdesi": 0.0,
            "sekil_uyumu": 0.0,
            "yapisal_uyum": 0.0,
            "baski_uyumu": 0.0,
            "akicilik_uyumu": 0.0,
            "karar_etiketi": "Geçersiz Görüntü (İmza Tespit Edilemedi)",
            "karar_kodu": "gecersiz",
            "karar_rengi": "#DC2626",
            "ref_sayisi": len(referans_profilleri),
            "ref_tereddut_ort": 0.0,
            "test_tereddut": float(test_profili["tereddut_skoru"]),
            "aciklamalar": [
                "Referans veya test fotoğrafında yeterli mürekkep izi tespit edilemedi. "
                "Lütfen düz beyaz kağıt üzerinde net bir imza fotoğrafı yükleyin."
            ],
            "karsilastirma_tablosu": [],
            "sure_ms": (time.perf_counter() - baslangic) * 1000.0,
        }

    test_sekil = test_profili["sekil"]
    test_yon = test_profili["yon_hist"]

    # 1) Şekil, Yerleşim & Yazı Eğimi Uyumu (kayma-toleranslı 8×16 harita + Sobel yön)
    ort_sekil = {
        "harita_8x16": np.mean([p["sekil"]["harita_8x16"] for p in gecerli_refler], axis=0),
        "yatay_proj": np.mean([p["sekil"]["yatay_proj"] for p in gecerli_refler], axis=0),
        "dikey_proj": np.mean([p["sekil"]["dikey_proj"] for p in gecerli_refler], axis=0),
        "en_boy_log": float(np.mean([p["sekil"]["en_boy_log"] for p in gecerli_refler])),
        "cx_norm": float(np.mean([p["sekil"]["cx_norm"] for p in gecerli_refler])),
        "cy_norm": float(np.mean([p["sekil"]["cy_norm"] for p in gecerli_refler])),
        "hu_vektor": np.mean([p["sekil"]["hu_vektor"] for p in gecerli_refler], axis=0),
    }
    ort_yon = np.mean([p["yon_hist"] for p in gecerli_refler], axis=0)
    ort_sekil_sim = _sekil_cift_benzerligi(ort_sekil, ort_yon, test_sekil, test_yon)
    en_yakin_sekil_sim = max(
        _sekil_cift_benzerligi(p["sekil"], p["yon_hist"], test_sekil, test_yon)
        for p in gecerli_refler
    )
    sekil_uyumu = 0.60 * ort_sekil_sim + 0.40 * en_yakin_sekil_sim

    # 2) Yapısal Yoğunluk & Komplekslik Uyumu (doğal el farkına dengeli tolerans)
    yapi_ref = np.array(
        [
            [
                p["sekil"]["doluluk"],
                p["goreli_iskelet"],
                p["sekil"]["en_boy_log"],
                p["goreli_kalinlik"],
            ]
            for p in gecerli_refler
        ],
        dtype=np.float64,
    )
    yapi_test = np.array(
        [
            test_sekil["doluluk"],
            test_profili["goreli_iskelet"],
            test_sekil["en_boy_log"],
            test_profili["goreli_kalinlik"],
        ],
        dtype=np.float64,
    )
    yapi_mu = np.mean(yapi_ref, axis=0)
    yapi_taban_sd = np.array([0.028, 0.50, 0.17, 0.0075], dtype=np.float64)
    yapi_sd = np.maximum(np.std(yapi_ref, axis=0), yapi_taban_sd) if len(gecerli_refler) >= 2 else yapi_taban_sd
    yapi_z = float(np.mean(np.abs(yapi_test - yapi_mu) / yapi_sd))
    yapisal_uyum = float(np.clip(100.0 * np.exp(-0.46 * yapi_z), 0.0, 100.0))

    # 3) Baskı, Kalınlık & Mürekkep Yoğunluğu Uyumu (hafif bastırma farklarına toleranslı)
    baski_ref = np.array(
        [
            [
                p["kalinlik_cv"],
                p["goreli_kalinlik"],
                p["murekkep_yogunluk_ort"],
                p["murekkep_yogunluk_std"],
            ]
            for p in gecerli_refler
        ],
        dtype=np.float64,
    )
    baski_test = np.array(
        [
            test_profili["kalinlik_cv"],
            test_profili["goreli_kalinlik"],
            test_profili["murekkep_yogunluk_ort"],
            test_profili["murekkep_yogunluk_std"],
        ],
        dtype=np.float64,
    )
    baski_mu = np.mean(baski_ref, axis=0)
    baski_taban_sd = np.array([0.055, 0.0095, 0.085, 0.042], dtype=np.float64)
    baski_sd = np.maximum(np.std(baski_ref, axis=0), baski_taban_sd) if len(gecerli_refler) >= 2 else baski_taban_sd
    baski_z = float(np.mean(np.abs(baski_test - baski_mu) / baski_sd))
    baski_uyumu = float(np.clip(100.0 * np.exp(-0.40 * baski_z), 0.0, 100.0))

    # 4) Akıcılık & Tereddüt Uyumu (taklitte artan titreme ve duraksamaya duyarlı)
    ref_tereddut_ort = float(np.mean([p["tereddut_skoru"] for p in gecerli_refler]))
    ref_titreme_ort = float(np.mean([p["kenar_titreme_indeksi"] for p in gecerli_refler]))
    ref_blob_ort = float(np.mean([p["bin_px_basina_blob"] for p in gecerli_refler]))
    ref_canny_ort = float(np.mean([p["canny_fazlalik"] for p in gecerli_refler]))
    ref_salinim_ort = float(np.mean([p["sobel_yon_salinimi"] for p in gecerli_refler]))

    fazla_tereddut = max(0.0, test_profili["tereddut_skoru"] - (ref_tereddut_ort + 8.0))
    fazla_titreme = max(0.0, test_profili["kenar_titreme_indeksi"] - (ref_titreme_ort + 0.10))
    fazla_blob = max(0.0, test_profili["bin_px_basina_blob"] - (ref_blob_ort + 1.8))
    canny_fark = abs(test_profili["canny_fazlalik"] - ref_canny_ort)
    salinim_fark = abs(test_profili["sobel_yon_salinimi"] - ref_salinim_ort)

    tereddut_ceza = (
        (fazla_tereddut / 28.0) * 0.42
        + (fazla_titreme / 0.26) * 0.22
        + (fazla_blob / 4.0) * 0.16
        + (canny_fark / 0.030) * 0.10
        + (salinim_fark / 0.030) * 0.10
    )
    akicilik_uyumu = float(np.clip(100.0 * np.exp(-0.82 * tereddut_ceza), 0.0, 100.0))

    # Genel ağırlıklı uyum yüzdesi
    ham_uyum = (
        0.40 * sekil_uyumu
        + 0.26 * yapisal_uyum
        + 0.16 * baski_uyumu
        + 0.18 * akicilik_uyumu
    )

    # Güvenlik kuralları:
    # (a) Tamamen farklı şekilli bir imza sadece akıcı olduğu için 'Uyuşuyor' çıkamaz
    if sekil_uyumu < 50.0:
        ham_uyum = min(ham_uyum, sekil_uyumu + 8.0)
    # (b) Belirgin tereddüt sıçraması varsa taklit uyarısı için üst sınırı düşür
    if fazla_tereddut >= 20.0:
        ham_uyum = min(ham_uyum, 60.0)

    uyum_yuzdesi = round(float(np.clip(ham_uyum, 0.0, 100.0)), 1)

    # 3 kademeli net Türkçe karar (gerçek CEDAR 20 yazar + mobil fotoğraf kalibrasyonu)
    uyusma_esigi = 80.0 if len(gecerli_refler) >= 2 else 76.0
    risk_esigi = 64.0 if len(gecerli_refler) >= 2 else 60.0

    if uyum_yuzdesi >= uyusma_esigi and fazla_tereddut < 18.0:
        karar_etiketi = "Uyuşuyor — Düşük Risk (Referans Profiliyle Tutarlı)"
        karar_kodu = "uyusuyor"
        karar_rengi = "#16A34A"
    elif uyum_yuzdesi >= risk_esigi:
        karar_etiketi = "Riskli / Şüpheli — Kısmi Uyum (Taklit / Sapma Riski)"
        karar_kodu = "riskli"
        karar_rengi = "#D97706"
    else:
        karar_etiketi = "Uyuşmuyor — Yüksek Taklit / Farklı İmza Riski"
        karar_kodu = "uyusmuyor"
        karar_rengi = "#DC2626"

    # Sade Türkçe gerekçe maddeleri
    aciklamalar: list[str] = []
    if sekil_uyumu >= 70.0:
        aciklamalar.append(
            f"Genel imza şekli, yazı eğimi ve kayma-toleranslı çizgi yerleşimi yüksek uyumlu (%{sekil_uyumu:.1f})."
        )
    elif sekil_uyumu >= 50.0:
        aciklamalar.append(
            f"İmzanın yerleşim, eğim veya oranlarında kısmi sapmalar var (Şekil uyumu %{sekil_uyumu:.1f})."
        )
    else:
        aciklamalar.append(
            f"İmza formu ve yazı eğimi referans imzadan belirgin şekilde ayrışıyor (Şekil uyumu %{sekil_uyumu:.1f})."
        )

    if yapisal_uyum >= 62.0 and baski_uyumu >= 62.0:
        aciklamalar.append(
            f"Çizgi yoğunluğu (%{yapisal_uyum:.1f}) ve kalem baskı/kalınlık profili (%{baski_uyumu:.1f}) tutarlı."
        )
    else:
        aciklamalar.append(
            f"Yapısal doluluk (%{yapisal_uyum:.1f}) veya kalem baskı/kalınlık profilinde (%{baski_uyumu:.1f}) belirgin fark var."
        )

    if fazla_tereddut >= 12.0:
        aciklamalar.append(
            f"Test imzasında referansa göre belirgin tereddüt artışı var "
            f"(Referans ort. {ref_tereddut_ort:.1f} → Test {test_profili['tereddut_skoru']:.1f}/100; "
            f"{test_profili['blob_sayisi']} duraksama noktası)."
        )
    else:
        aciklamalar.append(
            f"Test imzasının akıcılık/tereddüt seviyesi referansla uyumlu "
            f"(Referans ort. {ref_tereddut_ort:.1f} → Test {test_profili['tereddut_skoru']:.1f}/100)."
        )

    if len(gecerli_refler) == 1:
        aciklamalar.append(
            "İpucu: Kendi imzanızdan 2–4 adet referans eklerseniz kişisel el yazısı toleransı daha isabetli hesaplanır."
        )

    tablo = [
        {
            "Ölçüt": "Tereddüt Skoru (0–100)",
            "Referans Ort.": f"{ref_tereddut_ort:.1f}",
            "Test İmzası": f"{test_profili['tereddut_skoru']:.1f}",
        },
        {
            "Ölçüt": "Kalınlık Değişim Katsayısı (CV)",
            "Referans Ort.": f"{float(baski_mu[0]):.3f}",
            "Test İmzası": f"{test_profili['kalinlik_cv']:.3f}",
        },
        {
            "Ölçüt": "Kenar Titreme İndeksi (0–1)",
            "Referans Ort.": f"{ref_titreme_ort:.3f}",
            "Test İmzası": f"{test_profili['kenar_titreme_indeksi']:.3f}",
        },
        {
            "Ölçüt": "Duraksama (Blob / 1000 px)",
            "Referans Ort.": f"{ref_blob_ort:.2f}",
            "Test İmzası": f"{test_profili['bin_px_basina_blob']:.2f} ({test_profili['blob_sayisi']} adet)",
        },
        {
            "Ölçüt": "En-Boy Oranı (Genişlik / Yükseklik)",
            "Referans Ort.": f"{float(np.exp(yapi_mu[2])):.2f}",
            "Test İmzası": f"{float(np.exp(test_sekil['en_boy_log'])):.2f}",
        },
        {
            "Ölçüt": "Mürekkep Doluluk Oranı",
            "Referans Ort.": f"%{float(yapi_mu[0]) * 100.0:.1f}",
            "Test İmzası": f"%{test_sekil['doluluk'] * 100.0:.1f}",
        },
    ]

    return {
        "uyum_yuzdesi": uyum_yuzdesi,
        "sekil_uyumu": round(sekil_uyumu, 1),
        "yapisal_uyum": round(yapisal_uyum, 1),
        "baski_uyumu": round(baski_uyumu, 1),
        "akicilik_uyumu": round(akicilik_uyumu, 1),
        "karar_etiketi": karar_etiketi,
        "karar_kodu": karar_kodu,
        "karar_rengi": karar_rengi,
        "ref_sayisi": len(gecerli_refler),
        "ref_tereddut_ort": round(ref_tereddut_ort, 1),
        "test_tereddut": round(float(test_profili["tereddut_skoru"]), 1),
        "aciklamalar": aciklamalar,
        "karsilastirma_tablosu": tablo,
        "sure_ms": (time.perf_counter() - baslangic) * 1000.0,
    }
