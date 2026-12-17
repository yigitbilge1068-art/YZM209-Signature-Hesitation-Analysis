"""
Klasik İmza Karşılaştırma ve Doğrulama Modülü (`src/comparison.py` — v4.5).

Yalnızca Ders 2–11 klasik sayısal görüntü işleme yöntemleriyle:
- Masa/kitap kapağı üzerindeki beyaz kağıdı hızlı ön-tarama ile tespit edip
  orijinal yüksek çözünürlükten düzgünce kırpar (Ders 4, 9, 11 + EDT).
- Düzensiz oda ışığı / telefon gölgesini Ders 11 morfolojik arka plan tahminiyle
  (kapama tabanlı aydınlatma normalizasyonu) dengeler.
- Kamera uzaklığından ve küçük el kaymalarından bağımsız olarak:
  * Ders 9 Bölgesel Sobel Yön Izgarası (4×6 bölge × 8 yön),
  * Ders 11 & SciPy EDT Uzamsal Basış Noktası Haritası (4×6 kalınlık × koyuluk haritası),
  * Ders 11 Kapalı Halka / Döngü Topolojisi (binary_fill_holes ile harf gözü yerleşimi),
  * Ders 2 Üst/Alt Zarf Profili (imzanın tavan ve taban silueti),
  * Ders 8 Gauss yumuşatmalı ±1 kayma-toleranslı 8×16 harita ve Ders 11 Hu Momentleri çıkarır.
"""

import time

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

from src.pipeline import imza_analiz_et
from src.preprocessing import goruntu_hazirla

PROFIL_SURUM = "v4.5"


# [Ders 4, 9 & 11 - Tam Kalite Beyaz Kağıt Ayıklama]: 400px kopyada kağıdı bulup 1400px orijinalden kırpar.
def beyaz_kagit_bolgesi_bul(goruntu_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Renkli/karmaşık arka plandaki beyaz kağıt veya not kağıdını tespit edip tam kalitede kırpar."""
    bgr, _ = goruntu_hazirla(goruntu_bgr, maks_boyut=1400)
    h, w = bgr.shape[:2]

    en_uzun = max(h, w)
    olcek = min(1.0, 400.0 / float(en_uzun))
    if olcek < 0.99:
        kucuk = cv2.resize(
            bgr,
            (max(32, int(round(w * olcek))), max(32, int(round(h * olcek)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        kucuk = bgr
    kh, kw = kucuk.shape[:2]

    hsv = cv2.cvtColor(kucuk, cv2.COLOR_BGR2HSV)  # Renk doygunluğu (S)
    lab = cv2.cvtColor(kucuk, cv2.COLOR_BGR2LAB)  # Parlaklık (L*)
    l_ch = lab[:, :, 0]
    s_ch = hsv[:, :, 1]

    # Görüntünün tamamı zaten tek parça beyaz/hafif gölgeli kağıtsa kırpma yapma
    # (dış kenar çerçevesinde renkli/koyu masa-kitap kapağı yoksa gölgeli kağıdı bölme)
    kenar_kalin = max(4, min(kh, kw) // 16)
    kenar_mask = np.zeros((kh, kw), dtype=bool)
    kenar_mask[:kenar_kalin, :] = True
    kenar_mask[-kenar_kalin:, :] = True
    kenar_mask[:, :kenar_kalin] = True
    kenar_mask[:, -kenar_kalin:] = True

    kagit_genel = float(np.mean((l_ch >= 100) & (s_ch <= 58)))
    kagit_kenar = float(np.mean((l_ch[kenar_mask] >= 100) & (s_ch[kenar_mask] <= 58)))
    renkli_oran = float(np.mean(s_ch > 65))
    koyu_kenar = float(np.mean(l_ch[kenar_mask] < 95))
    if kagit_genel > 0.84 and kagit_kenar > 0.84 and renkli_oran < 0.12 and koyu_kenar < 0.12:
        return bgr, False

    l_yum = cv2.GaussianBlur(l_ch, (3, 3), 0)
    gx = cv2.Sobel(l_yum.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_yum.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx ** 2 + gy ** 2)

    l_esik = max(155.0, float(np.percentile(l_ch, 55)))
    saf_kagit = np.where((l_ch >= l_esik) & (s_ch <= 44) & (grad < 48.0), np.uint8(255), np.uint8(0))

    k_ac = max(3, int(round(min(kh, kw) * 0.015)))
    if k_ac % 2 == 0:
        k_ac += 1
    saf_kagit = cv2.morphologyEx(
        saf_kagit, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ac, k_ac))
    )

    etiket_s, etiketler, istat, merkez = cv2.connectedComponentsWithStats(saf_kagit, connectivity=8)
    toplam_alan = float(kh * kw)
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

        dolu_bool = binary_fill_holes(etiketler == e)
        dolu_alan = int(np.count_nonzero(dolu_bool))
        dikdortgenlik = dolu_alan / float(max(bw * bh, 1))
        if dikdortgenlik < 0.60:
            continue

        ic_edt = float(np.max(distance_transform_edt(dolu_bool)))
        ic_oran = ic_edt / float(min(kh, kw))

        kenar_temas = int(bx <= 2) + int(by <= 2) + int(bx + bw >= kw - 2) + int(by + bh >= kh - 2)
        kenar_carpan = 1.0 if kenar_temas == 0 else (0.75 if kenar_temas == 1 else 0.35)
        cx = float(merkez[e][0]) / float(kw)
        cy = float(merkez[e][1]) / float(kh)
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
    rcx, rcy = rcx / olcek, rcy / olcek
    rw, rh = rw / olcek, rh / olcek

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
        x, y = int(round(x / olcek)), int(round(y / olcek))
        bw, bh = int(round(bw / olcek)), int(round(bh / olcek))
        pad_x = int(round(bw * 0.05))
        pad_y = int(round(bh * 0.05))
        x0, x1 = max(0, x + pad_x), min(w, x + bw - pad_x)
        y0, y1 = max(0, y + pad_y), min(h, y + bh - pad_y)
        if (x1 - x0) >= 60 and (y1 - y0) >= 40:
            kirpilmis = bgr[y0:y1, x0:x1]
        else:
            return bgr, False

    ky, kg = kirpilmis.shape[:2]
    en_uz = max(ky, kg)
    if en_uz < 680:
        buyut = 680.0 / float(en_uz)
        kirpilmis = cv2.resize(
            kirpilmis,
            (int(round(kg * buyut)), int(round(ky * buyut))),
            interpolation=cv2.INTER_CUBIC,
        )

    return kirpilmis, True


# [Ders 4, 8 & 11 - Düzensiz Işık / Gölge Dengeleme]: Telefon/lamba gölgesini kontrastı bozmadan dengeler.
def aydinlatma_dengele(goruntu_bgr: np.ndarray) -> np.ndarray:
    """CIELAB L* kanalında geniş ölçekli morfolojik kapama ile zemin ışığını tahmin edip gölgeyi toplamsal olarak dengeler."""
    bgr, _ = goruntu_hazirla(goruntu_bgr, maks_boyut=1400)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    h, w = l_ch.shape[:2]

    # 1/4 ölçekte geniş elips kapama (Ders 11) + Gauss yumuşatma (Ders 8):
    # koyu kalem çizgilerini silip yalnızca kağıttaki büyük ölçekli ışık/gölge eğimini çıkarır
    kh, kw = max(32, h // 4), max(32, w // 4)
    kucuk_l = cv2.resize(l_ch, (kw, kh), interpolation=cv2.INTER_AREA)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    zemin_k = cv2.morphologyEx(kucuk_l, cv2.MORPH_CLOSE, cekirdek)
    zemin_k = cv2.GaussianBlur(zemin_k, (21, 21), 0)
    zemin_f = cv2.resize(zemin_k, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # Zemin aydınlığı zaten homojense (taranmış belge / CEDAR / temiz kağıt) dokunma
    golge_farki = float(np.percentile(zemin_f, 95) - np.percentile(zemin_f, 5))
    if golge_farki < 22.0:
        return bgr

    # Toplamsal zemin düzeltmesi: kağıt gölgesini aydınlatırken mürekkep kontrastını ve gürültü seviyesini bozmaz
    hedef_l = float(np.percentile(zemin_f, 90))
    duz_l = np.clip(l_ch.astype(np.float32) + 0.65 * (hedef_l - zemin_f), 0, 255).astype(np.uint8)
    lab[:, :, 0] = duz_l
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# [Ders 11 - Çerçeve Kenarı ve Uzak Leke Temizliği]: Kenar şeritlerini ve uzak küçük benekleri ayıklar.
def kenar_artiklarini_temizle(ikili_maske: np.ndarray) -> np.ndarray:
    """Dış %10 kenar şeridindeki gölgeleri ve imzadan kopuk küçük toz beneklerini temizler."""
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

    k_grup = max(15, int(round(min(yukseklik, genislik) * 0.08)))
    if k_grup % 2 == 0:
        k_grup += 1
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
            if gercek_alan >= max(25, int(0.06 * en_buyuk_kume), int(0.04 * toplam_murekkep)):
                filtreli[(g_etiketler == g_e) & (temiz > 0)] = 255
        if np.count_nonzero(filtreli) > 0:
            temiz = filtreli

    return temiz


# [Ders 9 - Bölgesel Sobel Yön Izgarası (4×6×8)]: İmzayı 24 bölgeye ayırıp her bölgenin yazı eğimini çıkarır.
def bolgesel_sobel_vektoru_cikar(kirpilmis_maske: np.ndarray, kirpilmis_l: np.ndarray) -> np.ndarray:
    """Kırpılmış imzada 4×6 hücre × 8 Sobel yön açısı histogramıyla yerel harf eğim parmak izi üretir."""
    m_std = cv2.resize(kirpilmis_maske, (192, 96), interpolation=cv2.INTER_AREA)
    l_std = cv2.resize(kirpilmis_l, (192, 96), interpolation=cv2.INTER_AREA)

    gx = cv2.Sobel(l_std.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_std.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    buyukluk = np.sqrt(gx ** 2 + gy ** 2)
    acilar = np.mod(np.arctan2(gy, gx), np.pi)

    cizgi_bandi = cv2.dilate((m_std > 40).astype(np.uint8) * 255, np.ones((5, 5), dtype=np.uint8)) > 0
    buyukluk = np.where(cizgi_bandi, buyukluk, 0.0)

    parcalar = []
    satir_h = 96 // 4
    sutun_w = 192 // 6
    for r in range(4):
        for c in range(6):
            alt_aci = acilar[r * satir_h : (r + 1) * satir_h, c * sutun_w : (c + 1) * sutun_w].ravel()
            alt_buy = buyukluk[r * satir_h : (r + 1) * satir_h, c * sutun_w : (c + 1) * sutun_w].ravel()
            h8, _ = np.histogram(alt_aci, bins=8, range=(0.0, np.pi), weights=alt_buy)
            h8 = 0.70 * h8 + 0.15 * np.roll(h8, 1) + 0.15 * np.roll(h8, -1)
            parcalar.append(h8)

    vektor = np.concatenate(parcalar).astype(np.float64)
    norm = float(np.linalg.norm(vektor))
    return vektor / norm if norm > 1e-8 else vektor


# [Ders 2, 8, 9 & 11 - İmza Kırpma ve Çoklu Şekil/Basış/Halka Özellikleri]:
def sekil_ozellikleri_cikar(
    temiz_maske: np.ndarray,
    gurultusuz_l: np.ndarray,
    uzaklik_haritasi: np.ndarray,
    murekkep_koyulugu: np.ndarray,
) -> dict:
    """İmzayı kırpar; bölgesel Sobel, uzamsal basış noktası haritası, kapalı halka konumu, zarf ve Hu çıkarır."""
    maske = kenar_artiklarini_temizle(temiz_maske)
    ys, xs = np.where(maske > 0)

    if ys.size < 20:
        return {
            "gecerli": False,
            "kutu_g": 1,
            "kutu_y": 1,
            "en_boy_log": 0.0,
            "doluluk": 0.0,
            "bolgesel_sobel": np.zeros(192, dtype=np.float64),
            "basi_harita": np.zeros(24, dtype=np.float64),
            "halka_grid": np.zeros(96, dtype=np.float64),
            "halka_sayisi": 0,
            "ust_zarf": np.full(32, 0.5, dtype=np.float64),
            "alt_zarf": np.full(32, 0.5, dtype=np.float64),
            "harita_8x16": np.zeros((8, 16), dtype=np.float64),
            "hu_vektor": np.zeros(4, dtype=np.float64),
            "kirpilmis_maske": np.zeros((64, 128), dtype=np.uint8),
        }

    y0, y1 = int(np.min(ys)), int(np.max(ys))
    x0, x1 = int(np.min(xs)), int(np.max(xs))
    kirpilmis = maske[y0 : y1 + 1, x0 : x1 + 1]
    kirpilmis_l = gurultusuz_l[y0 : y1 + 1, x0 : x1 + 1]
    kirpilmis_edt = uzaklik_haritasi[y0 : y1 + 1, x0 : x1 + 1]
    kirpilmis_bh = murekkep_koyulugu[y0 : y1 + 1, x0 : x1 + 1]
    kutu_y, kutu_g = kirpilmis.shape[:2]

    en_boy_log = float(np.log(max(kutu_g, 1) / float(max(kutu_y, 1))))
    doluluk = float(np.count_nonzero(kirpilmis)) / float(max(kutu_g * kutu_y, 1))

    # 1) Ders 9: Bölgesel Sobel Yön Izgarası (4×6×8)
    bolgesel_sobel = bolgesel_sobel_vektoru_cikar(kirpilmis, kirpilmis_l)

    # 2) Ders 11 + SciPy EDT: Uzamsal Basış Noktası Haritası (4×6 bölgede nereye sert/koyu basıldığı)
    maks_edt = max(float(np.max(kirpilmis_edt)), 1e-6)
    basi_2b = (kirpilmis_edt / maks_edt) * (0.40 + 0.60 * kirpilmis_bh)
    b_std = cv2.resize(basi_2b.astype(np.float32), (120, 80), interpolation=cv2.INTER_AREA)
    b_grid = b_std.reshape(4, 20, 6, 20).mean(axis=(1, 3)).astype(np.float64).flatten()
    b_norm = float(np.linalg.norm(b_grid))
    basi_harita = b_grid / b_norm if b_norm > 1e-8 else b_grid

    # 3) Ders 11: Kapalı Halka / Harf Gözü Topolojisi (binary_fill_holes ile Y, B, g, e halka konumları)
    km_bool = kirpilmis > 0
    dolu = binary_fill_holes(km_bool)
    halkalar = np.where(dolu & (~km_bool), np.uint8(255), np.uint8(0))
    h_n, h_lbl, h_st, _ = cv2.connectedComponentsWithStats(halkalar, connectivity=8)
    min_halka = max(12, int(float(kutu_y * kutu_g) * 0.002))
    halka_maske = np.zeros_like(halkalar)
    halka_sayisi = 0
    for e in range(1, h_n):
        if int(h_st[e, cv2.CC_STAT_AREA]) >= min_halka:
            halka_maske[h_lbl == e] = 255
            halka_sayisi += 1
    h_std = cv2.resize(halka_maske, (12, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    h_std = cv2.GaussianBlur(h_std, (3, 3), 0).astype(np.float64).flatten()
    h_norm = float(np.linalg.norm(h_std))
    halka_grid = h_std / h_norm if h_norm > 1e-8 else h_std

    # 4) Ders 2: Üst ve Alt Siluet Zarfları (32 sütun)
    m_zarf = cv2.resize(kirpilmis, (32, 64), interpolation=cv2.INTER_AREA) > 30
    ust_zarf = np.full(32, 0.5, dtype=np.float64)
    alt_zarf = np.full(32, 0.5, dtype=np.float64)
    for col in range(32):
        indeksler = np.where(m_zarf[:, col])[0]
        if indeksler.size > 0:
            ust_zarf[col] = float(indeksler[0]) / 64.0
            alt_zarf[col] = float(indeksler[-1]) / 64.0

    # 5) Ders 8: Gauss yumuşatmalı 8×16 harita (doğal el kayması toleransı)
    norm_u8 = cv2.resize(kirpilmis, (128, 64), interpolation=cv2.INTER_AREA)
    norm_f = norm_u8.astype(np.float64) / 255.0
    ham_8x16 = norm_f.reshape(8, 8, 16, 8).mean(axis=(1, 3)).astype(np.float32)
    harita_8x16 = cv2.GaussianBlur(ham_8x16, (3, 3), 0).astype(np.float64)

    # 6) Ders 11: Hu Momentleri
    momentler = cv2.moments(kirpilmis, binaryImage=True)
    hu = cv2.HuMoments(momentler).flatten()[:4]
    hu_vektor = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)

    return {
        "gecerli": True,
        "kutu_g": kutu_g,
        "kutu_y": kutu_y,
        "en_boy_log": en_boy_log,
        "doluluk": doluluk,
        "bolgesel_sobel": bolgesel_sobel,
        "basi_harita": basi_harita,
        "halka_grid": halka_grid,
        "halka_sayisi": halka_sayisi,
        "ust_zarf": ust_zarf,
        "alt_zarf": alt_zarf,
        "harita_8x16": harita_8x16,
        "hu_vektor": hu_vektor,
        "kirpilmis_maske": norm_u8,
    }


# [Klasik İmza Profili - Tam Kalite]: Kağıt ayıklama + ışık/gölge dengeleme + 1400px H1–H3 analizi.
def imza_profili_cikar(
    goruntu_bgr: np.ndarray,
    blok_boyutu: int = 51,
    c_sabiti: float = 13.0,
    inceltme_yontemi: str = "thin",
    renk_haritasi_turu: str = "JET",
    otomatik_kagit_kirp: bool = True,
    isik_dengeleme: bool = True,
) -> dict:
    """Kaliteden ödün vermeden kağıt ayıklama, ışık dengeleme ve tam H1–H3 imza profili çıkarır."""
    kagit_kirpildi = False
    islenen_bgr = goruntu_bgr
    if otomatik_kagit_kirp:
        islenen_bgr, kagit_kirpildi = beyaz_kagit_bolgesi_bul(goruntu_bgr)

    if isik_dengeleme:
        islenen_bgr = aydinlatma_dengele(islenen_bgr)

    analiz = imza_analiz_et(
        goruntu_bgr=islenen_bgr,
        maks_boyut=1400,
        blok_boyutu=blok_boyutu,
        c_sabiti=c_sabiti,
        inceltme_yontemi=inceltme_yontemi,
        renk_haritasi_turu=renk_haritasi_turu,
    )
    on = analiz["on_isleme"]
    morf = analiz["morfoloji"]
    ozn = analiz["oznitelikler"]
    skor = analiz["skorlama"]

    sekil = sekil_ozellikleri_cikar(
        morf["temiz_maske"],
        on["gurultusuz_l"],
        morf["uzaklik_haritasi"],
        on["murekkep_koyulugu"],
    )

    olcek_carpani = max(float(np.sqrt(sekil["kutu_g"] * sekil["kutu_y"])), 1.0)
    cevre_olcegi = max(float(sekil["kutu_g"] + sekil["kutu_y"]), 1.0)

    goreli_kalinlik = ozn["kalinlik_ortalama"] / olcek_carpani
    goreli_iskelet = float(morf["iskelet_piksel_sayisi"]) / cevre_olcegi

    return {
        "surum": PROFIL_SURUM,
        "analiz": analiz,
        "sekil": sekil,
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
            r_y0, r_y1 = max(0, dy), ref_harita.shape[0] + min(0, dy)
            r_x0, r_x1 = max(0, dx), ref_harita.shape[1] + min(0, dx)
            t_y0, t_y1 = max(0, -dy), test_harita.shape[0] + min(0, -dy)
            t_x0, t_x1 = max(0, -dx), test_harita.shape[1] + min(0, -dx)
            skor = _pearson_benzerligi(
                ref_harita[r_y0:r_y1, r_x0:r_x1].flatten(),
                test_harita[t_y0:t_y1, t_x0:t_x1].flatten(),
            )
            if skor > en_iyi:
                en_iyi = skor
    return en_iyi


def _sekil_cift_benzerligi(ref_sekil: dict, test_sekil: dict) -> tuple[float, float, float]:
    """Bölgesel Sobel, basış noktası haritası, kapalı halka konumu, zarf ve 8×16 haritayı hesaplar."""
    hog_cos = float(np.clip(np.dot(ref_sekil["bolgesel_sobel"], test_sekil["bolgesel_sobel"]), 0.0, 1.0))
    hog_sim = float(np.clip((hog_cos - 0.42) / 0.55, 0.0, 1.0))

    basi_r = _pearson_benzerligi(ref_sekil["basi_harita"], test_sekil["basi_harita"])
    basi_sim = float(np.clip((basi_r - 0.25) / 0.72, 0.0, 1.0))

    ref_h_norm = float(np.linalg.norm(ref_sekil["halka_grid"]))
    tst_h_norm = float(np.linalg.norm(test_sekil["halka_grid"]))
    if ref_h_norm > 0.1 and tst_h_norm > 0.1:
        halka_cos = float(np.clip(np.dot(ref_sekil["halka_grid"], test_sekil["halka_grid"]), 0.0, 1.0))
        halka_sim = float(np.clip(halka_cos / 0.80, 0.0, 1.0))
    elif ref_h_norm <= 0.1 and tst_h_norm <= 0.1:
        halka_sim = 0.78
    else:
        halka_sim = 0.20

    zarf_fark = float(
        0.5 * np.mean(np.abs(ref_sekil["ust_zarf"] - test_sekil["ust_zarf"]))
        + 0.5 * np.mean(np.abs(ref_sekil["alt_zarf"] - test_sekil["alt_zarf"]))
    )
    zarf_sim = float(np.clip(np.exp(-zarf_fark / 0.17), 0.0, 1.0))

    grid_sim = _kaymali_harita_benzerligi(ref_sekil["harita_8x16"], test_sekil["harita_8x16"])
    en_boy_fark = abs(ref_sekil["en_boy_log"] - test_sekil["en_boy_log"])
    en_boy_sim = float(np.exp(-en_boy_fark / 0.34))

    sekil_toplam = (
        0.30 * hog_sim
        + 0.22 * basi_sim
        + 0.16 * halka_sim
        + 0.14 * zarf_sim
        + 0.10 * grid_sim
        + 0.08 * en_boy_sim
    )
    return (
        float(np.clip(sekil_toplam * 100.0, 0.0, 100.0)),
        float(np.clip(basi_sim * 100.0, 0.0, 100.0)),
        float(np.clip(halka_sim * 100.0, 0.0, 100.0)),
    )


# [Klasik İmza Karşılaştırma - v4.5]: Çoklu referansa karşı basış haritası, halka, Sobel ve tereddüt kıyaslar.
def imzalari_karsilastir(referans_profilleri: list[dict], test_profili: dict) -> dict:
    """Referans imzalarla test imzasının şekil, basış haritası, halka, yapı ve akıcılık uyumunu hesaplar."""
    baslangic = time.perf_counter()

    if not referans_profilleri:
        raise ValueError("Karşılaştırma için en az 1 referans imza gereklidir.")

    gecerli_refler = [p for p in referans_profilleri if p["sekil"]["gecerli"]]
    if not gecerli_refler or not test_profili["sekil"]["gecerli"]:
        return {
            "surum": PROFIL_SURUM,
            "uyum_yuzdesi": 0.0,
            "sekil_uyumu": 0.0,
            "basis_uyumu": 0.0,
            "halka_uyumu": 0.0,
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

    ort_sobel = np.mean([p["sekil"]["bolgesel_sobel"] for p in gecerli_refler], axis=0)
    sn = float(np.linalg.norm(ort_sobel))
    if sn > 1e-8:
        ort_sobel = ort_sobel / sn

    ort_basi = np.mean([p["sekil"]["basi_harita"] for p in gecerli_refler], axis=0)
    bn = float(np.linalg.norm(ort_basi))
    if bn > 1e-8:
        ort_basi = ort_basi / bn

    ort_halka = np.mean([p["sekil"]["halka_grid"] for p in gecerli_refler], axis=0)
    hn = float(np.linalg.norm(ort_halka))
    if hn > 1e-8:
        ort_halka = ort_halka / hn

    ort_sekil = {
        "bolgesel_sobel": ort_sobel,
        "basi_harita": ort_basi,
        "halka_grid": ort_halka,
        "ust_zarf": np.mean([p["sekil"]["ust_zarf"] for p in gecerli_refler], axis=0),
        "alt_zarf": np.mean([p["sekil"]["alt_zarf"] for p in gecerli_refler], axis=0),
        "harita_8x16": np.mean([p["sekil"]["harita_8x16"] for p in gecerli_refler], axis=0),
        "en_boy_log": float(np.mean([p["sekil"]["en_boy_log"] for p in gecerli_refler])),
        "hu_vektor": np.mean([p["sekil"]["hu_vektor"] for p in gecerli_refler], axis=0),
    }

    ort_s, ort_b, ort_h = _sekil_cift_benzerligi(ort_sekil, test_sekil)
    cift_sonuclar = [_sekil_cift_benzerligi(p["sekil"], test_sekil) for p in gecerli_refler]
    en_yakin_s = max(x[0] for x in cift_sonuclar)
    en_yakin_b = max(x[1] for x in cift_sonuclar)
    en_yakin_h = max(x[2] for x in cift_sonuclar)

    sekil_uyumu = 0.65 * ort_s + 0.35 * en_yakin_s
    basis_uyumu = 0.65 * ort_b + 0.35 * en_yakin_b
    halka_uyumu = 0.65 * ort_h + 0.35 * en_yakin_h

    # 2) Yapısal Yoğunluk & Komplekslik Uyumu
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
    yapi_taban_sd = np.array([0.024, 0.45, 0.16, 0.0060], dtype=np.float64)
    yapi_sd = np.maximum(np.std(yapi_ref, axis=0), yapi_taban_sd) if len(gecerli_refler) >= 2 else yapi_taban_sd
    yapi_z = float(np.mean(np.abs(yapi_test - yapi_mu) / yapi_sd))
    yapisal_uyum = float(np.clip(100.0 * np.exp(-0.50 * yapi_z), 0.0, 100.0))

    # 3) Baskı, Kalınlık & Basış Noktası Profili Uyumu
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
    baski_taban_sd = np.array([0.055, 0.0090, 0.085, 0.042], dtype=np.float64)
    baski_sd = np.maximum(np.std(baski_ref, axis=0), baski_taban_sd) if len(gecerli_refler) >= 2 else baski_taban_sd
    baski_z = float(np.mean(np.abs(baski_test - baski_mu) / baski_sd))
    baski_istatistik = float(np.clip(100.0 * np.exp(-0.42 * baski_z), 0.0, 100.0))
    baski_uyumu = 0.55 * basis_uyumu + 0.45 * baski_istatistik

    # 4) Akıcılık & Tereddüt Uyumu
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

    ham_uyum = (
        0.46 * sekil_uyumu
        + 0.22 * yapisal_uyum
        + 0.16 * baski_uyumu
        + 0.16 * akicilik_uyumu
    )

    if sekil_uyumu < 52.0:
        ham_uyum = min(ham_uyum, sekil_uyumu + 8.0)
    if yapisal_uyum < 58.0:
        ham_uyum = min(ham_uyum, 64.0)
    if halka_uyumu < 32.0 and yapisal_uyum < 68.0:
        ham_uyum = min(ham_uyum, 56.0)
    if fazla_tereddut >= 20.0:
        ham_uyum = min(ham_uyum, 58.0)

    uyum_yuzdesi = round(float(np.clip(ham_uyum, 0.0, 100.0)), 1)

    # CEDAR 20 yazar + gerçek yüksek çözünürlüklü telefon fotoğrafı kalibrasyonu (76.0 / 74.5)
    uyusma_esigi = 76.0 if len(gecerli_refler) >= 2 else 74.5
    risk_esigi = 58.0 if len(gecerli_refler) >= 2 else 55.0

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

    aciklamalar: list[str] = []
    if sekil_uyumu >= 68.0:
        aciklamalar.append(
            f"Yerel harf eğimi (4×6×8 Sobel), basış haritası (%{basis_uyumu:.0f}) ve harf halkaları (%{halka_uyumu:.0f}) uyumlu."
        )
    elif sekil_uyumu >= 50.0:
        aciklamalar.append(
            f"Harf eğimi, basış noktası yerleşimi (%{basis_uyumu:.0f}) veya kapalı halka konumlarında (%{halka_uyumu:.0f}) sapma var."
        )
    else:
        aciklamalar.append(
            f"İmza formu, basış noktaları (%{basis_uyumu:.0f}) ve harf halkaları (%{halka_uyumu:.0f}) referanstan belirgin şekilde farklı."
        )

    if yapisal_uyum >= 62.0 and baski_uyumu >= 62.0:
        aciklamalar.append(
            f"Yapısal doluluk/iskelet yoğunluğu (%{yapisal_uyum:.1f}) ve basış/kalınlık profili (%{baski_uyumu:.1f}) tutarlı."
        )
    else:
        aciklamalar.append(
            f"Yapısal yoğunluk (%{yapisal_uyum:.1f}) veya basış noktası/kalınlık dağılımında (%{baski_uyumu:.1f}) belirgin fark tespit edildi."
        )

    if fazla_tereddut >= 12.0:
        aciklamalar.append(
            f"Test imzasında referansa göre tereddüt artışı var "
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
            "İpucu: Kendi imzanızdan 2–3 normal örnek eklerseniz kişisel el yazısı toleransı çok daha keskin hesaplanır."
        )

    tablo = [
        {
            "Ölçüt": "Basış Noktası Haritası Uyumu",
            "Referans Ort.": "%100.0",
            "Test İmzası": f"%{basis_uyumu:.1f}",
        },
        {
            "Ölçüt": "Kapalı Halka (Harf Gözü) Uyumu",
            "Referans Ort.": f"{round(float(np.mean([p['sekil']['halka_sayisi'] for p in gecerli_refler])), 1)} adet",
            "Test İmzası": f"{test_sekil['halka_sayisi']} adet (Konum uyumu %{halka_uyumu:.1f})",
        },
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
        "surum": PROFIL_SURUM,
        "uyum_yuzdesi": uyum_yuzdesi,
        "sekil_uyumu": round(sekil_uyumu, 1),
        "basis_uyumu": round(basis_uyumu, 1),
        "halka_uyumu": round(halka_uyumu, 1),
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
