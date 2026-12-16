"""
Klasik İmza Karşılaştırma ve Doğrulama Modülü (`src/comparison.py`).

Yalnızca Ders 2–11 klasik sayısal görüntü işleme yöntemleriyle:
- Fotoğraf kenarındaki çerçeve/gölge artıklarını ayıklayıp imzayı otomatik kırpar.
- Kamera uzaklığından bağımsız şekil, 4×8 uzamsal yoğunluk ızgarası, yatay/dikey
  projeksiyon profilleri, Ders 9 Sobel çizgi-yön histogramı ve Hu momentleri çıkarır.
- 1 veya çoklu (2–5+) referans imza profiline karşı yeni bir test imzasının
  uyum yüzdesini (%0–%100), tereddüt/sapma farkını ve açıklanabilir kararını üretir.
"""

import time

import cv2
import numpy as np

from src.pipeline import imza_analiz_et


# [Ders 11 - Çerçeve Kenarı Temizliği]: Telefon fotoğrafı kenarına yapışan masa/kağıt gölgesi bantlarını eler.
def kenar_artiklarini_temizle(ikili_maske: np.ndarray) -> np.ndarray:
    """Görüntü dış çerçevesine temas eden uzun gölge/kenar şeritlerini maskeden ayıklar."""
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
    return temiz


# [Ders 9 - Sobel Çizgi Yön Histogramı]: Yazarın kalem eğimi ve açı dağılımını 8 bölgede özetler.
def yon_histogrami_cikar(gurultusuz_l: np.ndarray, sinir_maskesi: np.ndarray) -> np.ndarray:
    """Sınır piksellerindeki Sobel gradyan yön açılarını 8-dilimli normalize histograma çevirir."""
    sinir_bool = sinir_maskesi > 0
    if not np.any(sinir_bool):
        return np.zeros(8, dtype=np.float64)

    lum_f = gurultusuz_l.astype(np.float64)
    gx = cv2.Sobel(lum_f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum_f, cv2.CV_64F, 0, 1, ksize=3)
    buyukluk = np.sqrt(gx ** 2 + gy ** 2)[sinir_bool]
    # [0, pi) aralığındaki yönsüz çizgi açısı (yazı eğimi)
    acilar = np.mod(np.arctan2(gy, gx)[sinir_bool], np.pi)

    hist, _ = np.histogram(acilar, bins=8, range=(0.0, np.pi), weights=buyukluk)
    toplam = float(np.sum(hist))
    return hist / toplam if toplam > 1e-8 else np.zeros(8, dtype=np.float64)


# [Ders 2 & Ders 11 - İmza Kırpma ve Şekil Vektörleri]: İmzayı çerçeveleyip ölçekten bağımsız profil çıkarır.
def sekil_ozellikleri_cikar(temiz_maske: np.ndarray) -> dict:
    """İkili imza maskesini kırpar; 4×8 yoğunluk ızgarası, projeksiyon ve Hu momentlerini hesaplar."""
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
            "hucre_grid": np.zeros(32, dtype=np.float64),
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

    # [Ders 2 - 4×8 Uzamsal Yoğunluk Izgarası]: Küçük el kaymalarına dayanıklı bölgesel dağılım çıkarır.
    hucre_grid = norm_f.reshape(4, 16, 8, 16).mean(axis=(1, 3)).flatten()

    # [Ders 2 & Ders 7 - Yatay/Dikey Projeksiyon Profilleri]: Doğal kayma toleransı için hafifçe yumuşatılır.
    yatay_ham = norm_f.reshape(64, 32, 4).mean(axis=(0, 2))
    dikey_ham = norm_f.reshape(16, 4, 128).mean(axis=(1, 2))
    yumusak_1b = np.array([0.25, 0.50, 0.25], dtype=np.float64)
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
        "hucre_grid": hucre_grid,
        "yatay_proj": yatay_proj,
        "dikey_proj": dikey_proj,
        "hu_vektor": hu_vektor,
        "kirpilmis_maske": norm_u8,
    }


# [Klasik İmza Profili]: Tek bir imza için tüm H1–H3 analizini ve karşılaştırma profilini çıkarır.
def imza_profili_cikar(
    goruntu_bgr: np.ndarray,
    blok_boyutu: int = 51,
    c_sabiti: float = 13.0,
    inceltme_yontemi: str = "thin",
    renk_haritasi_turu: str = "JET",
) -> dict:
    """İmzayı uçtan uca analiz edip karşılaştırmada kullanılacak ölçekten bağımsız profili döndürür."""
    analiz = imza_analiz_et(
        goruntu_bgr=goruntu_bgr,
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


def _histogram_kesisimi(h1: np.ndarray, h2: np.ndarray) -> float:
    """İki normalize histogramın kesişim (Bhattacharyya/L1 benzerliği) değerini [0, 1] döndürür."""
    kesisim = float(np.sum(np.minimum(h1, h2)))
    return float(np.clip((kesisim - 0.55) / 0.45, 0.0, 1.0))


def _sekil_cift_benzerligi(ref_sekil: dict, ref_yon: np.ndarray, test_sekil: dict, test_yon: np.ndarray) -> float:
    """İki imzanın Pearson ızgara, projeksiyon, yazı eğimi (Sobel yön), oran ve Hu uyumunu hesaplar."""
    grid_sim = _pearson_benzerligi(ref_sekil["hucre_grid"], test_sekil["hucre_grid"])
    yatay_sim = _pearson_benzerligi(ref_sekil["yatay_proj"], test_sekil["yatay_proj"])
    dikey_sim = _pearson_benzerligi(ref_sekil["dikey_proj"], test_sekil["dikey_proj"])
    yon_sim = _histogram_kesisimi(ref_yon, test_yon)

    en_boy_fark = abs(ref_sekil["en_boy_log"] - test_sekil["en_boy_log"])
    en_boy_sim = float(np.exp(-en_boy_fark / 0.30))

    merkez_fark = float(
        np.sqrt(
            (ref_sekil["cx_norm"] - test_sekil["cx_norm"]) ** 2
            + (ref_sekil["cy_norm"] - test_sekil["cy_norm"]) ** 2
        )
    )
    merkez_sim = float(np.exp(-merkez_fark / 0.14))

    hu_fark = float(np.mean(np.abs(ref_sekil["hu_vektor"] - test_sekil["hu_vektor"])))
    hu_sim = float(np.exp(-hu_fark / 1.25))

    toplam = (
        0.28 * grid_sim
        + 0.14 * yatay_sim
        + 0.12 * dikey_sim
        + 0.22 * yon_sim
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

    # 1) Şekil, Yerleşim & Yazı Eğimi (Sobel Yön Histogramı) Uyumu
    ort_sekil = {
        "hucre_grid": np.mean([p["sekil"]["hucre_grid"] for p in gecerli_refler], axis=0),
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
    sekil_uyumu = 0.65 * ort_sekil_sim + 0.35 * en_yakin_sekil_sim

    # 2) Yapısal Yoğunluk & Komplekslik Uyumu (ölçekten bağımsız Z-mesafe)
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
    yapi_taban_sd = np.array([0.022, 0.42, 0.14, 0.0055], dtype=np.float64)
    yapi_sd = np.maximum(np.std(yapi_ref, axis=0), yapi_taban_sd) if len(gecerli_refler) >= 2 else yapi_taban_sd
    yapi_z = float(np.mean(np.abs(yapi_test - yapi_mu) / yapi_sd))
    yapisal_uyum = float(np.clip(100.0 * np.exp(-0.52 * yapi_z), 0.0, 100.0))

    # 3) Baskı, Kalınlık & Mürekkep Yoğunluğu Uyumu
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
    baski_taban_sd = np.array([0.035, 0.0055, 0.055, 0.030], dtype=np.float64)
    baski_sd = np.maximum(np.std(baski_ref, axis=0), baski_taban_sd) if len(gecerli_refler) >= 2 else baski_taban_sd
    baski_z = float(np.mean(np.abs(baski_test - baski_mu) / baski_sd))
    baski_uyumu = float(np.clip(100.0 * np.exp(-0.48 * baski_z), 0.0, 100.0))

    # 4) Akıcılık & Tereddüt Uyumu (taklitte artan titreme, Canny fazlalığı ve duraksamaya duyarlı)
    ref_tereddut_ort = float(np.mean([p["tereddut_skoru"] for p in gecerli_refler]))
    ref_titreme_ort = float(np.mean([p["kenar_titreme_indeksi"] for p in gecerli_refler]))
    ref_blob_ort = float(np.mean([p["bin_px_basina_blob"] for p in gecerli_refler]))
    ref_canny_ort = float(np.mean([p["canny_fazlalik"] for p in gecerli_refler]))
    ref_salinim_ort = float(np.mean([p["sobel_yon_salinimi"] for p in gecerli_refler]))

    fazla_tereddut = max(0.0, test_profili["tereddut_skoru"] - (ref_tereddut_ort + 6.0))
    fazla_titreme = max(0.0, test_profili["kenar_titreme_indeksi"] - (ref_titreme_ort + 0.08))
    fazla_blob = max(0.0, test_profili["bin_px_basina_blob"] - (ref_blob_ort + 1.5))
    canny_fark = abs(test_profili["canny_fazlalik"] - ref_canny_ort)
    salinim_fark = abs(test_profili["sobel_yon_salinimi"] - ref_salinim_ort)

    tereddut_ceza = (
        (fazla_tereddut / 28.0) * 0.40
        + (fazla_titreme / 0.25) * 0.22
        + (fazla_blob / 3.8) * 0.15
        + (canny_fark / 0.025) * 0.13
        + (salinim_fark / 0.025) * 0.10
    )
    akicilik_uyumu = float(np.clip(100.0 * np.exp(-0.85 * tereddut_ceza), 0.0, 100.0))

    # Genel ağırlıklı uyum yüzdesi
    ham_uyum = (
        0.38 * sekil_uyumu
        + 0.28 * yapisal_uyum
        + 0.18 * baski_uyumu
        + 0.16 * akicilik_uyumu
    )

    # Güvenlik kuralları:
    # (a) Tamamen farklı şekilli bir imza sadece akıcı olduğu için 'Uyuşuyor' çıkamaz
    if sekil_uyumu < 48.0:
        ham_uyum = min(ham_uyum, sekil_uyumu + 8.0)
    # (b) Belirgin tereddüt sıçraması varsa taklit uyarısı için üst sınırı düşür
    if fazla_tereddut >= 20.0:
        ham_uyum = min(ham_uyum, 60.0)

    uyum_yuzdesi = round(float(np.clip(ham_uyum, 0.0, 100.0)), 1)

    # 3 kademeli net Türkçe karar (CEDAR 20 yazar / 260 gerçek imza kalibrasyonu)
    uyusma_esigi = 74.0 if len(gecerli_refler) >= 2 else 72.0
    risk_esigi = 58.0 if len(gecerli_refler) >= 2 else 56.0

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
    if sekil_uyumu >= 66.0:
        aciklamalar.append(
            f"Genel imza şekli, yazı eğimi (Sobel yön dağılımı) ve 4×8 çizgi yerleşimi uyumlu (%{sekil_uyumu:.1f})."
        )
    elif sekil_uyumu >= 48.0:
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
