"""
Öznitelik Çıkarım Modülü (`src/features.py`).

Ders 7, 8, 9, 10 ve 11 yöntemleriyle imzadan tereddüt göstergelerini çıkarır:
- Çizgi kalınlığı ortalaması, varyansı ve değişim katsayısı (EDT ile)
- İskelet boyunca mürekkep yoğunluğu ortalaması ve standart sapması
- Morfolojik kalınlaşma + bağlı bileşenlerle duraksama (blob) noktası tespiti
- Sobel gradyan büyüklüğü/yönü ve Canny kenar farkı ile el titremesi indeksi
"""

import time

import cv2
import numpy as np


# [Ders 7, 10 & 11 - Duraksama (Blob) Tespiti]: Yerel kalınlık artışlarını bağlı bileşen analiziyle bulur.
def duraksama_noktalarini_bul(
    temiz_maske: np.ndarray,
    iskelet_maskesi: np.ndarray,
    uzaklik_haritasi: np.ndarray,
    murekkep_koyulugu: np.ndarray,
) -> list[dict]:
    """Çizgi yarıçapının belirgin şekilde şiştiği duraksama (mürekkep birikmesi) noktalarını tespit eder."""
    iskelet_bool = iskelet_maskesi > 0
    on_plan_bool = temiz_maske > 0
    if not np.any(iskelet_bool) or not np.any(on_plan_bool):
        return []

    # İmzanın normal çizgi yarıçapını medyan üzerinden hesapla
    taban_r = max(float(np.median(uzaklik_haritasi[iskelet_bool])), 1.0)
    medyan_koyuluk = float(np.median(murekkep_koyulugu[iskelet_bool]))

    # [Ders 7 - 2B Konvolüsyon ile Kavşak Bulma]: İki çizginin kesiştiği kavşakları (komşu >= 3) işaretler.
    iskelet_u8 = np.where(iskelet_bool, np.uint8(1), np.uint8(0))
    komsu_cekirdek = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    komsu_sayisi = cv2.filter2D(iskelet_u8, cv2.CV_16U, komsu_cekirdek)
    kavsaklar = np.where(iskelet_bool & (komsu_sayisi >= 3), np.uint8(255), np.uint8(0))

    # [Ders 11 - Genleşme]: Kesişim bölgelerinin hemen çevresini kavşak alanı olarak genişletir.
    kavsak_cap = max(5, int(round(taban_r * 2.5)))
    if kavsak_cap % 2 == 0:
        kavsak_cap += 1  # Morfolojik çekirdek boyutu tek sayı olmalıdır
    kavsak_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kavsak_cap, kavsak_cap))
    kavsak_bolgesi = cv2.dilate(kavsaklar, kavsak_kernel) > 0

    # [Basınç / Duraksama Adayı]: Sensör olmadan kağıt üstündeki basıncı çizgi genişlemesinden yakalar.
    # İmzanın normal çizgi yarıçapını en az %38 (1.38 kat) ve 1.15 px aşan şişkin noktalar aday seçilir.
    edt_yumusak = cv2.GaussianBlur(uzaklik_haritasi, (5, 5), 0)
    sisme_maskesi = np.where(
        on_plan_bool & (edt_yumusak >= taban_r * 1.38) & ((edt_yumusak - taban_r) >= 1.15),
        np.uint8(255),
        np.uint8(0),
    )

    # [Ders 11 - Morfolojik Açma]: 1-2 piksellik rastgele şişme gürültülerini eler.
    sisme_maskesi = cv2.morphologyEx(sisme_maskesi, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))

    # Her şişkin mürekkep adasını tek tek ayırıp merkezini ve boyutunu bulur
    etiket_sayisi, etiketler, istatistikler, merkezler = cv2.connectedComponentsWithStats(
        sisme_maskesi, connectivity=8
    )

    duraksamalar: list[dict] = []
    for etiket in range(1, etiket_sayisi):
        alan = int(istatistikler[etiket, cv2.CC_STAT_AREA])
        if alan < 6:
            continue

        bolge = etiketler == etiket
        yerel_r = float(np.max(edt_yumusak[bolge]))
        oran = yerel_r / taban_r
        yerel_koyuluk = float(np.mean(murekkep_koyulugu[bolge]))

        # Basit bir X-kesişimi (kavşak) ise aşırı şişme veya ekstra mürekkep birikmesi şartı ara
        kavsak_icinde = bool(np.any(kavsak_bolgesi & bolge))
        murekkep_birikmis = yerel_koyuluk >= (medyan_koyuluk + 0.08)
        if kavsak_icinde and oran < 1.65 and not murekkep_birikmis:
            continue

        cx, cy = int(round(merkezler[etiket][0])), int(round(merkezler[etiket][1]))
        siddet = float(np.clip((oran - 1.0) * (0.7 + 0.5 * yerel_koyuluk), 0.0, 3.0))
        duraksamalar.append(
            {
                "x": cx,
                "y": cy,
                "yaricap_px": round(yerel_r, 2),
                "kalinlik_orani": round(oran, 2),
                "murekkep_yogunlugu": round(yerel_koyuluk, 3),
                "siddet": round(siddet, 3),
            }
        )

    duraksamalar.sort(key=lambda b: b["siddet"], reverse=True)
    return duraksamalar


# [Ders 8, 9 & 11 - Kenar Titreme Analizi]: Sobel büyüklük/yönü, Canny kenarı ve sınır pürüzlülüğünü ölçer.
def kenar_titremesi_hesapla(
    gurultusuz_l: np.ndarray,
    temiz_maske: np.ndarray,
    sinir_maskesi: np.ndarray,
    iskelet_piksel_sayisi: int,
    kalinlik_ortalama: float = 8.0,
) -> dict:
    """Sobel gradyan yön sapması, Canny kenar artışı ve sınır pürüzlülüğünden titreme indeksi üretir."""
    lum_f = gurultusuz_l.astype(np.float64)

    # [Ders 9 - Sobel Gradyan Büyüklüğü ve Yönü]: Yatay (gx), dikey (gy), büyüklük ve yön açılarını hesaplar.
    gx = cv2.Sobel(lum_f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum_f, cv2.CV_64F, 0, 1, ksize=3)
    sobel_buyukluk = np.sqrt(gx ** 2 + gy ** 2)
    sobel_yon = np.arctan2(gy, gx)

    # [Ders 8 - Çizgi Kalınlığına Uygun Gauss Yumuşatması]: İnce (<=6.5 px) çizgilerde 5x5, kalınlarda 7x7 kullanır.
    yumusatma_boyutu = 5 if kalinlik_ortalama < 6.5 else 7
    yumusak_l = cv2.GaussianBlur(gurultusuz_l, (yumusatma_boyutu, yumusatma_boyutu), 0)
    gx_y = cv2.Sobel(yumusak_l.astype(np.float64), cv2.CV_64F, 1, 0, ksize=3)
    gy_y = cv2.Sobel(yumusak_l.astype(np.float64), cv2.CV_64F, 0, 1, ksize=3)
    sobel_yon_yumusak = np.arctan2(gy_y, gx_y)

    # Sınır pikselleri üzerinde gradyan büyüklüğü ve iki ölçekli açı salınımı
    sinir_bool = sinir_maskesi > 0
    if np.any(sinir_bool):
        sobel_ort = float(np.mean(sobel_buyukluk[sinir_bool]))
        sobel_std = float(np.std(sobel_buyukluk[sinir_bool]))

        # İki açı farkını -pi/+pi sınırında yanlış sıçrama yapmaması için en kısa açıya çevirir
        fark = sobel_yon[sinir_bool] - sobel_yon_yumusak[sinir_bool]
        aci_farki = np.abs(np.arctan2(np.sin(fark), np.cos(fark)))
        yon_salinimi = float(np.mean(aci_farki))
    else:
        sobel_ort = 0.0
        sobel_std = 0.0
        yon_salinimi = 0.0

    # [Ders 9 - Canny Kenar Çıkarımı]: Ham ve Gauss yumuşatmalı görüntülerin Canny kenar sayılarını kıyaslar.
    canny_ham = cv2.Canny(gurultusuz_l, 50, 150)
    canny_yumusak = cv2.Canny(yumusak_l, 50, 150)

    cizgi_bolgesi = cv2.dilate(temiz_maske, np.ones((5, 5), dtype=np.uint8)) > 0
    canny_ham_sayisi = int(np.count_nonzero((canny_ham > 0) & cizgi_bolgesi))
    canny_yum_sayisi = int(np.count_nonzero((canny_yumusak > 0) & cizgi_bolgesi))

    if iskelet_piksel_sayisi > 0:
        canny_iskelet_orani = canny_ham_sayisi / float(iskelet_piksel_sayisi)
    else:
        canny_iskelet_orani = 0.0

    canny_fazlalik = max(
        0.0, (canny_ham_sayisi - canny_yum_sayisi) / float(max(canny_yum_sayisi, 1))
    )

    # [Ders 11 - Morfolojik Sınır Pürüzlülüğü]: Ham maske sınırı ile yumuşatılmış maske sınırı arasındaki fark.
    ham_sinir_uzunluk = int(np.count_nonzero(sinir_maskesi))
    if ham_sinir_uzunluk > 0:
        maske_yumusak = cv2.GaussianBlur(temiz_maske, (yumusatma_boyutu, yumusatma_boyutu), 0)
        _, yumusak_ikili = cv2.threshold(maske_yumusak, 127, 255, cv2.THRESH_BINARY)
        yumusak_asinma = cv2.erode(yumusak_ikili, np.ones((3, 3), dtype=np.uint8))
        yumusak_sinir = cv2.subtract(yumusak_ikili, yumusak_asinma)
        yumusak_sinir_uzunluk = int(np.count_nonzero(yumusak_sinir))
        sinir_puruzlulugu = max(
            0.0, (ham_sinir_uzunluk - yumusak_sinir_uzunluk) / float(max(yumusak_sinir_uzunluk, 1))
        )
    else:
        sinir_puruzlulugu = 0.0

    # Üç basit ölçüyü 0-1 aralığına çekip ağırlıklı toplayarak Kenar Titreme İndeksi oluştur
    bilesen_yon = float(np.clip((yon_salinimi - 0.048) / 0.045, 0.0, 1.0))
    bilesen_canny = float(np.clip((canny_fazlalik - 0.004) / 0.025, 0.0, 1.0))
    bilesen_sinir = float(np.clip((sinir_puruzlulugu - 0.005) / 0.015, 0.0, 1.0))

    titreme_indeksi = float(
        np.clip(0.50 * bilesen_yon + 0.25 * bilesen_canny + 0.25 * bilesen_sinir, 0.0, 1.0)
    )

    return {
        "sobel_buyukluk_ort": sobel_ort,
        "sobel_buyukluk_std": sobel_std,
        "sobel_yon_salinimi": yon_salinimi,
        "canny_iskelet_orani": float(canny_iskelet_orani),
        "canny_fazlalik": float(canny_fazlalik),
        "sinir_puruzlulugu": float(sinir_puruzlulugu),
        "kenar_titreme_indeksi": titreme_indeksi,
        "sobel_haritasi": sobel_buyukluk.astype(np.float32),
        "canny_haritasi": canny_ham,
    }


# [Öznitelik Çıkarım Akışı]: Kalınlık varyansı, mürekkep yoğunluğu, blob ve kenar titremesini birleştirir.
def oznitelik_cikar(
    gurultusuz_l: np.ndarray,
    murekkep_koyulugu: np.ndarray,
    temiz_maske: np.ndarray,
    sinir_maskesi: np.ndarray,
    iskelet_maskesi: np.ndarray,
    uzaklik_haritasi: np.ndarray,
    iskelet_kalinliklari: np.ndarray,
) -> dict:
    """Morfoloji ve ön işleme çıktılarından tüm nicel öznitelikleri hesaplar."""
    baslangic = time.perf_counter()

    iskelet_bool = iskelet_maskesi > 0
    on_plan_bool = temiz_maske > 0
    iskelet_px = int(np.count_nonzero(iskelet_bool))

    # 1) Çizgi kalınlığı istatistikleri (w = 2 * EDT)
    if iskelet_kalinliklari.size > 0:
        kal_ort = float(np.mean(iskelet_kalinliklari))
        kal_medyan = float(np.median(iskelet_kalinliklari))
        kal_std = float(np.std(iskelet_kalinliklari))
        kal_var = float(np.var(iskelet_kalinliklari))
        kal_cv = float(kal_std / max(kal_ort, 1e-6))
    else:
        kal_ort = kal_medyan = kal_std = kal_var = kal_cv = 0.0

    # 2) Mürekkep yoğunluğu istatistikleri (kenar yumuşatmasını dışlamak için iskelet çekirdeği)
    olcum_bolgesi = iskelet_bool if np.any(iskelet_bool) else on_plan_bool
    if np.any(olcum_bolgesi):
        koyuluk_degerleri = murekkep_koyulugu[olcum_bolgesi]
        yog_ort = float(np.mean(koyuluk_degerleri))
        yog_std = float(np.std(koyuluk_degerleri))
        yog_aralik = float(np.percentile(koyuluk_degerleri, 90) - np.percentile(koyuluk_degerleri, 10))
    else:
        yog_ort = yog_std = yog_aralik = 0.0
    murekkep_kaplama_yuzde = float(np.mean(on_plan_bool) * 100.0)

    # 3) Duraksama (blob) noktaları
    duraksamalar = duraksama_noktalarini_bul(
        temiz_maske=temiz_maske,
        iskelet_maskesi=iskelet_maskesi,
        uzaklik_haritasi=uzaklik_haritasi,
        murekkep_koyulugu=murekkep_koyulugu,
    )
    blob_sayisi = len(duraksamalar)
    bin_px_basina_blob = (blob_sayisi / float(iskelet_px)) * 1000.0 if iskelet_px > 0 else 0.0
    blob_siddet_ort = float(np.mean([b["siddet"] for b in duraksamalar])) if duraksamalar else 0.0

    # 4) Sobel & Canny kenar titreme analizi
    kenar_sonuc = kenar_titremesi_hesapla(
        gurultusuz_l=gurultusuz_l,
        temiz_maske=temiz_maske,
        sinir_maskesi=sinir_maskesi,
        iskelet_piksel_sayisi=iskelet_px,
        kalinlik_ortalama=kal_ort,
    )

    sure_ms = (time.perf_counter() - baslangic) * 1000.0
    return {
        "kalinlik_ortalama": kal_ort,
        "kalinlik_medyan": kal_medyan,
        "kalinlik_std": kal_std,
        "kalinlik_varyans": kal_var,
        "kalinlik_cv": kal_cv,
        "murekkep_yogunluk_ort": yog_ort,
        "murekkep_yogunluk_std": yog_std,
        "murekkep_yogunluk_aralik": yog_aralik,
        "murekkep_kaplama_yuzde": murekkep_kaplama_yuzde,
        "blob_sayisi": blob_sayisi,
        "bin_px_basina_blob": float(bin_px_basina_blob),
        "blob_siddet_ort": blob_siddet_ort,
        "duraksama_noktalari": duraksamalar,
        "sobel_buyukluk_ort": kenar_sonuc["sobel_buyukluk_ort"],
        "sobel_buyukluk_std": kenar_sonuc["sobel_buyukluk_std"],
        "sobel_yon_salinimi": kenar_sonuc["sobel_yon_salinimi"],
        "canny_iskelet_orani": kenar_sonuc["canny_iskelet_orani"],
        "canny_fazlalik": kenar_sonuc["canny_fazlalik"],
        "sinir_puruzlulugu": kenar_sonuc["sinir_puruzlulugu"],
        "kenar_titreme_indeksi": kenar_sonuc["kenar_titreme_indeksi"],
        "sobel_haritasi": kenar_sonuc["sobel_haritasi"],
        "canny_haritasi": kenar_sonuc["canny_haritasi"],
        "sure_ms": sure_ms,
    }
