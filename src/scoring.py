"""
Basınç Isı Haritası ve Ön Tereddüt Puanlama Modülü (`src/scoring.py`).

2. Hafta Durumu:
- H2 kapsamında `isi_haritasi_olustur` ile `COLORMAP_JET` / `COLORMAP_HOT`
  renkli mürekkep kalınlığı ve basınç ısı haritası üretimi tamamlandı.
- H3 kapsamında 4 ağırlıklı bileşenle ön puanlama (`tereddut_skoru_hesapla`)
  eklendi.
# TODO (Hafta 3): Açık kaynaklı CEDAR veri kümesi ve gerçek mobil kamera test
#                 seti üzerinde eşik/ağırlık kalibrasyonu ve sınıflandırma
#                 başarımı (Doğruluk, F1, ROC) değerlendirilecektir.
"""

import time

import cv2
import numpy as np


# [Skor Sınıflandırması]: 0-100 arası ön puanı okunabilir seviyeye ve renk koduna eşler.
def tereddut_seviyesi_belirle(skor: float) -> tuple[str, str]:
    """Skor değerine göre Türkçe seviye etiketi ve renk kodu döndürür."""
    if skor < 25.0:
        return "Çok Düşük Tereddüt (Akıcı ve Kararlı İmza)", "#16A34A"
    if skor < 50.0:
        return "Düşük–Orta Tereddüt (Hafif Baskı Değişimi)", "#CA8A04"
    if skor < 75.0:
        return "Orta–Yüksek Tereddüt (Belirgin Duraksama / Titreme)", "#EA580C"
    return "Yüksek Tereddüt (Yoğun Titreme ve Duraksama İzleri)", "#DC2626"


# [Ders 4 & Ders 8 - H2 Basınç/Kalınlık Isı Haritası]: Yerel kalınlık, koyuluk ve titreme alanını JET/HOT renkle boyar.
def isi_haritasi_olustur(
    bgr: np.ndarray,
    temiz_maske: np.ndarray,
    uzaklik_haritasi: np.ndarray,
    murekkep_koyulugu: np.ndarray,
    duraksama_noktalari: list[dict],
    renk_haritasi_turu: str = "JET",
    opaklik: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Piksel bazlı mürekkep kalınlığı/basınç ısı haritasını renklendirir ve imza üzerine bindirir."""
    yukseklik, genislik = temiz_maske.shape[:2]
    on_plan_bool = temiz_maske > 0

    if not np.any(on_plan_bool):
        bos_harita = np.zeros((yukseklik, genislik), dtype=np.float32)
        gri_zemin = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return bos_harita, np.zeros_like(bgr), gri_zemin

    taban_r = max(float(np.median(uzaklik_haritasi[on_plan_bool])), 1.0)
    medyan_koyuluk = float(np.median(murekkep_koyulugu[on_plan_bool]))

    # 1) Yerel kalınlık fazlalığı (baskı / yavaşlama)
    kalinlik_asimi = np.clip((uzaklik_haritasi - taban_r) / max(0.85 * taban_r, 1.0), 0.0, 1.0)

    # 2) Yerel mürekkep koyuluğu fazlalığı
    koyuluk_asimi = np.clip(
        (murekkep_koyulugu - max(medyan_koyuluk - 0.05, 0.20)) / 0.45, 0.0, 1.0
    )

    # [Ders 8 - Gauss Yumuşatma ile Kenar Salınımı]: Ham maske ile yumuşatılmış maske farkından titreme bölgesi çıkarılır.
    maske_f = on_plan_bool.astype(np.float32)
    maske_yumusak = cv2.GaussianBlur(maske_f, (7, 7), 0)
    yerel_titreme = np.clip(np.abs(maske_f - maske_yumusak) * 2.2, 0.0, 1.0)
    yerel_titreme = cv2.GaussianBlur(yerel_titreme, (7, 7), 0)

    # [Ders 8 - Blob Isı Alanı]: Tespit edilen duraksama noktalarını Gauss bulanıklaştırma ile ısı odağına çevirir.
    blob_haritasi = np.zeros((yukseklik, genislik), dtype=np.float32)
    for blob in duraksama_noktalari:
        r_isaret = max(4, int(round(blob["yaricap_px"])))
        cv2.circle(blob_haritasi, (blob["x"], blob["y"]), r_isaret, 1.0, thickness=-1)
    if duraksama_noktalari:
        blob_haritasi = cv2.GaussianBlur(blob_haritasi, (21, 21), 0)
        maks_b = float(np.max(blob_haritasi))
        if maks_b > 1e-6:
            blob_haritasi = blob_haritasi / maks_b

    ham_isi = (
        0.38 * kalinlik_asimi
        + 0.22 * koyuluk_asimi
        + 0.30 * yerel_titreme
        + 0.50 * blob_haritasi
    )
    yumusak_isi = cv2.GaussianBlur(ham_isi, (5, 5), 0)

    cizgi_bandi = cv2.dilate(temiz_maske, np.ones((3, 3), dtype=np.uint8)) > 0
    yerel_isi_haritasi = np.where(cizgi_bandi, np.clip(yumusak_isi, 0.05, 1.0), 0.0).astype(
        np.float32
    )

    # [Ders 4 - OpenCV Colormap Renklendirmesi]: Gri ısı haritasını COLORMAP_JET veya COLORMAP_HOT ile boyar.
    isi_u8 = np.clip(yerel_isi_haritasi * 255.0, 0, 255).astype(np.uint8)
    cmap_kodu = cv2.COLORMAP_HOT if renk_haritasi_turu.upper() == "HOT" else cv2.COLORMAP_JET
    renkli_harita = cv2.applyColorMap(isi_u8, cmap_kodu)
    salt_isi_bgr = np.where(cizgi_bandi[:, :, None], renkli_harita, np.uint8(20))

    # [Ders 2 - Gri Zemin Üzerine Ağırlıklı Bindirme]: Orijinal imzayı arka planda bırakarak ısıyı bindirir.
    gri_zemin = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    acik_zemin = np.clip(gri_zemin.astype(np.float32) * 0.88 + 30.0, 0, 255).astype(np.uint8)
    acik_zemin_bgr = cv2.cvtColor(acik_zemin, cv2.COLOR_GRAY2BGR)

    alfa = float(np.clip(opaklik, 0.1, 1.0))
    karisim = cv2.addWeighted(renkli_harita, alfa, acik_zemin_bgr, 1.0 - alfa, 0.0)
    bindirme_bgr = np.where(cizgi_bandi[:, :, None], karisim, acik_zemin_bgr)

    # Duraksama (blob) noktalarını okunaklı halkalarla işaretle
    for sira, blob in enumerate(duraksama_noktalari, start=1):
        yaricap = max(7, int(round(blob["yaricap_px"] * 1.4)))
        cv2.circle(bindirme_bgr, (blob["x"], blob["y"]), yaricap, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(bindirme_bgr, (blob["x"], blob["y"]), yaricap + 1, (0, 0, 220), 1, cv2.LINE_AA)
        cv2.putText(
            bindirme_bgr,
            f"D{sira}",
            (blob["x"] + yaricap + 2, max(12, blob["y"] - 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (20, 20, 180),
            1,
            cv2.LINE_AA,
        )

    return yerel_isi_haritasi, salt_isi_bgr, bindirme_bgr


# [Ön Tereddüt Puanı & H2 Isı Haritası]: H2 ısı haritasını üretir ve Hafta 3 kalibrasyonuna hazır ön skor hesaplar.
def tereddut_skoru_hesapla(
    bgr: np.ndarray,
    temiz_maske: np.ndarray,
    uzaklik_haritasi: np.ndarray,
    murekkep_koyulugu: np.ndarray,
    oznitelikler: dict,
    kopukluk_yuzde: float,
    renk_haritasi_turu: str = "JET",
    opaklik: float = 0.80,
) -> dict:
    """Özniteliklerden ön 0-100 Tereddüt Skoru ve renkli basınç ısı haritası üretir."""
    baslangic = time.perf_counter()

    # 1) Kalınlık değişkenliği alt skoru (0-1)
    s_kalinlik = float(np.clip((oznitelikler["kalinlik_cv"] - 0.12) / 0.30, 0.0, 1.0))

    # 2) Duraksama (blob) yoğunluğu alt skoru (0-1)
    if oznitelikler["blob_sayisi"] > 0:
        yogunluk_n = float(np.clip(oznitelikler["bin_px_basina_blob"] / 5.0, 0.0, 1.0))
        siddet_n = float(np.clip(oznitelikler["blob_siddet_ort"] / 1.15, 0.0, 1.0))
        s_blob = 0.70 * yogunluk_n + 0.30 * siddet_n
    else:
        s_blob = 0.0

    # 3) Kenar titremesi alt skoru (0-1)
    s_titreme = float(np.clip(oznitelikler["kenar_titreme_indeksi"], 0.0, 1.0))

    # 4) Mürekkep düzensizliği ve kopukluk alt skoru (0-1)
    yog_std_n = float(np.clip((oznitelikler["murekkep_yogunluk_std"] - 0.03) / 0.10, 0.0, 1.0))
    yog_aralik_n = float(np.clip((oznitelikler["murekkep_yogunluk_aralik"] - 0.08) / 0.25, 0.0, 1.0))
    kopuk_n = float(np.clip(kopukluk_yuzde / 5.0, 0.0, 1.0))
    s_murekkep = 0.45 * yog_std_n + 0.35 * yog_aralik_n + 0.20 * kopuk_n

    alt_skorlar = {
        "Kalınlık Değişkenliği": round(s_kalinlik * 100.0, 2),
        "Duraksama (Blob) Yoğunluğu": round(s_blob * 100.0, 2),
        "Kenar Titremesi": round(s_titreme * 100.0, 2),
        "Mürekkep & Süreksizlik": round(s_murekkep * 100.0, 2),
    }

    # TODO (Hafta 3): CEDAR ve mobil kamera test seti üzerinde ağırlıklar ve sınıflandırma eşiği kalibre edilecek.
    faktor_katkilari = {
        "Kalınlık Değişkenliği": round(0.25 * s_kalinlik * 100.0, 2),
        "Duraksama (Blob) Yoğunluğu": round(0.30 * s_blob * 100.0, 2),
        "Kenar Titremesi": round(0.30 * s_titreme * 100.0, 2),
        "Mürekkep & Süreksizlik": round(0.15 * s_murekkep * 100.0, 2),
    }

    toplam_skor = round(float(np.clip(sum(faktor_katkilari.values()), 0.0, 100.0)), 2)
    seviye_etiketi, seviye_rengi = tereddut_seviyesi_belirle(toplam_skor)

    aciklamalar = []
    if alt_skorlar["Kalınlık Değişkenliği"] >= 50.0:
        aciklamalar.append(
            f"Çizgi kalınlığı değişkenliği yüksek (CV={oznitelikler['kalinlik_cv']:.2f}, "
            f"ort={oznitelikler['kalinlik_ortalama']:.1f} px); kalem baskısı dalgalanmış."
        )
    else:
        aciklamalar.append(
            f"Çizgi kalınlığı kararlı (ort={oznitelikler['kalinlik_ortalama']:.1f} px, "
            f"CV={oznitelikler['kalinlik_cv']:.2f})."
        )

    if oznitelikler["blob_sayisi"] > 0:
        aciklamalar.append(
            f"İmza boyunca {oznitelikler['blob_sayisi']} adet duraksama/mürekkep birikmesi "
            f"noktası tespit edildi."
        )
    else:
        aciklamalar.append("Belirgin bir kalem duraksaması (blob) saptanmadı.")

    if alt_skorlar["Kenar Titremesi"] >= 45.0:
        aciklamalar.append(
            f"Sobel/Canny kenar titreme indeksi yüksek ({oznitelikler['kenar_titreme_indeksi']:.2f}); "
            "el titremesi ve sınır pürüzlülüğü belirgin."
        )
    else:
        aciklamalar.append(
            f"Kenar akıcılığı düzgün (titreme indeksi={oznitelikler['kenar_titreme_indeksi']:.2f})."
        )

    if kopukluk_yuzde >= 2.0:
        aciklamalar.append(f"İskelet kopukluk oranı %{kopukluk_yuzde:.2f} (>= %2 sınırı).")
    else:
        aciklamalar.append(f"İskelet bütünlüğü korundu (kopukluk=%{kopukluk_yuzde:.2f} < %2).")

    yerel_isi, salt_isi_bgr, bindirme_bgr = isi_haritasi_olustur(
        bgr=bgr,
        temiz_maske=temiz_maske,
        uzaklik_haritasi=uzaklik_haritasi,
        murekkep_koyulugu=murekkep_koyulugu,
        duraksama_noktalari=oznitelikler["duraksama_noktalari"],
        renk_haritasi_turu=renk_haritasi_turu,
        opaklik=opaklik,
    )

    sure_ms = (time.perf_counter() - baslangic) * 1000.0
    return {
        "tereddut_skoru": toplam_skor,
        "seviye_etiketi": seviye_etiketi,
        "seviye_rengi": seviye_rengi,
        "alt_skorlar": alt_skorlar,
        "faktor_katkilari": faktor_katkilari,
        "aciklamalar": aciklamalar,
        "yerel_isi_haritasi": yerel_isi,
        "salt_isi_bgr": salt_isi_bgr,
        "bindirme_bgr": bindirme_bgr,
        "sure_ms": sure_ms,
    }
