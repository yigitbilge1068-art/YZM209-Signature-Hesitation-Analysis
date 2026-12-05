"""
Eşikleme Modülü (`src/thresholding.py`).

Ders 10 slaytlarındaki eşikleme yöntemlerini uygular ve kıyaslar:
- Global Otsu Eşikleme (cv2.threshold + cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
- Adaptif Gauss Eşikleme (cv2.adaptiveThreshold + cv2.ADAPTIVE_THRESH_GAUSSIAN_C)
- Düzensiz aydınlatma altında arka plan yanlış pozitif piksel oranı (FPR) kıyaslaması
"""

import time

import cv2
import numpy as np


# [Ders 10 - Blok Boyutu Ayarı]: Adaptif eşikleme pencere boyutunun tek sayı ve görüntüden küçük olmasını sağlar.
def gecerli_blok_boyutu_sec(goruntu_sekli: tuple[int, ...], blok_boyutu: int) -> int:
    """Adaptif eşikleme için geçerli en yakın tek blok boyutunu döndürür."""
    en_kucuk_kenar = min(goruntu_sekli[0], goruntu_sekli[1])
    blok = max(3, int(blok_boyutu))
    if blok % 2 == 0:
        blok += 1
    if blok >= en_kucuk_kenar:
        blok = en_kucuk_kenar - 1 if en_kucuk_kenar % 2 == 0 else en_kucuk_kenar - 2
        blok = max(3, blok)
    return blok


# [Ders 10 - Otsu ve Adaptif Eşikleme Karşılaştırması]: Global Otsu ile yerel Gauss adaptif eşiklemeyi uygular ve kıyaslar.
def esikleme_karsilastir(
    gurultusuz_l: np.ndarray,
    murekkep_koyulugu: np.ndarray | None = None,
    blok_boyutu: int = 51,
    c_sabiti: float = 13.0,
    referans_arka_plan: np.ndarray | None = None,
) -> dict:
    """Global Otsu ile Adaptif Gauss eşiklemeyi uygular ve arka plan gürültüsünü karşılaştırır."""
    baslangic = time.perf_counter()

    # [Ders 10 - Global Otsu Eşikleme]: Histogramdan tek küresel eşik bulur; koyu mürekkebi 255 (beyaz) yapar.
    otsu_esik, otsu_maske = cv2.threshold(
        gurultusuz_l,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    # [Ders 10 - Adaptif Gauss Eşikleme]: Her pikselin çevresine Gauss ağırlıklı ayrı eşik hesaplar.
    gecerli_blok = gecerli_blok_boyutu_sec(gurultusuz_l.shape, blok_boyutu)
    adaptif_maske = cv2.adaptiveThreshold(
        gurultusuz_l,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        gecerli_blok,
        c_sabiti,
    )

    # [Ders 10 - Arka Plan Hata Kıyaslaması]: Gölgeli kağıt bölgesindeki yanlış pozitif (FP) piksel oranını ölçer.
    referans_kullanildi = referans_arka_plan is not None
    if referans_arka_plan is not None:
        arka_plan_bool = referans_arka_plan.astype(bool)
    elif murekkep_koyulugu is not None:
        # Black-Hat haritasında çok düşük değerli bölgeler kağıt arka planı olarak alınır
        arka_plan_bool = murekkep_koyulugu < 0.12
    else:
        arka_plan_bool = adaptif_maske == 0

    arka_plan_sayisi = int(np.sum(arka_plan_bool))
    if arka_plan_sayisi > 0:
        otsu_fp = float(np.sum(otsu_maske[arka_plan_bool] > 0)) / float(arka_plan_sayisi)
        adaptif_fp = float(np.sum(adaptif_maske[arka_plan_bool] > 0)) / float(arka_plan_sayisi)
    else:
        otsu_fp = 0.0
        adaptif_fp = 0.0

    if otsu_fp > 1e-9:
        fp_azalma_yuzde = ((otsu_fp - adaptif_fp) / otsu_fp) * 100.0
    elif adaptif_fp <= 1e-9:
        fp_azalma_yuzde = 0.0
    else:
        fp_azalma_yuzde = -100.0

    sure_ms = (time.perf_counter() - baslangic) * 1000.0
    return {
        "otsu_maske": otsu_maske,
        "adaptif_maske": adaptif_maske,
        "otsu_esik_degeri": float(otsu_esik),
        "blok_boyutu": gecerli_blok,
        "c_sabiti": float(c_sabiti),
        "otsu_arka_plan_fp": otsu_fp,
        "adaptif_arka_plan_fp": adaptif_fp,
        "fp_azalma_yuzde": float(fp_azalma_yuzde),
        "referans_kullanildi": referans_kullanildi,
        "sure_ms": sure_ms,
    }
