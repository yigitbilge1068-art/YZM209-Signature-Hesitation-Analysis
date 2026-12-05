"""
Ana Analiz Boru Hattı (`src/pipeline.py`).

1. Hafta Akışı:
Yalnızca Ön İşleme (`on_isleme_uygula`) ve Eşikleme (`esikleme_karsilastir`)
aşamalarını çalıştırır; H1 başarı ölçütlerini (< 150 ms ön işleme süresi ve
Global Otsu'ya göre >= %30 arka plan yanlış pozitif azaltma) döndürür.
"""

import time

import cv2
import numpy as np

from src.preprocessing import on_isleme_uygula
from src.thresholding import esikleme_karsilastir


# [1. Hafta Ana Akışı]: Ön işleme ve adaptif eşikleme aşamalarını çalıştırıp H1 hedeflerini ölçer.
def imza_analiz_et(
    goruntu_bgr: np.ndarray,
    maks_boyut: int = 1400,
    blok_boyutu: int = 51,
    c_sabiti: float = 13.0,
    histogram_esitle: bool = False,
    referans_arka_plan: np.ndarray | None = None,
) -> dict:
    """1. hafta kapsamında ön işleme ve adaptif/Otsu eşikleme akışını yürütür."""
    toplam_baslangic = time.perf_counter()

    # 1. Aşama: Ön İşleme (Ders 2, 4, 5, 6, 8, 11 - H1 hedefi < 150 ms)
    on_isleme = on_isleme_uygula(
        goruntu_bgr=goruntu_bgr,
        maks_boyut=maks_boyut,
        histogram_esitle=histogram_esitle,
    )

    # Referans arka plan maskesi verildiyse ve görüntü küçültüldüyse maskeyi eşleştir
    ref_arka_plan = referans_arka_plan
    if (
        referans_arka_plan is not None
        and referans_arka_plan.shape[:2] != on_isleme["gurultusuz_l"].shape[:2]
    ):
        yeni_y, yeni_g = on_isleme["gurultusuz_l"].shape[:2]
        ref_arka_plan = (
            cv2.resize(
                referans_arka_plan.astype(np.uint8),
                (yeni_g, yeni_y),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )

    # 2. Aşama: Global Otsu vs Adaptif Gauss Eşikleme (Ders 10 - H1 hedefi >= %30 FP azalma)
    esikleme = esikleme_karsilastir(
        gurultusuz_l=on_isleme["gurultusuz_l"],
        murekkep_koyulugu=on_isleme["murekkep_koyulugu"],
        blok_boyutu=blok_boyutu,
        c_sabiti=c_sabiti,
        referans_arka_plan=ref_arka_plan,
    )

    # TODO (Hafta 2): src/morphology.py -> morfolojik_analiz_yap() entegrasyonu eklenecek.
    # TODO (Hafta 2): src/features.py -> oznitelik_cikar() entegrasyonu eklenecek.
    # TODO (Hafta 3): src/scoring.py -> tereddut_skoru_hesapla() entegrasyonu eklenecek.

    toplam_ms = (time.perf_counter() - toplam_baslangic) * 1000.0
    sureler = {
        "on_isleme_ms": on_isleme["sure_ms"],
        "esikleme_ms": esikleme["sure_ms"],
        "toplam_ms": toplam_ms,
        "toplam_sn": toplam_ms / 1000.0,
    }

    hedefler = {
        "h1_on_isleme_uygun": on_isleme["sure_ms"] < 150.0,
        "h1_fp_azalma_uygun": esikleme["fp_azalma_yuzde"] >= 30.0,
    }

    return {
        "on_isleme": on_isleme,
        "esikleme": esikleme,
        "sureler": sureler,
        "hedefler": hedefler,
    }
