"""
Ana Analiz Boru Hattı (`src/pipeline.py`).

Ön işleme, adaptif/Otsu eşikleme, morfoloji + inceltme + EDT, öznitelik
çıkarımı ve 0–100 Tereddüt Skoru modüllerini sade ve doğrusal bir akışta
birleştirir; aşama bazlı süreleri ve H1–H3 başarı doğrulamalarını döndürür.
"""

import time

import cv2
import numpy as np

from src.features import oznitelik_cikar
from src.morphology import morfolojik_analiz_yap
from src.preprocessing import on_isleme_uygula
from src.scoring import tereddut_skoru_hesapla
from src.thresholding import esikleme_karsilastir


# [Ana İşlem Akışı]: Tüm klasik görüntü işleme aşamalarını sırayla çalıştırır ve süreleri ölçer.
def imza_analiz_et(
    goruntu_bgr: np.ndarray,
    maks_boyut: int = 1400,
    blok_boyutu: int = 51,
    c_sabiti: float = 13.0,
    inceltme_yontemi: str = "thin",
    histogram_esitle: bool = False,
    renk_haritasi_turu: str = "JET",
    opaklik: float = 0.80,
    referans_arka_plan: np.ndarray | None = None,
) -> dict:
    """İmza görüntüsünü uçtan uca klasik yöntemlerle analiz eder ve sonuç sözlüğü döndürür."""
    toplam_baslangic = time.perf_counter()

    # 1. Aşama — Ön İşleme: Görüntüyü standart boyuta alıp CIELAB L*, kontrast germe, Medyan+Gauss ve Black-Hat uygular
    on_isleme = on_isleme_uygula(
        goruntu_bgr=goruntu_bgr,
        maks_boyut=maks_boyut,
        histogram_esitle=histogram_esitle,
    )

    # Sentetik testlerde doğruluk ölçümü için verilen referans arka plan maskesini yeni boyuta eşleştirir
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

    # 2. Aşama — Eşikleme (Ders 10): Global Otsu ile Adaptif Gauss eşiklemeyi kıyaslayıp siyah-beyaz maske üretir
    esikleme = esikleme_karsilastir(
        gurultusuz_l=on_isleme["gurultusuz_l"],
        murekkep_koyulugu=on_isleme["murekkep_koyulugu"],
        blok_boyutu=blok_boyutu,
        c_sabiti=c_sabiti,
        referans_arka_plan=ref_arka_plan,
    )

    # 3. Aşama — Morfoloji ve İskelet (Ders 7 & 11): Açma/kapama, delik doldurma, sınır, 1-px iskelet ve EDT kalınlık ölçer
    morfoloji = morfolojik_analiz_yap(
        ikili_maske=esikleme["adaptif_maske"],
        yontem=inceltme_yontemi,
    )

    # 4. Aşama — Öznitelik Çıkarımı (Ders 7, 8, 9, 11): Kalınlık CV, koyuluk, duraksama (blob) ve Sobel/Canny titreme çıkarır
    oznitelikler = oznitelik_cikar(
        gurultusuz_l=on_isleme["gurultusuz_l"],
        murekkep_koyulugu=on_isleme["murekkep_koyulugu"],
        temiz_maske=morfoloji["temiz_maske"],
        sinir_maskesi=morfoloji["sinir_maskesi"],
        iskelet_maskesi=morfoloji["iskelet_maskesi"],
        uzaklik_haritasi=morfoloji["uzaklik_haritasi"],
        iskelet_kalinliklari=morfoloji["iskelet_kalinliklari"],
    )

    # 5. Aşama — Puanlama ve Isı Haritası (Ders 4 & 8): 0-100 Tereddüt Skoru ve JET/HOT renkli basınç haritası üretir
    skorlama = tereddut_skoru_hesapla(
        bgr=on_isleme["bgr"],
        temiz_maske=morfoloji["temiz_maske"],
        uzaklik_haritasi=morfoloji["uzaklik_haritasi"],
        murekkep_koyulugu=on_isleme["murekkep_koyulugu"],
        oznitelikler=oznitelikler,
        kopukluk_yuzde=morfoloji["kopukluk_yuzde"],
        renk_haritasi_turu=renk_haritasi_turu,
        opaklik=opaklik,
    )

    toplam_ms = (time.perf_counter() - toplam_baslangic) * 1000.0
    toplam_sn = toplam_ms / 1000.0

    sureler = {
        "on_isleme_ms": on_isleme["sure_ms"],
        "esikleme_ms": esikleme["sure_ms"],
        "morfoloji_ms": morfoloji["sure_ms"],
        "oznitelik_ms": oznitelikler["sure_ms"],
        "skorlama_ms": skorlama["sure_ms"],
        "toplam_ms": toplam_ms,
        "toplam_sn": toplam_sn,
    }

    hedefler = {
        "h1_on_isleme_uygun": on_isleme["sure_ms"] < 150.0,
        "h1_fp_azalma_uygun": esikleme["fp_azalma_yuzde"] >= 30.0,
        "h2_iskelet_uygun": (
            morfoloji["bir_piksel_uyum_yuzde"] >= 99.9
            and morfoloji["kopukluk_yuzde"] < 2.0
        ),
        "h3_toplam_sure_uygun": toplam_sn < 1.0,
    }

    return {
        "on_isleme": on_isleme,
        "esikleme": esikleme,
        "morfoloji": morfoloji,
        "oznitelikler": oznitelikler,
        "skorlama": skorlama,
        "sureler": sureler,
        "hedefler": hedefler,
    }
