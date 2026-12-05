"""
Tereddüt Puanlama ve Isı Haritası Modülü (`src/scoring.py`).

1. Hafta Durumu: Taslak (Stub).
Hafta 3 kapsamında açıklanabilir 0–100 Tereddüt Skoru ve Ders 4 OpenCV
Colormap (COLORMAP_JET / COLORMAP_HOT) tabanlı basınç/tereddüt ısı
haritası bindirmesi eklenecektir.
"""

import numpy as np


# TODO (Hafta 3): 4 ağırlıklı alt faktörden açıklanabilir 0–100 Tereddüt Skoru hesabı
#                 ve Ders 4 COLORMAP_JET/HOT basınç-tereddüt ısı haritası eklenecek.
def tereddut_skoru_hesapla(
    bgr: np.ndarray,
    oznitelikler: dict | None = None,
    renk_haritasi_turu: str = "JET",
) -> dict:
    """Tereddüt puanlama ve ısı haritası üretimi için 1. hafta taslak fonksiyonu."""
    return {
        "durum": "taslak",
        "mesaj": "Hafta 3 kapsamında eklenecektir.",
        "renk_haritasi_turu": renk_haritasi_turu,
        "tereddut_skoru": None,
        "bindirme_bgr": bgr,
        "sure_ms": 0.0,
    }
