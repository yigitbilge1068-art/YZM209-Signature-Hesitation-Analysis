"""
Öznitelik Çıkarım Modülü (`src/features.py`).

1. Hafta Durumu: Taslak (Stub).
Hafta 2–3 kapsamında çizgi kalınlığı varyansı, mürekkep yoğunluğu,
duraksama noktası (blob) tespiti ve Sobel/Canny tabanlı kenar titreme
indeksi hesaplamaları eklenecektir.
"""

import numpy as np


# TODO (Hafta 2): Çizgi kalınlığı varyansı/CV, iskelet mürekkep yoğunluğu ve
#                 bağlı bileşen tabanlı duraksama noktası (blob) tespiti eklenecek.
# TODO (Hafta 3): Ders 9 Sobel (gx, gy, büyüklük, yön) ve Canny kenar farkı ile
#                 yüksek frekanslı el titreme indeksi eklenecek.
def oznitelik_cikar(
    gurultusuz_l: np.ndarray,
    murekkep_koyulugu: np.ndarray,
    temiz_maske: np.ndarray | None = None,
) -> dict:
    """İmza öznitelik çıkarımı için 1. hafta taslak fonksiyonu."""
    return {
        "durum": "taslak",
        "mesaj": "Hafta 2–3 kapsamında eklenecektir.",
        "kalinlik_ortalama": 0.0,
        "kalinlik_varyans": 0.0,
        "blob_sayisi": 0,
        "kenar_titreme_indeksi": 0.0,
        "sure_ms": 0.0,
    }
