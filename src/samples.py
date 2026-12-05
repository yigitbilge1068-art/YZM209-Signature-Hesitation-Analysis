"""
Sentetik İmza Üretici Modülü (`src/samples.py`).

Testler ve Streamlit demo ekranı için kontrollü akıcı ve tereddütlü/titrek
imza görüntüleri üretir. Düzensiz aydınlatma (gölge gradyanı) ve tuz-biber
gürültüsü benzetimi içerir.
"""

import cv2
import numpy as np


# [Sentetik Kağıt Ortamı]: Gölge gradyanı, ince kağıt dokusu ve tuz-biber gürültüsü ekler.
def kagit_ortami_ekle(
    tuval_bgr: np.ndarray,
    rng: np.random.Generator,
    duzensiz_aydinlatma: bool,
    gurultu_seviyesi: float,
) -> np.ndarray:
    """Sentetik imza görüntüsüne isteğe bağlı gölge gradyanı ve gürültü uygular."""
    yukseklik, genislik = tuval_bgr.shape[:2]
    cikti = tuval_bgr.astype(np.float32)

    if duzensiz_aydinlatma:
        x_oran = np.linspace(0.0, 1.0, genislik, dtype=np.float32)[None, :]
        y_oran = np.linspace(0.0, 1.0, yukseklik, dtype=np.float32)[:, None]
        aydinlatma = 0.46 + 0.54 * np.clip(0.85 * x_oran + 0.20 * (1.0 - y_oran), 0.0, 1.0)
        cikti = cikti * aydinlatma[:, :, None]

    if gurultu_seviyesi > 0.0:
        gauss_gurultu = rng.normal(0.0, 7.0 * gurultu_seviyesi, size=(yukseklik, genislik, 1)).astype(
            np.float32
        )
        cikti = cikti + gauss_gurultu

        tuz_biber_olasilik = 0.0025 * gurultu_seviyesi
        rastgele = rng.random((yukseklik, genislik))
        cikti[rastgele < tuz_biber_olasilik] = 25.0
        cikti[rastgele > (1.0 - tuz_biber_olasilik)] = 252.0

    return np.clip(cikti, 0, 255).astype(np.uint8)


# [Temel İmza Eğrisi]: El yazısı kıvrımları ve bitiş çizgisi için x, y koordinatları üretir.
def temel_imza_egrisi(genislik: int, yukseklik: int, nokta_sayisi: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    """Parametrik sinüzoidal eğrilerle doğal görünümlü bir imza yolu oluşturur."""
    t = np.linspace(0.0, 1.0, nokta_sayisi, dtype=np.float64)
    x = (
        genislik * (0.09 + 0.80 * t)
        + genislik * 0.045 * np.sin(2.0 * np.pi * 4.5 * t)
        - genislik * 0.025 * np.sin(2.0 * np.pi * 9.0 * t + 0.6)
    )
    y = (
        yukseklik * 0.52
        - yukseklik * 0.24 * np.sin(2.0 * np.pi * 3.5 * t + 0.3)
        - yukseklik * 0.11 * np.cos(2.0 * np.pi * 7.0 * t)
        + yukseklik * 0.08 * (t - 0.5)
    )

    kuyruk = t > 0.82
    s = (t[kuyruk] - 0.82) / 0.18
    x[kuyruk] = genislik * (0.76 + 0.16 * s)
    y[kuyruk] = yukseklik * (0.58 + 0.08 * np.sin(np.pi * s))

    x = np.clip(x, 18.0, genislik - 19.0)
    y = np.clip(y, 18.0, yukseklik - 19.0)
    return x, y


# [Çizgi Çizdirme]: Verilen nokta, yarıçap ve renk dizileriyle tuval ve gerçek maskeyi çizer.
def imza_yolu_ciz(
    genislik: int,
    yukseklik: int,
    x: np.ndarray,
    y: np.ndarray,
    yaricaplar: np.ndarray,
    renkler_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Parametrik noktaları birleştirerek imza görüntüsünü ve doğrulama maskesini üretir."""
    tuval = np.full((yukseklik, genislik, 3), (244, 243, 240), dtype=np.uint8)
    gercek_maske = np.zeros((yukseklik, genislik), dtype=np.uint8)

    for i in range(len(x) - 1):
        p0 = (int(round(x[i])), int(round(y[i])))
        p1 = (int(round(x[i + 1])), int(round(y[i + 1])))
        kalinlik = max(2, int(round(2.0 * yaricaplar[i])))
        renk = (int(renkler_bgr[i, 0]), int(renkler_bgr[i, 1]), int(renkler_bgr[i, 2]))
        cv2.line(tuval, p0, p1, renk, thickness=kalinlik, lineType=cv2.LINE_AA)
        cv2.line(gercek_maske, p0, p1, 255, thickness=kalinlik, lineType=cv2.LINE_8)

    return tuval, gercek_maske


# [Akıcı İmza Üretici]: Sabit kalınlıklı, titreşimsiz ve duraksamasız test imzası oluşturur.
def akici_imza_uret(
    genislik: int = 900,
    yukseklik: int = 320,
    duzensiz_aydinlatma: bool = False,
    gurultu_seviyesi: float = 0.6,
    tohum: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Düşük tereddütlü, pürüzsüz sentetik imza görüntüsü ve gerçek maskesini döndürür."""
    rng = np.random.default_rng(tohum)
    x, y = temel_imza_egrisi(genislik, yukseklik, nokta_sayisi=1200)
    n = len(x)

    yaricaplar = np.full(n, 3.0, dtype=np.float64)
    renkler = np.tile(np.array([92, 42, 22], dtype=np.float64), (n, 1))

    tuval, gercek_maske = imza_yolu_ciz(genislik, yukseklik, x, y, yaricaplar, renkler)
    gurultulu = kagit_ortami_ekle(tuval, rng, duzensiz_aydinlatma, gurultu_seviyesi)
    return gurultulu, gercek_maske


# [Tereddütlü İmza Üretici]: El titremesi, kalınlık dalgalanması ve duraksama blobları ekler.
def tereddutlu_imza_uret(
    genislik: int = 900,
    yukseklik: int = 320,
    duzensiz_aydinlatma: bool = False,
    gurultu_seviyesi: float = 0.6,
    tohum: int = 108,
) -> tuple[np.ndarray, np.ndarray]:
    """Titrek kenarlı, değişken baskılı ve duraksama noktalı sentetik imza görüntüsü üretir."""
    rng = np.random.default_rng(tohum)
    x, y = temel_imza_egrisi(genislik, yukseklik, nokta_sayisi=1400)
    n = len(x)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)

    # Eğriye dik yönde yüksek frekanslı el titremesi ekle
    dx = np.gradient(x)
    dy = np.gradient(y)
    uzunluk = np.hypot(dx, dy) + 1e-9
    nx = -dy / uzunluk
    ny = dx / uzunluk

    titreme = (
        2.3 * np.sin(2.0 * np.pi * 68.0 * t)
        + 1.3 * np.sin(2.0 * np.pi * 115.0 * t + 0.9)
        + rng.normal(0.0, 0.75, size=n)
    )
    x_titrek = np.clip(x + nx * titreme, 18.0, genislik - 19.0)
    y_titrek = np.clip(y + ny * titreme, 18.0, yukseklik - 19.0)

    # Değişken kalem baskısı (yarıçap 1.8 - 5.4 px)
    yaricaplar = 3.1 + 1.35 * np.sin(2.0 * np.pi * 8.0 * t) + 0.55 * np.cos(2.0 * np.pi * 17.0 * t)
    yaricaplar = np.clip(yaricaplar, 1.8, 5.4)

    # Mürekkep koyuluğu dalgalanması
    ton_farki = 28.0 * np.sin(2.0 * np.pi * 6.0 * t + 0.4)
    renkler = np.clip(np.array([98, 46, 26], dtype=np.float64)[None, :] + ton_farki[:, None], 15, 155)

    tuval, gercek_maske = imza_yolu_ciz(genislik, yukseklik, x_titrek, y_titrek, yaricaplar, renkler)

    # İmza boyunca 6 adet duraksama (mürekkep birikmesi) noktası çiz
    durak_oranlari = [0.06, 0.23, 0.41, 0.59, 0.76, 0.93]
    for oran in durak_oranlari:
        indeks = int(oran * (n - 1))
        cx, cy = int(round(x_titrek[indeks])), int(round(y_titrek[indeks]))
        blob_r = int(rng.integers(7, 10))
        cv2.circle(tuval, (cx, cy), blob_r, (32, 16, 12), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(gercek_maske, (cx, cy), blob_r, 255, thickness=-1, lineType=cv2.LINE_8)

    gurultulu = kagit_ortami_ekle(tuval, rng, duzensiz_aydinlatma, gurultu_seviyesi)
    return gurultulu, gercek_maske
