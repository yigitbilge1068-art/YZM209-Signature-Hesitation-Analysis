"""
Ön İşleme Modülü (`src/preprocessing.py`).

Ders 2, 4, 5, 6, 8 ve 11 slaytlarındaki yöntemlerle imza görüntüsünü
eşikleme ve öznitelik çıkarımına hazırlar:
- BGR -> Gri ton ve BGR -> CIELAB (L* parlaklık kanalı)
- Doğrusal kontrast germe ((img - mn) / (mx - mn) * 255)
- Histogram hesabı (cv2.calcHist) ve isteğe bağlı histogram eşitleme (cv2.equalizeHist)
- Görüntü negatifi (255 - img)
- Medyan filtre (cv2.medianBlur) ve Gauss filtresi (cv2.GaussianBlur)
- Morfolojik Black-Hat (MORPH_BLACKHAT) ile aydınlatmadan bağımsız mürekkep koyuluğu
"""

import time

import cv2
import numpy as np


# [Ders 2 - Görüntü Hazırlama ve Boyutlandırma]: Girdiyi BGR uint8 matrisine çevirir ve gerekirse yeniden boyutlandırır.
def goruntu_hazirla(goruntu: np.ndarray, maks_boyut: int = 1400) -> tuple[np.ndarray, float]:
    """Girdi görüntüsünü 3 kanallı BGR uint8 biçimine getirir ve çok büyükse ölçekler."""
    if goruntu is None or not isinstance(goruntu, np.ndarray) or goruntu.size == 0:
        raise ValueError("Geçersiz veya boş görüntü verildi.")

    # [Ders 2 - Matris Veri Tipi Düzenleme]: Görüntü uint8 değilse 0-255 aralığına çevirir.
    if goruntu.dtype != np.uint8:
        gecici = np.clip(goruntu, 0, 255).astype(np.uint8)
    else:
        gecici = goruntu.copy()

    # [Ders 2 - Kanal Sayısı Kontrolü]: Gri veya 4 kanallı (BGRA) görüntüleri 3 kanallı BGR yapar.
    if gecici.ndim == 2:
        bgr = cv2.cvtColor(gecici, cv2.COLOR_GRAY2BGR)
    elif gecici.ndim == 3 and gecici.shape[2] == 4:
        # Saydam PNG arka planının siyah olmaması için beyaz kağıt üzerine birleştirir
        alfa = gecici[:, :, 3:4].astype(np.float32) / 255.0
        renk = gecici[:, :, :3].astype(np.float32)
        beyaz = np.full_like(renk, 255.0)
        bgr = np.clip(renk * alfa + beyaz * (1.0 - alfa), 0, 255).astype(np.uint8)
    elif gecici.ndim == 3 and gecici.shape[2] == 3:
        bgr = gecici
    else:
        raise ValueError(f"Desteklenmeyen görüntü boyutu: {gecici.shape}")

    # [Ders 2 - Yeniden Boyutlandırma]: Ön işleme süresini < 150 ms tutmak için büyük fotoğrafları ölçekler.
    yukseklik, genislik = bgr.shape[:2]
    en_buyuk = max(yukseklik, genislik)
    olcek = 1.0
    if maks_boyut > 0 and en_buyuk > maks_boyut:
        olcek = maks_boyut / float(en_buyuk)
        yeni_g = max(32, int(round(genislik * olcek)))
        yeni_y = max(32, int(round(yukseklik * olcek)))
        bgr = cv2.resize(bgr, (yeni_g, yeni_y), interpolation=cv2.INTER_AREA)

    return bgr, olcek


# [Ders 5 - Doğrusal Kontrast Germe]: (img - mn) / (mx - mn) * 255 formülüyle yoğunluğu 0-255 aralığına yayar.
def dogrusal_kontrast_germe(kanal: np.ndarray) -> np.ndarray:
    """Tek kanallı görüntünün en küçük ve en büyük değerlerini 0-255 aralığına gerer."""
    mn = float(np.min(kanal))
    mx = float(np.max(kanal))
    if mx - mn < 1e-6:
        return kanal.copy()

    gerilmis = ((kanal.astype(np.float32) - mn) / (mx - mn)) * 255.0
    return np.clip(gerilmis, 0, 255).astype(np.uint8)


# [Ders 2, 4, 5, 6, 8, 11 - Ön İşleme Akışı]: Renk dönüşümü, kontrast germe, gürültü giderme ve koyuluk haritası üretir.
def on_isleme_uygula(
    goruntu_bgr: np.ndarray,
    maks_boyut: int = 1400,
    medyan_boyut: int = 3,
    gauss_boyut: int = 3,
    histogram_esitle: bool = False,
) -> dict:
    """İmza görüntüsüne klasik ön işleme adımlarını uygular ve ara çıktıları döndürür."""
    baslangic = time.perf_counter()

    bgr, olcek = goruntu_hazirla(goruntu_bgr, maks_boyut=maks_boyut)

    # [Ders 2 - Gri Ton Dönüşümü]: RGB/BGR görüntüyü gri seviyeye dönüştürür.
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # [Ders 4 - CIELAB Renk Uzayı]: Mürekkep renginden bağımsız parlaklık için L* kanalını alır.
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ham = lab[:, :, 0]

    # [Ders 5 - Doğrusal Kontrast Germe]: Dar parlaklık aralığını 0-255 aralığına genişletir.
    l_gerilmis = dogrusal_kontrast_germe(l_ham)

    # [Ders 6 - Histogram Eşitleme]: İstenirse histogramı dengeler (isteğe bağlı).
    if histogram_esitle:
        l_kontrast = cv2.equalizeHist(l_gerilmis)
    else:
        l_kontrast = l_gerilmis

    # [Ders 6 - Histogram Hesabı]: Kontrast germe öncesi ve sonrası histogramları hesaplar.
    hist_ham = cv2.calcHist([l_ham], [0], None, [256], [0, 256]).flatten()
    hist_kontrast = cv2.calcHist([l_kontrast], [0], None, [256], [0, 256]).flatten()

    # [Ders 8 - Medyan Filtre]: Fotoğraftaki tekil tuz-biber (siyah/beyaz nokta) gürültülerini kenarı bozmadan siler.
    # Ortalama/Gauss filtre tuz-biberi etrafa yayar; Medyan ortanca değeri aldığı için noktayı tamamen yok eder.
    m_k = medyan_boyut if medyan_boyut % 2 == 1 else medyan_boyut + 1
    if m_k >= 3:
        l_medyan = cv2.medianBlur(l_kontrast, m_k)
    else:
        l_medyan = l_kontrast.copy()

    # [Ders 8 - Gauss Filtre]: Medyandan sonra kalan hafif kağıt dokusu ve kamera grenini yumuşatır.
    g_k = gauss_boyut if gauss_boyut % 2 == 1 else gauss_boyut + 1
    if g_k >= 3:
        gurultusuz_l = cv2.GaussianBlur(l_medyan, (g_k, g_k), 0)
    else:
        gurultusuz_l = l_medyan.copy()

    # [Ders 5 - Görüntü Negatifi]: 255 - L* işlemiyle koyu mürekkebi yüksek (parlak) sayısal değerlere çevirir.
    negatif_l = 255 - gurultusuz_l

    # [Ders 11 - Black-Hat Morfolojik İşlemi]: Kapama(L*) - L* farkıyla gölgeden bağımsız mürekkep koyuluğunu çıkarır.
    # Kağıdın bir köşesi gölgeli bile olsa sadece yerel olarak koyu olan kalem mürekkebini öne çıkarır.
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))
    blackhat = cv2.morphologyEx(gurultusuz_l, cv2.MORPH_BLACKHAT, bh_kernel)
    maks_bh = max(float(np.max(blackhat)), 40.0)
    murekkep_koyulugu = np.clip(blackhat.astype(np.float32) / maks_bh, 0.0, 1.0)

    sure_ms = (time.perf_counter() - baslangic) * 1000.0
    return {
        "bgr": bgr,
        "gri": gri,
        "l_ham": l_ham,
        "l_gerilmis": l_kontrast,
        "l_medyan": l_medyan,
        "gurultusuz_l": gurultusuz_l,
        "negatif_l": negatif_l,
        "blackhat": blackhat,
        "murekkep_koyulugu": murekkep_koyulugu,
        "hist_ham": hist_ham,
        "hist_kontrast": hist_kontrast,
        "olcek": olcek,
        "sure_ms": sure_ms,
    }
