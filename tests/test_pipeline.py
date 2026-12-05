"""
1. Hafta Doğrulama ve H1 Performans Test Betiği (`tests/test_pipeline.py`).

Yalnızca H1 hedeflerini doğrular:
- Gri, BGR, saydam BGRA ve büyük boyutlu görüntülerde ön işleme doğruluğu
- Ön işleme süresi < 150 ms
- Gölgeli/gürültülü zeminde Adaptif Gauss eşiklemenin Global Otsu'ya göre
  arka plan yanlış pozitif piksel oranını >= %30 azaltması
"""

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

# Doğrudan `python tests/test_pipeline.py` ile çalıştırmada proje kökünü ekle
PROJE_KOKU = Path(__file__).resolve().parent.parent
if str(PROJE_KOKU) not in sys.path:
    sys.path.insert(0, str(PROJE_KOKU))

from src.pipeline import imza_analiz_et
from src.preprocessing import on_isleme_uygula
from src.samples import akici_imza_uret


class TestHafta1H1Hedefleri(unittest.TestCase):
    """1. Hafta (H1) ön işleme ve adaptif eşikleme testleri."""

    # [Test 1 - Ön İşleme Formatları ve H1 Süresi]: Gri, BGR, saydam BGRA ve 2400x1200 görüntüleri sınar.
    def test_on_isleme_formatlari_ve_h1_suresi(self) -> None:
        akici_bgr, _ = akici_imza_uret(genislik=900, yukseklik=320)
        sonuc_bgr = on_isleme_uygula(akici_bgr)
        self.assertEqual(sonuc_bgr["gri"].ndim, 2)
        self.assertEqual(sonuc_bgr["l_ham"].shape, sonuc_bgr["gri"].shape)
        self.assertTrue(np.array_equal(sonuc_bgr["negatif_l"], 255 - sonuc_bgr["gurultusuz_l"]))
        self.assertEqual(len(sonuc_bgr["hist_ham"]), 256)
        self.assertLess(sonuc_bgr["sure_ms"], 150.0)

        # Saydam PNG (BGRA) desteği
        bgra = np.zeros((240, 600, 4), dtype=np.uint8)
        cv2.line(bgra, (50, 120), (550, 120), (20, 20, 20, 255), thickness=6)
        sonuc_bgra = on_isleme_uygula(bgra)
        self.assertGreater(float(np.mean(sonuc_bgra["gurultusuz_l"])), 200.0)

        # Büyük fotoğraf boyutu (2400x1200) -> otomatik ölçekleme ile H1 < 150 ms
        buyuk_img, _ = akici_imza_uret(genislik=2400, yukseklik=1200)
        sonuc_buyuk = on_isleme_uygula(buyuk_img)
        self.assertLess(sonuc_buyuk["sure_ms"], 150.0)

    # [Test 2 - H1 Eşikleme Başarımı]: Gölgeli zeminde Adaptif Gauss'un Otsu'ya göre >= %30 FP azalması.
    def test_h1_golgeli_ortamda_adaptif_vs_otsu(self) -> None:
        golgeli_bgr, gercek_fg = akici_imza_uret(
            genislik=900,
            yukseklik=320,
            duzensiz_aydinlatma=True,
            gurultu_seviyesi=0.8,
            tohum=77,
        )
        ref_arka_plan = gercek_fg == 0
        sonuc = imza_analiz_et(golgeli_bgr, referans_arka_plan=ref_arka_plan)

        self.assertTrue(sonuc["hedefler"]["h1_on_isleme_uygun"])
        self.assertGreater(sonuc["esikleme"]["otsu_arka_plan_fp"], 0.05)
        self.assertGreaterEqual(sonuc["esikleme"]["fp_azalma_yuzde"], 30.0)
        self.assertTrue(sonuc["hedefler"]["h1_fp_azalma_uygun"])

    # [Test 3 - Boş Görüntü Güvenliği]: Boş beyaz kağıtta sıfıra bölme hatası oluşmaz.
    def test_bos_goruntu_h1_guvenli(self) -> None:
        bos_beyaz = np.full((200, 500, 3), 245, dtype=np.uint8)
        sonuc = imza_analiz_et(bos_beyaz)
        self.assertTrue(sonuc["hedefler"]["h1_on_isleme_uygun"])
        self.assertEqual(int(np.count_nonzero(sonuc["esikleme"]["adaptif_maske"])), 0)


# [Konsol H1 Raporu]: Ön işleme süresi ve Otsu vs Adaptif FP azalmasını ekrana yazar.
def h1_konsol_raporu() -> None:
    """1. hafta (H1) performans ve eşikleme doğrulama çıktısını konsola yazdırır."""
    print("\n" + "=" * 68)
    print("YZM209 IMZA ANALIZ SISTEMI - 1. HAFTA (H1) DOGRULAMA RAPORU")
    print("=" * 68)

    golgeli_bgr, gercek_fg = akici_imza_uret(
        genislik=900, yukseklik=320, duzensiz_aydinlatma=True, gurultu_seviyesi=0.8, tohum=77
    )
    sonuc = imza_analiz_et(golgeli_bgr, referans_arka_plan=(gercek_fg == 0))
    sure = sonuc["sureler"]
    esik = sonuc["esikleme"]
    hedef = sonuc["hedefler"]

    print(
        f"  On Isleme Suresi (H1 < 150 ms) : {sure['on_isleme_ms']:6.2f} ms -> "
        f"{'OK' if hedef['h1_on_isleme_uygun'] else 'FAIL'}"
    )
    print(f"  Esikleme Suresi                : {sure['esikleme_ms']:6.2f} ms")
    print(
        f"  Arka Plan FP Azalma (H1 >= %30): %{esik['fp_azalma_yuzde']:5.2f} "
        f"(Otsu=%{esik['otsu_arka_plan_fp']*100:.2f} -> Adaptif=%{esik['adaptif_arka_plan_fp']*100:.2f}) -> "
        f"{'OK' if hedef['h1_fp_azalma_uygun'] else 'FAIL'}"
    )
    print("=" * 68 + "\n")


if __name__ == "__main__":
    paket = unittest.defaultTestLoader.loadTestsFromTestCase(TestHafta1H1Hedefleri)
    calistirici = unittest.TextTestRunner(verbosity=2)
    sonuc = calistirici.run(paket)
    h1_konsol_raporu()
    sys.exit(0 if sonuc.wasSuccessful() else 1)
