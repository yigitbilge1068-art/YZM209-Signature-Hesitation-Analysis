"""
2. Hafta Doğrulama ve Performans Test Betiği (`tests/test_pipeline.py`).

H1 (ön işleme + adaptif eşikleme) ve H2 (morfoloji, 1-px iskelet, EDT kalınlık,
yoğunluk, duraksama blob tespiti, Sobel/Canny titreme indeksi ve basınç ısı
haritası) hedeflerini sentetik ve sıcak-kağıt mobil-ışık benzetimli örneklerle doğrular.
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

from src.morphology import morfolojik_analiz_yap
from src.pipeline import imza_analiz_et
from src.preprocessing import on_isleme_uygula
from src.samples import akici_imza_uret, tereddutlu_imza_uret


class TestHafta2ImzaAnalizi(unittest.TestCase):
    """2. Hafta (H1 + H2) klasik görüntü işleme testleri."""

    # [Test 1 - H1 Formatlar ve Süre]: Gri, BGR, saydam BGRA ve 2400x1200 görüntülerde < 150 ms.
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

    # [Test 2 - H1 Gölgeli ve Mobil-Işık Benzetimi]: Sıcak sarı kağıt + eğik gölge altında >= %30 FP azalması.
    def test_h1_golgeli_ve_mobil_isik_altinda_adaptif_vs_otsu(self) -> None:
        golgeli_bgr, gercek_fg = akici_imza_uret(
            genislik=900,
            yukseklik=320,
            duzensiz_aydinlatma=True,
            gurultu_seviyesi=0.8,
            tohum=77,
        )
        # Sıcak oda ışığı (hafif sarı-turuncu renk kayması) ve kamera odak yumuşaması benzetimi
        mobil_benzeri = golgeli_bgr.astype(np.float32)
        mobil_benzeri[:, :, 0] *= 0.86  # Mavi kanal biraz zayıf (sıcak ışık)
        mobil_benzeri[:, :, 2] = np.clip(mobil_benzeri[:, :, 2] * 1.03, 0, 255)
        mobil_benzeri_u8 = cv2.GaussianBlur(mobil_benzeri.astype(np.uint8), (3, 3), 0)

        sonuc = imza_analiz_et(mobil_benzeri_u8, referans_arka_plan=(gercek_fg == 0))
        self.assertTrue(sonuc["hedefler"]["h1_on_isleme_uygun"])
        self.assertGreater(sonuc["esikleme"]["otsu_arka_plan_fp"], 0.05)
        self.assertGreaterEqual(sonuc["esikleme"]["fp_azalma_yuzde"], 30.0)
        self.assertTrue(sonuc["hedefler"]["h1_fp_azalma_uygun"])
        self.assertTrue(sonuc["hedefler"]["h2_iskelet_uygun"])

    # [Test 3 - H2 Morfoloji ve İskelet]: beta(A) sınır formülü, 1-px kalınlık ve < %2 kopukluk sınar.
    def test_h2_morfoloji_iskelet_kalitesi_ve_sinir(self) -> None:
        for uretici in (akici_imza_uret, tereddutlu_imza_uret):
            img_bgr, _ = uretici(genislik=900, yukseklik=320, duzensiz_aydinlatma=False)
            for yontem in ("thin", "skeletonize"):
                sonuc = imza_analiz_et(img_bgr, inceltme_yontemi=yontem)
                morf = sonuc["morfoloji"]

                beklenen_sinir = cv2.subtract(
                    morf["temiz_maske"],
                    cv2.erode(morf["temiz_maske"], np.ones((3, 3), dtype=np.uint8)),
                )
                self.assertTrue(np.array_equal(morf["sinir_maskesi"], beklenen_sinir))
                self.assertGreater(morf["iskelet_piksel_sayisi"], 100)
                self.assertEqual(morf["bir_piksel_uyum_yuzde"], 100.0)
                self.assertLess(morf["kopukluk_yuzde"], 2.0)
                self.assertTrue(sonuc["hedefler"]["h2_iskelet_uygun"])

    # [Test 4 - H2 Öznitelik Ayrımı & Isı Haritası]: Akıcı vs tereddütlü farkı ve < 1 sn toplam süre.
    def test_h2_akici_vs_tereddutlu_oznitelikler_ve_isi_haritasi(self) -> None:
        akici_bgr, akici_fg = akici_imza_uret(
            genislik=900, yukseklik=320, duzensiz_aydinlatma=True, gurultu_seviyesi=0.7, tohum=11
        )
        tereddutlu_bgr, tereddutlu_fg = tereddutlu_imza_uret(
            genislik=900, yukseklik=320, duzensiz_aydinlatma=True, gurultu_seviyesi=0.7, tohum=22
        )

        sonuc_akici = imza_analiz_et(akici_bgr, referans_arka_plan=(akici_fg == 0))
        sonuc_tereddut = imza_analiz_et(tereddutlu_bgr, referans_arka_plan=(tereddutlu_fg == 0))

        self.assertLess(sonuc_akici["sureler"]["toplam_sn"], 1.0)
        self.assertLess(sonuc_tereddut["sureler"]["toplam_sn"], 1.0)

        ozn_a = sonuc_akici["oznitelikler"]
        ozn_t = sonuc_tereddut["oznitelikler"]
        self.assertGreater(ozn_t["kalinlik_cv"], ozn_a["kalinlik_cv"])
        self.assertGreater(ozn_t["kenar_titreme_indeksi"], ozn_a["kenar_titreme_indeksi"])
        self.assertGreaterEqual(ozn_t["blob_sayisi"], 3)
        self.assertGreater(ozn_t["blob_sayisi"], ozn_a["blob_sayisi"])

        # Basınç ısı haritası (H2) ve ön skor aralığı
        self.assertEqual(
            sonuc_tereddut["skorlama"]["bindirme_bgr"].shape,
            sonuc_tereddut["on_isleme"]["bgr"].shape,
        )
        self.assertGreater(
            sonuc_tereddut["skorlama"]["tereddut_skoru"] - sonuc_akici["skorlama"]["tereddut_skoru"],
            20.0,
        )

    # [Test 5 - Boş Görüntü Güvenliği]: Boş beyaz kağıtta sıfıra bölme olmadan çalışır.
    def test_bos_goruntu_guvenli_cikti(self) -> None:
        bos_beyaz = np.full((200, 500, 3), 245, dtype=np.uint8)
        morf_bos = morfolojik_analiz_yap(np.zeros((200, 500), dtype=np.uint8))
        self.assertEqual(morf_bos["iskelet_piksel_sayisi"], 0)
        self.assertEqual(morf_bos["kopukluk_yuzde"], 0.0)

        sonuc_bos = imza_analiz_et(bos_beyaz)
        self.assertGreaterEqual(sonuc_bos["skorlama"]["tereddut_skoru"], 0.0)
        self.assertLess(sonuc_bos["sureler"]["toplam_sn"], 1.0)


# [Konsol Raporu]: 2. hafta H1 + H2 doğrulama metriklerini ekrana yazdırır.
def hafta2_konsol_raporu() -> None:
    """Sentetik akıcı ve tereddütlü senaryoların 2. hafta H1+H2 doğrulama raporunu yazdırır."""
    print("\n" + "=" * 74)
    print("YZM209 IMZA ANALIZ SISTEMI - 2. HAFTA (H1 + H2) DOGRULAMA RAPORU")
    print("=" * 74)

    senaryolar = [
        ("Akici Imza (Golgeli Kagit + Gurultu)", akici_imza_uret(duzensiz_aydinlatma=True, tohum=11)),
        ("Tereddutlu Imza (Temiz Kagit)", tereddutlu_imza_uret(duzensiz_aydinlatma=False, tohum=22)),
        ("Tereddutlu Imza (Golgeli Kagit + Gurultu)", tereddutlu_imza_uret(duzensiz_aydinlatma=True, tohum=33)),
    ]

    for baslik, (img_bgr, gercek_fg) in senaryolar:
        r = imza_analiz_et(img_bgr, referans_arka_plan=(gercek_fg == 0))
        sure = r["sureler"]
        esik = r["esikleme"]
        morf = r["morfoloji"]
        ozn = r["oznitelikler"]
        skor = r["skorlama"]
        hedef = r["hedefler"]

        print(f"\n[{baslik}]")
        print(
            f"  H1 On Isleme Suresi   : {sure['on_isleme_ms']:6.2f} ms  "
            f"(Hedef < 150 ms -> {'OK' if hedef['h1_on_isleme_uygun'] else 'FAIL'})"
        )
        print(
            f"  H1 Arka Plan FP Azalma: %{esik['fp_azalma_yuzde']:6.2f}    "
            f"(Otsu=%{esik['otsu_arka_plan_fp']*100:.2f}, "
            f"Adaptif=%{esik['adaptif_arka_plan_fp']*100:.2f})"
        )
        print(
            f"  H2 Iskelet Kalitesi   : 1px=%{morf['bir_piksel_uyum_yuzde']:.1f}, "
            f"Kopukluk=%{morf['kopukluk_yuzde']:.3f} "
            f"(Hedef < %2 -> {'OK' if hedef['h2_iskelet_uygun'] else 'FAIL'})"
        )
        print(
            f"  H2 Oznitelikler       : Kalinlik={ozn['kalinlik_ortalama']:.2f}px "
            f"(Var={ozn['kalinlik_varyans']:.2f}, CV={ozn['kalinlik_cv']:.3f}), "
            f"Yogunluk={ozn['murekkep_yogunluk_ort']:.3f}, "
            f"Blob={ozn['blob_sayisi']}, "
            f"Titreme={ozn['kenar_titreme_indeksi']:.3f}"
        )
        print(
            f"  Toplam Analiz Suresi  : {sure['toplam_ms']:6.2f} ms ({sure['toplam_sn']:.4f} sn) "
            f"(Hedef < 1 sn -> {'OK' if hedef['h3_toplam_sure_uygun'] else 'FAIL'})"
        )
        print(
            f"  On Tereddut Skoru     : {skor['tereddut_skoru']:5.2f} / 100 "
            f"[{skor['seviye_etiketi']}]"
        )
    print("\n" + "=" * 74 + "\n")


if __name__ == "__main__":
    paket = unittest.defaultTestLoader.loadTestsFromTestCase(TestHafta2ImzaAnalizi)
    calistirici = unittest.TextTestRunner(verbosity=2)
    sonuc = calistirici.run(paket)
    hafta2_konsol_raporu()
    sys.exit(0 if sonuc.wasSuccessful() else 1)
