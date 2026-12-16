"""
2. ve Final Sürüm Doğrulama ve Performans Test Betiği (`tests/test_pipeline.py`).

Tüm klasik DIP modüllerini ve H1–H3 hedeflerini doğrular:
- H1: Gri/BGR/BGRA/2400x1200 formatları, < 150 ms ön işleme, gölgeli ve
  mobil-ışık benzetimli zeminde >= %30 arka plan FP azalması
- H2: beta(A) sınır çıkarımı, %100 1-px kalınlık, < %2 kopukluk oranı,
  akıcı vs tereddütlü kalınlık CV, blob ve Sobel/Canny titreme ayrımı
- H3: < 1 sn toplam analiz süresi, 0–100 Tereddüt Skoru, JET/HOT ısı haritası
  ve 80 örnekli Akıcı/Tereddütlü + Mobil Kamera sınıflandırma doğrulaması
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

from evaluate_h3 import akici_tereddutlu_degerlendir, mobil_kamera_benzetimi
from src.comparison import imza_profili_cikar, imzalari_karsilastir
from src.morphology import morfolojik_analiz_yap
from src.pipeline import imza_analiz_et
from src.preprocessing import on_isleme_uygula
from src.samples import akici_imza_uret, tereddutlu_imza_uret


class TestImzaAnalizSistemi(unittest.TestCase):
    """Klasik sayısal görüntü işleme modüllerinin ve H1–H3 hedeflerinin tam testleri."""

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

        # Gri ve BGRA girdilerinde mobil kamera benzetimi güvenliği
        gri_girdi = cv2.cvtColor(akici_bgr, cv2.COLOR_BGR2GRAY)
        self.assertEqual(mobil_kamera_benzetimi(gri_girdi).shape[2], 3)
        self.assertEqual(mobil_kamera_benzetimi(bgra).shape[2], 3)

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
        mobil_benzeri = golgeli_bgr.astype(np.float32)
        mobil_benzeri[:, :, 0] *= 0.86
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

    # [Test 4 - H2 & H3 Öznitelik Ayrımı ve Süre]: Akıcı vs tereddütlü farkı ve < 1 sn toplam süre.
    def test_h2_h3_akici_vs_tereddutlu_ayrimi_ve_sure(self) -> None:
        akici_bgr, akici_fg = akici_imza_uret(
            genislik=900, yukseklik=320, duzensiz_aydinlatma=True, gurultu_seviyesi=0.7, tohum=11
        )
        tereddutlu_bgr, tereddutlu_fg = tereddutlu_imza_uret(
            genislik=900, yukseklik=320, duzensiz_aydinlatma=True, gurultu_seviyesi=0.7, tohum=22
        )

        sonuc_akici = imza_analiz_et(akici_bgr, referans_arka_plan=(akici_fg == 0))
        sonuc_tereddut = imza_analiz_et(tereddutlu_bgr, referans_arka_plan=(tereddutlu_fg == 0))

        self.assertTrue(sonuc_akici["hedefler"]["h3_toplam_sure_uygun"])
        self.assertTrue(sonuc_tereddut["hedefler"]["h3_toplam_sure_uygun"])

        ozn_a = sonuc_akici["oznitelikler"]
        ozn_t = sonuc_tereddut["oznitelikler"]
        self.assertGreater(ozn_t["kalinlik_cv"], ozn_a["kalinlik_cv"])
        self.assertGreater(ozn_t["kenar_titreme_indeksi"], ozn_a["kenar_titreme_indeksi"])
        self.assertGreaterEqual(ozn_t["blob_sayisi"], 3)
        self.assertGreater(ozn_t["blob_sayisi"], ozn_a["blob_sayisi"])

        s_a = sonuc_akici["skorlama"]["tereddut_skoru"]
        s_t = sonuc_tereddut["skorlama"]["tereddut_skoru"]
        self.assertGreaterEqual(s_a, 0.0)
        self.assertLessEqual(s_t, 100.0)
        self.assertGreater(s_t - s_a, 20.0)
        self.assertEqual(
            sonuc_tereddut["skorlama"]["bindirme_bgr"].shape,
            sonuc_tereddut["on_isleme"]["bgr"].shape,
        )

    # [Test 5 - H3 Sınıflandırma Başarımı]: 80 örnekli temiz/gölgeli/mobil-kamera setinde >= %90 doğruluk.
    def test_h3_siniflandirma_basarimi_ve_mobil_benzetim(self) -> None:
        rapor = akici_tereddutlu_degerlendir(skor_esigi=35.0)
        self.assertGreaterEqual(rapor["dogruluk_yuzde"], 90.0)
        self.assertGreaterEqual(rapor["f1_yuzde"], 90.0)
        self.assertLess(rapor["ort_on_isleme_ms"], 150.0)
        self.assertLess(rapor["ort_toplam_ms"], 1000.0)
        self.assertLess(rapor["ort_kopukluk_yuzde"], 2.0)

    # [Test 6 - Boş Görüntü Güvenliği]: Boş beyaz kağıtta sıfıra bölme olmadan çalışır.
    def test_bos_goruntu_guvenli_cikti(self) -> None:
        bos_beyaz = np.full((200, 500, 3), 245, dtype=np.uint8)
        morf_bos = morfolojik_analiz_yap(np.zeros((200, 500), dtype=np.uint8))
        self.assertEqual(morf_bos["iskelet_piksel_sayisi"], 0)
        self.assertEqual(morf_bos["kopukluk_yuzde"], 0.0)

        sonuc_bos = imza_analiz_et(bos_beyaz)
        self.assertGreaterEqual(sonuc_bos["skorlama"]["tereddut_skoru"], 0.0)
        self.assertLess(sonuc_bos["sureler"]["toplam_sn"], 1.0)

    # [Test 7 - Çoklu Referans Karşılaştırma]: Aynı kişi vs taklit vs farklı imza ayrımını doğrular.
    def test_coklu_referans_imza_karsilastirma(self) -> None:
        r1, _ = akici_imza_uret(duzensiz_aydinlatma=False, tohum=10)
        r2, _ = akici_imza_uret(duzensiz_aydinlatma=True, tohum=11)
        r3, _ = akici_imza_uret(duzensiz_aydinlatma=False, tohum=12)
        p_refs = [imza_profili_cikar(r) for r in (r1, r2, r3)]

        # Aynı kişinin farklı kamera ölçeği + mobil ışıklı yeni imzası -> Uyuşuyor
        ayni_img, _ = akici_imza_uret(duzensiz_aydinlatma=True, tohum=14)
        ayni_mob = mobil_kamera_benzetimi(cv2.resize(ayni_img, (720, 260)), egim_derece=1.2)
        res_ayni = imzalari_karsilastir(p_refs, imza_profili_cikar(ayni_mob))
        self.assertEqual(res_ayni["karar_kodu"], "uyusuyor")
        self.assertGreaterEqual(res_ayni["uyum_yuzdesi"], 74.0)

        # Tereddütlü taklit -> Uyuşmuyor / Riskli ve aynı kişiden belirgin düşük
        taklit_img, _ = tereddutlu_imza_uret(duzensiz_aydinlatma=True, tohum=25)
        taklit_mob = mobil_kamera_benzetimi(taklit_img, egim_derece=-1.2)
        res_taklit = imzalari_karsilastir(p_refs, imza_profili_cikar(taklit_mob))
        self.assertIn(res_taklit["karar_kodu"], ("riskli", "uyusmuyor"))
        self.assertGreater(res_ayni["uyum_yuzdesi"] - res_taklit["uyum_yuzdesi"], 15.0)

        # Tamamen farklı şekilli imza (dikey yoğun çizim) -> Uyuşmuyor
        farkli = np.full((320, 320, 3), 245, dtype=np.uint8)
        for xv in range(80, 240, 35):
            cv2.line(farkli, (xv, 35), (xv, 285), (30, 30, 30), 7)
        res_farkli = imzalari_karsilastir(p_refs, imza_profili_cikar(farkli))
        self.assertEqual(res_farkli["karar_kodu"], "uyusmuyor")
        self.assertLess(res_farkli["uyum_yuzdesi"], 58.0)

        # Boş kağıt -> güvenli 'gecersiz' yanıtı
        bos_beyaz = np.full((200, 500, 3), 245, dtype=np.uint8)
        res_bos = imzalari_karsilastir(p_refs, imza_profili_cikar(bos_beyaz))
        self.assertEqual(res_bos["karar_kodu"], "gecersiz")

        # Renkli/desenli kitap kapağı üstündeki beyaz not kağıdından otomatik imza ayıklama
        kapak = np.full((700, 900, 3), (35, 40, 170), dtype=np.uint8)
        cv2.putText(kapak, "MATEMATIK", (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (25, 25, 25), 10)
        not_kagidi = cv2.resize(r1, (440, 220))
        kapak[220:440, 230:670] = not_kagidi
        p_kapak = imza_profili_cikar(kapak, otomatik_kagit_kirp=True)
        self.assertTrue(p_kapak["kagit_kirpildi"])
        res_kapak = imzalari_karsilastir(p_refs, p_kapak)
        self.assertEqual(res_kapak["karar_kodu"], "uyusuyor")


# [Konsol Raporu]: H1-H3 tüm performans ve doğrulama metriklerini ekrana yazdırır.
def konsol_dogrulama_raporu() -> None:
    """Sentetik akıcı/tereddütlü ve sınıflandırma doğrulama raporunu konsola yazdırır."""
    print("\n" + "=" * 74)
    print("YZM209 IMZA TEREDDUT ANALIZ SISTEMI - FINAL (H1-H4) DOGRULAMA RAPORU")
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
            f"  H3 Toplam Analiz      : {sure['toplam_ms']:6.2f} ms ({sure['toplam_sn']:.4f} sn) "
            f"(Hedef < 1 sn -> {'OK' if hedef['h3_toplam_sure_uygun'] else 'FAIL'})"
        )
        print(
            f"  H3 Tereddut Skoru     : {skor['tereddut_skoru']:5.2f} / 100 "
            f"[{skor['seviye_etiketi']}]"
        )

    sinif = akici_tereddutlu_degerlendir(skor_esigi=35.0)
    print(
        f"\n[H3 80-Ornekli Akici/Tereddutlu + Mobil Kamera Benzetimi Seti]\n"
        f"  Dogruluk=%{sinif['dogruluk_yuzde']:.2f} | Kesinlik=%{sinif['kesinlik_yuzde']:.2f} | "
        f"Duyarlilik=%{sinif['duyarlilik_yuzde']:.2f} | F1=%{sinif['f1_yuzde']:.2f} | "
        f"Ort. Toplam={sinif['ort_toplam_ms']:.2f} ms"
    )
    print("\n" + "=" * 74 + "\n")


if __name__ == "__main__":
    paket = unittest.defaultTestLoader.loadTestsFromTestCase(TestImzaAnalizSistemi)
    calistirici = unittest.TextTestRunner(verbosity=2)
    sonuc = calistirici.run(paket)
    konsol_dogrulama_raporu()
    sys.exit(0 if sonuc.wasSuccessful() else 1)
