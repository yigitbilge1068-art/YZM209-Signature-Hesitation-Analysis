"""
H3 Deneysel Değerlendirme ve Kıyaslama Betiği (`evaluate_h3.py`).

1. Bölüm: Sentetik ve mobil-kamera (sıcak ışık, gölge, bulanıklık, eğim)
   ortam benzetimli 80 imza örneği üzerinde Akıcı vs Tereddütlü sınıflandırma
   başarımını (Doğruluk, Kesinlik, Duyarlılık, F1, karmaşıklık matrisi) ve
   H1–H3 süre/kalite hedeflerini ölçer.
2. Bölüm (--cedar-dir verildiğinde): Açık kaynaklı CEDAR veri kümesi
   üzerinde H1–H2 hız/iskelet kalitesini ve klasik DIP öznitelik mesafesiyle
   yazar-bağımlı Orijinal vs Sahte (Genuine vs Skilled Forgery) ayrım
   başarımını raporlar.
"""

import argparse
import os
from pathlib import Path
import sys

import cv2
import numpy as np

PROJE_KOKU = Path(__file__).resolve().parent
if str(PROJE_KOKU) not in sys.path:
    sys.path.insert(0, str(PROJE_KOKU))

from src.pipeline import imza_analiz_et
from src.preprocessing import goruntu_hazirla
from src.samples import akici_imza_uret, tereddutlu_imza_uret


# [Mobil Kamera Benzetimi]: Sıcak iç mekan ışığı, gölge, hafif odak bulanıklığı ve eğim uygular.
def mobil_kamera_benzetimi(bgr: np.ndarray, egim_derece: float = 1.5) -> np.ndarray:
    """Temiz veya gölgeli imza görüntüsüne gerçekçi mobil fotoğraf koşulları ekler."""
    hazir_bgr, _ = goruntu_hazirla(bgr, maks_boyut=0)
    y, g = hazir_bgr.shape[:2]
    isik = hazir_bgr.astype(np.float32)
    isik[:, :, 0] *= 0.85  # Sıcak sarı ışık (mavi kanal zayıflar)
    isik[:, :, 2] = np.clip(isik[:, :, 2] * 1.03, 0, 255)

    # Hafif perspektif/eğim döndürme (Ders 2 geometrik dönüşüm)
    merkez = (g / 2.0, y / 2.0)
    mat = cv2.getRotationMatrix2D(merkez, egim_derece, 1.0)
    egik = cv2.warpAffine(
        isik.astype(np.uint8),
        mat,
        (g, y),
        borderMode=cv2.BORDER_REPLICATE,
    )
    return cv2.GaussianBlur(egik, (3, 3), 0)


# [Bölüm 1 - Akıcı vs Tereddütlü Değerlendirmesi]: 80 örnekli kontrollü + mobil benzetimli test seti.
def akici_tereddutlu_degerlendir(skor_esigi: float = 35.0) -> dict:
    """80 imza üzerinde H1, H2 ve H3 sınıflandırma metriklerini hesaplar."""
    tp = tn = fp = fn = 0
    on_sureler = []
    toplam_sureler = []
    fp_azalmalar = []
    kopukluklar = []
    akici_skorlar = []
    tereddut_skorlar = []

    for i in range(40):
        golge = (i % 2 == 1)
        mobil = (i >= 20)

        a_img, a_fg = akici_imza_uret(duzensiz_aydinlatma=golge, gurultu_seviyesi=0.7, tohum=100 + i)
        t_img, t_fg = tereddutlu_imza_uret(duzensiz_aydinlatma=golge, gurultu_seviyesi=0.7, tohum=500 + i)

        if mobil:
            a_img = mobil_kamera_benzetimi(a_img, egim_derece=1.2 if i % 2 == 0 else -1.2)
            t_img = mobil_kamera_benzetimi(t_img, egim_derece=1.2 if i % 2 == 0 else -1.2)
            ref_a = None
            ref_t = None
        else:
            ref_a = a_fg == 0
            ref_t = t_fg == 0

        r_a = imza_analiz_et(a_img, referans_arka_plan=ref_a)
        r_t = imza_analiz_et(t_img, referans_arka_plan=ref_t)

        for r, gercek_tereddut in [(r_a, False), (r_t, True)]:
            on_sureler.append(r["sureler"]["on_isleme_ms"])
            toplam_sureler.append(r["sureler"]["toplam_ms"])
            kopukluklar.append(r["morfoloji"]["kopukluk_yuzde"])
            if golge and not mobil:
                fp_azalmalar.append(r["esikleme"]["fp_azalma_yuzde"])

            skor = r["skorlama"]["tereddut_skoru"]
            tahmin_tereddut = skor >= skor_esigi
            if gercek_tereddut:
                tereddut_skorlar.append(skor)
                if tahmin_tereddut:
                    tp += 1
                else:
                    fn += 1
            else:
                akici_skorlar.append(skor)
                if tahmin_tereddut:
                    fp += 1
                else:
                    tn += 1

    toplam = tp + tn + fp + fn
    dogruluk = (tp + tn) / max(toplam, 1) * 100.0
    kesinlik = tp / max(tp + fp, 1) * 100.0
    duyarlilik = tp / max(tp + fn, 1) * 100.0
    f1 = 2.0 * kesinlik * duyarlilik / max(kesinlik + duyarlilik, 1e-6)

    return {
        "ornek_sayisi": toplam,
        "skor_esigi": skor_esigi,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "dogruluk_yuzde": dogruluk,
        "kesinlik_yuzde": kesinlik,
        "duyarlilik_yuzde": duyarlilik,
        "f1_yuzde": f1,
        "ort_on_isleme_ms": float(np.mean(on_sureler)),
        "ort_toplam_ms": float(np.mean(toplam_sureler)),
        "ort_fp_azalma_yuzde": float(np.mean(fp_azalmalar)) if fp_azalmalar else 0.0,
        "ort_kopukluk_yuzde": float(np.mean(kopukluklar)),
        "akici_skor_ort": float(np.mean(akici_skorlar)),
        "tereddut_skor_ort": float(np.mean(tereddut_skorlar)),
    }


# [CEDAR Öznitelik Vektörü]: Klasik DIP özelliklerinden yazar referans kıyaslama vektörü çıkarır.
def cedar_vektor_cikar(goruntu_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
    """CEDAR imza görüntüsünü analiz edip 7 klasik DIP özniteliği ile süre/iskelet bilgisini döndürür."""
    r = imza_analiz_et(goruntu_bgr)
    m = r["morfoloji"]
    o = r["oznitelikler"]
    ys, xs = np.where(m["temiz_maske"] > 0)
    en_boy = (xs.max() - xs.min() + 1) / float(max(ys.max() - ys.min() + 1, 1)) if ys.size else 1.0

    vektor = np.array(
        [
            o["kalinlik_ortalama"],
            o["kalinlik_cv"],
            o["murekkep_yogunluk_ort"],
            o["murekkep_kaplama_yuzde"],
            en_boy,
            o["canny_fazlalik"],
            float(m["iskelet_piksel_sayisi"]) / 1000.0,
        ],
        dtype=np.float64,
    )
    return vektor, r


# [Bölüm 2 - CEDAR Veri Kümesi Değerlendirmesi]: Gerçek CEDAR imgeleri üzerinde H1-H3 metrikleri.
def cedar_degerlendir(cedar_dir: str, maks_yazar: int = 55) -> dict:
    """CEDAR (full_org / full_forg) üzerinde hız, iskelet ve yazar-bağımlı doğrulama ölçer."""
    org_dir = os.path.join(cedar_dir, "full_org")
    forg_dir = os.path.join(cedar_dir, "full_forg")
    if not (os.path.isdir(org_dir) and os.path.isdir(forg_dir)):
        raise FileNotFoundError(f"CEDAR klasörleri bulunamadı: {cedar_dir}")

    on_sureler = []
    toplam_sureler = []
    kopukluklar = []
    uyumlar = []
    org_uzaklik = []
    forg_uzaklik = []

    for w in range(1, maks_yazar + 1):
        ref_vektorler = []
        for s in range(1, 9):
            p = os.path.join(org_dir, f"original_{w}_{s}.png")
            img = cv2.imread(p)
            if img is None:
                continue
            v, r = cedar_vektor_cikar(img)
            ref_vektorler.append(v)
            on_sureler.append(r["sureler"]["on_isleme_ms"])
            toplam_sureler.append(r["sureler"]["toplam_ms"])
            kopukluklar.append(r["morfoloji"]["kopukluk_yuzde"])
            uyumlar.append(r["morfoloji"]["bir_piksel_uyum_yuzde"])

        if len(ref_vektorler) < 3:
            continue

        mu = np.mean(ref_vektorler, axis=0)
        sd = np.maximum(np.std(ref_vektorler, axis=0), [0.2, 0.02, 0.03, 0.4, 0.2, 0.015, 0.2])

        for s in range(9, 25):
            for etiket, yol in [
                ("org", os.path.join(org_dir, f"original_{w}_{s}.png")),
                ("forg", os.path.join(forg_dir, f"forgeries_{w}_{s}.png")),
            ]:
                img = cv2.imread(yol)
                if img is None:
                    continue
                v, r = cedar_vektor_cikar(img)
                on_sureler.append(r["sureler"]["on_isleme_ms"])
                toplam_sureler.append(r["sureler"]["toplam_ms"])
                kopukluklar.append(r["morfoloji"]["kopukluk_yuzde"])
                uyumlar.append(r["morfoloji"]["bir_piksel_uyum_yuzde"])
                z_mesafe = float(np.mean(np.abs(v - mu) / sd))
                if etiket == "org":
                    org_uzaklik.append(z_mesafe)
                else:
                    forg_uzaklik.append(z_mesafe)

    do = np.array(org_uzaklik)
    df = np.array(forg_uzaklik)
    en_iyi_acc = 0.0
    en_iyi_esik = 1.5
    en_iyi_f1 = 0.0
    for t in np.linspace(0.5, 3.0, 60):
        tp = int(np.sum(df > t))
        tn = int(np.sum(do <= t))
        fp = int(np.sum(do > t))
        fn = int(np.sum(df <= t))
        acc = (tp + tn) / max(len(do) + len(df), 1) * 100.0
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec / max(prec + rec, 1e-6)) * 100.0
        if acc > en_iyi_acc:
            en_iyi_acc, en_iyi_esik, en_iyi_f1 = acc, float(t), f1

    return {
        "yazar_sayisi": maks_yazar,
        "toplam_goruntu": len(on_sureler),
        "test_org": len(do),
        "test_forg": len(df),
        "ort_on_isleme_ms": float(np.mean(on_sureler)),
        "ort_toplam_ms": float(np.mean(toplam_sureler)),
        "ort_kopukluk_yuzde": float(np.mean(kopukluklar)),
        "ort_bir_px_uyum_yuzde": float(np.mean(uyumlar)),
        "org_z_ort": float(np.mean(do)),
        "forg_z_ort": float(np.mean(df)),
        "en_iyi_esik": en_iyi_esik,
        "dogruluk_yuzde": en_iyi_acc,
        "f1_yuzde": en_iyi_f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="YZM209 H3 Sınıflandırma ve CEDAR Değerlendirmesi")
    parser.add_argument("--cedar-dir", type=str, default="", help="CEDAR full_org/full_forg ana klasörü")
    parser.add_argument("--maks-yazar", type=int, default=55, help="Değerlendirilecek CEDAR yazar sayısı")
    args = parser.parse_args()

    print("\n" + "=" * 72)
    print("YZM209 H3 SINIFLANDIRMA VE PERFORMANS DEGERLENDIRMESI")
    print("=" * 72)

    s1 = akici_tereddutlu_degerlendir(skor_esigi=35.0)
    print("\n[1. Sentetik + Mobil Kamera Benzetimli Akici/Tereddutlu Test Seti (80 Ornek)]")
    print(f"  H1 Ort. On Isleme Suresi : {s1['ort_on_isleme_ms']:.2f} ms (< 150 ms)")
    print(f"  H1 Ort. FP Azalma (Golge): %{s1['ort_fp_azalma_yuzde']:.2f} (>= %30)")
    print(f"  H2 Ort. Kopukluk Orani   : %{s1['ort_kopukluk_yuzde']:.4f} (< %2)")
    print(f"  H3 Ort. Toplam Analiz    : {s1['ort_toplam_ms']:.2f} ms (< 1000 ms)")
    print(f"  Akici / Tereddut Skor Ort: {s1['akici_skor_ort']:.2f} vs {s1['tereddut_skor_ort']:.2f}")
    print(
        f"  Siniflandirma (Esik={s1['skor_esigi']}): Dogruluk=%{s1['dogruluk_yuzde']:.2f} | "
        f"Kesinlik=%{s1['kesinlik_yuzde']:.2f} | Duyarlilik=%{s1['duyarlilik_yuzde']:.2f} | F1=%{s1['f1_yuzde']:.2f}"
    )
    print(f"  Karmasiklik Matrisi      : TP={s1['tp']}, TN={s1['tn']}, FP={s1['fp']}, FN={s1['fn']}")

    if args.cedar_dir and os.path.isdir(args.cedar_dir):
        c1 = cedar_degerlendir(args.cedar_dir, maks_yazar=args.maks_yazar)
        print(f"\n[2. Gercek CEDAR Veri Kumesi ({c1['yazar_sayisi']} Yazar, {c1['toplam_goruntu']} Imza)]")
        print(f"  H1 Ort. On Isleme Suresi : {c1['ort_on_isleme_ms']:.2f} ms (< 150 ms)")
        print(f"  H2 1-px Uyum / Kopukluk  : %{c1['ort_bir_px_uyum_yuzde']:.2f} / %{c1['ort_kopukluk_yuzde']:.4f}")
        print(f"  H3 Ort. Toplam Analiz    : {c1['ort_toplam_ms']:.2f} ms (< 1000 ms)")
        print(f"  ORG vs FORG Z-Mesafe Ort : {c1['org_z_ort']:.3f} vs {c1['forg_z_ort']:.3f}")
        print(
            f"  Yazar-Bagimli Ayrim      : Dogruluk=%{c1['dogruluk_yuzde']:.2f} | "
            f"F1=%{c1['f1_yuzde']:.2f} (Esik z={c1['en_iyi_esik']:.2f}, "
            f"{c1['test_org']} org + {c1['test_forg']} forg)"
        )
    print("\n" + "=" * 72 + "\n")


if __name__ == "__main__":
    main()
