"""
YZM209 - Sayısal Görüntü İşleme Bireysel Proje Arayüzü (`app.py`).

Modern Uygulama Arayüzü (Masaüstü + iPhone Uyumlu):
- 🛡️ İmza Doğrulama: 3 adımlı sade doğrulama akışı (Referans Ekle -> Test Ekle -> Sonuçlandır)
- 🔬 Teknik Analiz: Tüm Ders 2–11 aşamaları, parametre ayarları, histogram, Otsu vs Adaptif,
  Morfoloji/İskelet/EDT, Sobel/Canny ve yakınlaştırma inceleme aracı
- 📊 Deneysel Sonuçlar: Gerçek CEDAR (2.200 imza) ve 80 örnekli canlı H3 sınıflandırma testi
"""

import importlib
import io

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import streamlit as st

from evaluate_h3 import akici_tereddutlu_degerlendir, mobil_kamera_benzetimi
import src.comparison as _comparison_mod
from src.pipeline import imza_analiz_et
from src.samples import akici_imza_uret, tereddutlu_imza_uret

# Streamlit Cloud sıcak güncellemesinde eski alt modül önbellekte kalırsa v4.0'a zorla yenile
if getattr(_comparison_mod, "PROFIL_SURUM", "") != "v4.0":
    _comparison_mod = importlib.reload(_comparison_mod)

PROFIL_SURUM = getattr(_comparison_mod, "PROFIL_SURUM", "v4.0")
imza_profili_cikar = _comparison_mod.imza_profili_cikar
imzalari_karsilastir = _comparison_mod.imzalari_karsilastir


# ==============================================================================
# 1. YARDIMCI GÖRÜNTÜ VE GRAFİK FONKSİYONLARI
# ==============================================================================

def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    """OpenCV BGR matrisini ekranda doğru renk için RGB sırasına çevirir."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def harita_renklendir(harita_2b: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """2B sayısal haritayı [0, 255] aralığına çekip OpenCV renk haritasıyla boyar."""
    arr = harita_2b.astype(np.float32)
    en_buyuk = float(np.max(arr))
    if en_buyuk > 1e-6:
        norm_u8 = np.clip((arr / en_buyuk) * 255.0, 0, 255).astype(np.uint8)
    else:
        norm_u8 = np.zeros(arr.shape[:2], dtype=np.uint8)
    renkli_bgr = cv2.applyColorMap(norm_u8, colormap)
    return bgr_to_rgb(renkli_bgr)


def yuklenen_dosyayi_oku(baytlar: bytes) -> np.ndarray:
    """Yüklenen fotoğrafı iPhone EXIF döndürmesini düzelterek OpenCV BGR/BGRA matrisine çevirir."""
    try:
        pil_img = Image.open(io.BytesIO(baytlar))
        pil_img = ImageOps.exif_transpose(pil_img)  # Telefon çekimlerinin yan dönmesini engeller
        if pil_img.mode == "RGBA":
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGBA2BGRA)
        if pil_img.mode == "L":
            return np.array(pil_img)
        return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    except Exception:
        tampon = np.frombuffer(baytlar, dtype=np.uint8)
        goruntu = cv2.imdecode(tampon, cv2.IMREAD_UNCHANGED)
        if goruntu is None:
            raise ValueError("Görüntü okunamadı. Lütfen geçerli bir PNG/JPG/BMP dosyası yükleyin.")
        return goruntu


def histogram_grafigi_ciz(hist_ham: np.ndarray, hist_kontrast: np.ndarray) -> plt.Figure:
    """Ham ve kontrast germe sonrası yoğunluk histogramlarını çizer."""
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.plot(hist_ham, label="Ham L* Kanalı", color="#64748B", linewidth=1.4)
    ax.plot(hist_kontrast, label="Kontrast Germe Sonrası", color="#2563EB", linewidth=1.6)
    ax.set_title("Yoğunluk Histogramı (cv2.calcHist)")
    ax.set_xlabel("Piksel Yoğunluğu (0–255)")
    ax.set_ylabel("Piksel Sayısı")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def katki_grafigi_ciz(faktor_katkilari: dict[str, float]) -> plt.Figure:
    """Tereddüt skoruna katkı sağlayan 4 alt faktörü yatay çubuk grafikle gösterir."""
    isimler = list(faktor_katkilari.keys())
    degerler = list(faktor_katkilari.values())

    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.barh(isimler, degerler, color=["#3B82F6", "#F97316", "#EF4444", "#8B5CF6"])
    ax.set_xlabel("Toplam Skora Katkı (Puan)")
    ax.set_title("0–100 Tereddüt Skoru Faktör Katkıları")
    ax.set_xlim(0, max(35.0, max(degerler) + 5.0))
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def goruntu_yakinlastir(
    goruntu_rgb: np.ndarray,
    yakinlastirma: float,
    yatay_yuzde: int,
    dikey_yuzde: int,
) -> np.ndarray:
    """Görüntünün seçilen odak bölgesini NumPy dilimleme ve cv2.resize ile yakınlaştırır."""
    if yakinlastirma <= 1.01:
        return goruntu_rgb

    yukseklik, genislik = goruntu_rgb.shape[:2]
    pencere_g = max(32, int(round(genislik / yakinlastirma)))
    pencere_y = max(32, int(round(yukseklik / yakinlastirma)))

    x0 = int(round((genislik - pencere_g) * (yatay_yuzde / 100.0)))
    y0 = int(round((yukseklik - pencere_y) * (dikey_yuzde / 100.0)))
    x0 = max(0, min(x0, genislik - pencere_g))
    y0 = max(0, min(y0, yukseklik - pencere_y))

    kirpilmis = goruntu_rgb[y0 : y0 + pencere_y, x0 : x0 + pencere_g]
    return cv2.resize(kirpilmis, (genislik, yukseklik), interpolation=cv2.INTER_LINEAR)


# ==============================================================================
# 2. MODERN UYGULAMA STİLİ (AÇIK & KOYU TEMA + MOBİL UYUMLU)
# ==============================================================================

def uygulama_stili_uygula() -> None:
    """Koyu/açık tema, iPhone ekranı ve tarayıcı yakınlaştırması için temiz uygulama CSS'i ekler."""
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1120px !important;
            padding-top: 3.2rem !important;
            padding-bottom: 2.5rem !important;
        }
        /* Üst uygulama marka şeridi */
        .app-hero {
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.14), rgba(16, 185, 129, 0.08));
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 16px;
            padding: 16px 20px;
            margin-bottom: 14px;
        }
        .app-hero-title {
            font-size: clamp(1.25rem, 2.4vw, 1.75rem);
            font-weight: 800;
            letter-spacing: -0.3px;
            margin: 0 0 4px 0;
        }
        .app-hero-sub {
            font-size: 0.88rem;
            opacity: 0.80;
            margin: 0 0 10px 0;
        }
        .app-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
        }
        .app-badge {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 600;
            padding: 3px 9px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.16);
            border: 1px solid rgba(148, 163, 184, 0.25);
        }
        /* 3 adımlı ilerleme çubuğu */
        .stepper-bar {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 8px;
            margin: 6px 0 14px 0;
        }
        .step-pill {
            border-radius: 12px;
            padding: 9px 12px;
            border: 1px solid rgba(148, 163, 184, 0.24);
            background: rgba(148, 163, 184, 0.07);
            font-size: 0.82rem;
            line-height: 1.3;
        }
        .step-pill.done {
            border-color: rgba(22, 163, 74, 0.45);
            background: rgba(22, 163, 74, 0.10);
        }
        .step-pill.active {
            border-color: rgba(37, 99, 235, 0.50);
            background: rgba(37, 99, 235, 0.10);
        }
        .step-num {
            font-weight: 800;
            font-size: 0.78rem;
            opacity: 0.75;
            text-transform: uppercase;
            letter-spacing: 0.3px;
        }
        .step-val {
            font-weight: 700;
            font-size: 0.88rem;
            margin-top: 2px;
        }
        /* Sonuç ilerleme çubuğu */
        .score-bar-track {
            width: 100%;
            height: 10px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.22);
            overflow: hidden;
            margin-top: 10px;
        }
        .score-bar-fill {
            height: 100%;
            border-radius: 999px;
        }
        /* Görsel ve grafikler pencere/zoom değişiminde esnek ölçeklenir */
        [data-testid="stImage"],
        [data-testid="stImageContainer"],
        [data-testid="stImageContainer"] > div,
        [data-testid="stImage"] img,
        [data-testid="stPyplot"],
        [data-testid="stPyplot"] img {
            width: 100% !important;
            max-width: 100% !important;
            height: auto !important;
            border-radius: 10px;
        }
        /* Tam ekran önizlemesinde en-boy oranını koru */
        [data-testid="StyledFullScreenFrame"] [data-testid="stImage"],
        [data-testid="StyledFullScreenFrame"] [data-testid="stImageContainer"],
        [data-testid="StyledFullScreenFrame"] [data-testid="stImageContainer"] > div,
        [data-testid="StyledFullScreenFrame"] img,
        [role="dialog"] [data-testid="stImage"],
        [role="dialog"] [data-testid="stImageContainer"],
        [role="dialog"] [data-testid="stImageContainer"] > div,
        [role="dialog"] img {
            width: auto !important;
            max-width: 95vw !important;
            max-height: 85vh !important;
            height: auto !important;
            object-fit: contain !important;
            margin: 0 auto !important;
        }
        /* Yakınlaştırmada ve mobilde sütunlar kesilmeden alt satıra sarılır */
        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 0.75rem !important;
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {
            flex: 1 1 150px !important;
            min-width: 142px !important;
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stImage"]) > [data-testid="stColumn"] {
            flex: 1 1 255px !important;
            min-width: 235px !important;
        }
        [data-testid="stMetric"] {
            background-color: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 10px 12px;
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p,
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"],
        [data-testid="stMetricDelta"] div,
        [data-testid="stMetricDelta"] span {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            word-break: break-word !important;
            height: auto !important;
            max-width: 100% !important;
        }
        [data-testid="stMetricValue"] {
            font-size: clamp(1.15rem, 1.9vw, 1.6rem) !important;
            line-height: 1.2 !important;
        }
        [data-baseweb="tab-list"],
        [data-baseweb="tab-list"] > div {
            flex-wrap: wrap !important;
            gap: 4px 10px !important;
            overflow: visible !important;
        }
        [data-baseweb="tab"] {
            white-space: normal !important;
            height: auto !important;
            padding: 6px 4px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _oturum_durumu_hazirla() -> None:
    """Sayfa yenilendiğinde eklenen referans/test imzalarını hafızada tutar; eski sürüm verilerini temizler."""
    if st.session_state.get("profil_surum") != PROFIL_SURUM:
        st.session_state["ref_imzalar"] = []
        st.session_state["test_imza"] = None
        st.session_state["son_karsilastirma"] = None
        st.session_state["profil_surum"] = PROFIL_SURUM
    st.session_state.setdefault("ref_imzalar", [])
    st.session_state.setdefault("ref_sayac", 0)
    st.session_state.setdefault("test_imza", None)
    st.session_state.setdefault("test_sayac", 0)
    st.session_state.setdefault("son_karsilastirma", None)


# ==============================================================================
# 3. EKRAN 1 — MODERN İMZA DOĞRULAMA (ANA UYGULAMA)
# ==============================================================================

def dogrulama_ekrani_goster() -> None:
    """3 adımlı, telefon ve sunum odaklı modern imza doğrulama ekranını sunar."""
    _oturum_durumu_hazirla()

    ref_sayisi = len(st.session_state["ref_imzalar"])
    test_var = st.session_state["test_imza"] is not None
    sonuc_var = st.session_state["son_karsilastirma"] is not None and ref_sayisi >= 1 and test_var

    # 3 Adımlı Canlı İlerleme Şeridi
    s1_cls = "done" if ref_sayisi >= 1 else "active"
    s2_cls = "done" if test_var else ("active" if ref_sayisi >= 1 else "")
    s3_cls = "done" if sonuc_var else ("active" if (ref_sayisi >= 1 and test_var) else "")

    s1_txt = f"✓ {ref_sayisi} imza hazır" if ref_sayisi >= 1 else "Bekliyor"
    s2_txt = "✓ Test yüklendi" if test_var else "Bekliyor"
    s3_txt = f"✓ %{st.session_state['son_karsilastirma']['uyum_yuzdesi']:.0f} uyum" if sonuc_var else (
        "Sonuçlandırmaya hazır" if (ref_sayisi >= 1 and test_var) else "Bekliyor"
    )

    st.markdown(
        f"""
        <div class="stepper-bar">
            <div class="step-pill {s1_cls}">
                <div class="step-num">1 · Referans</div>
                <div class="step-val">{s1_txt}</div>
            </div>
            <div class="step-pill {s2_cls}">
                <div class="step-num">2 · Test İmzası</div>
                <div class="step-val">{s2_txt}</div>
            </div>
            <div class="step-pill {s3_cls}">
                <div class="step-num">3 · Karar</div>
                <div class="step-val">{s3_txt}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Üst kompakt araç çubuğu (iOS tarzı anahtar + Hızlı Demo açılır menüsü)
    arac_sol, arac_sag = st.columns([2.2, 1.0])
    with arac_sol:
        oto_kagit = st.toggle(
            "✂️ Masa / kitap üstü çekimlerde beyaz kağıdı otomatik ayıkla",
            value=True,
            key="ana_oto_kagit",
        )
    with arac_sag:
        with st.popover("🧪 Hızlı Demo", width="stretch"):
            st.caption("Kamerasız hızlı test için hazır örnekler:")
            if st.button("✅ Örnek 1: Aynı Kişi (Uyuşuyor)", width="stretch"):
                r1, _ = akici_imza_uret(duzensiz_aydinlatma=False, tohum=10)
                r2, _ = akici_imza_uret(duzensiz_aydinlatma=True, tohum=11)
                r3, _ = akici_imza_uret(duzensiz_aydinlatma=False, tohum=12)
                ts, _ = akici_imza_uret(duzensiz_aydinlatma=True, tohum=13)
                ts_mob = mobil_kamera_benzetimi(cv2.resize(ts, (740, 265)), egim_derece=1.2)
                st.session_state["ref_imzalar"] = [
                    {"ad": "Demo_Ref_1.png", "profil": imza_profili_cikar(r1, otomatik_kagit_kirp=False)},
                    {"ad": "Demo_Ref_2.png", "profil": imza_profili_cikar(r2, otomatik_kagit_kirp=False)},
                    {"ad": "Demo_Ref_3.png", "profil": imza_profili_cikar(r3, otomatik_kagit_kirp=False)},
                ]
                st.session_state["test_imza"] = {
                    "ad": "Demo_Ayni_Kisi_Mobil.png",
                    "profil": imza_profili_cikar(ts_mob, otomatik_kagit_kirp=False),
                }
                st.session_state["son_karsilastirma"] = None
                st.rerun()

            if st.button("⚠️ Örnek 2: Tereddütlü Taklit (Riskli)", width="stretch"):
                r1, _ = akici_imza_uret(duzensiz_aydinlatma=False, tohum=10)
                r2, _ = akici_imza_uret(duzensiz_aydinlatma=True, tohum=11)
                r3, _ = akici_imza_uret(duzensiz_aydinlatma=False, tohum=12)
                tf, _ = tereddutlu_imza_uret(duzensiz_aydinlatma=True, tohum=25)
                tf_mob = mobil_kamera_benzetimi(tf, egim_derece=-1.2)
                st.session_state["ref_imzalar"] = [
                    {"ad": "Demo_Ref_1.png", "profil": imza_profili_cikar(r1, otomatik_kagit_kirp=False)},
                    {"ad": "Demo_Ref_2.png", "profil": imza_profili_cikar(r2, otomatik_kagit_kirp=False)},
                    {"ad": "Demo_Ref_3.png", "profil": imza_profili_cikar(r3, otomatik_kagit_kirp=False)},
                ]
                st.session_state["test_imza"] = {
                    "ad": "Demo_Taklit_Mobil.png",
                    "profil": imza_profili_cikar(tf_mob, otomatik_kagit_kirp=False),
                }
                st.session_state["son_karsilastirma"] = None
                st.rerun()

    # --- KART 1: REFERANS (GERÇEK) İMZALAR ---
    with st.container(border=True):
        st.markdown("#### 1 · Gerçek (Referans) İmzalar")
        st.caption(
            "Kendi imzanızdan **2–3 farklı fotoğraf** eklemeniz önerilir — böylece sistem elinizin doğal sapmasını öğrenir."
        )
        ref_dosyalar = st.file_uploader(
            "📷 Referans fotoğraf çekin veya galeriden seçin",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            accept_multiple_files=True,
            key=f"ref_uploader_{st.session_state['ref_sayac']}",
        )

        if ref_dosyalar:
            eklenen = 0
            with st.spinner("Referans imza işleniyor..."):
                for dosya in ref_dosyalar:
                    try:
                        bgr = yuklenen_dosyayi_oku(dosya.getvalue())
                        profil = imza_profili_cikar(bgr, otomatik_kagit_kirp=oto_kagit)
                        st.session_state["ref_imzalar"].append({"ad": dosya.name, "profil": profil})
                        eklenen += 1
                    except ValueError as hata:
                        st.error(f"{dosya.name}: {hata}")
            if eklenen > 0:
                st.session_state["ref_sayac"] += 1
                st.session_state["son_karsilastirma"] = None
                st.rerun()

        ref_listesi = st.session_state["ref_imzalar"]
        if ref_listesi:
            sutun_sayisi = min(len(ref_listesi), 4)
            kart_sutunlari = st.columns(sutun_sayisi)
            silinecek_idx = None
            for idx, oge in enumerate(ref_listesi):
                sutun = kart_sutunlari[idx % sutun_sayisi]
                p = oge["profil"]
                kirp_not = " · ✂️" if p.get("kagit_kirpildi") else ""
                sutun.image(
                    bgr_to_rgb(p["analiz"]["on_isleme"]["bgr"]),
                    caption=f"Referans #{idx + 1} · Tereddüt: {p['tereddut_skoru']:.0f}/100{kirp_not}",
                    width="stretch",
                )
                if sutun.button(f"✕ Sil #{idx + 1}", key=f"sil_ref_{idx}", width="stretch"):
                    silinecek_idx = idx

            if silinecek_idx is not None:
                st.session_state["ref_imzalar"].pop(silinecek_idx)
                st.session_state["ref_sayac"] += 1
                st.session_state["son_karsilastirma"] = None
                st.rerun()

            if st.button("🗑️ Tüm Referansları Temizle"):
                st.session_state["ref_imzalar"] = []
                st.session_state["ref_sayac"] += 1
                st.session_state["son_karsilastirma"] = None
                st.rerun()

    # --- KART 2: KONTROL EDİLECEK (TEST) İMZA ---
    with st.container(border=True):
        st.markdown("#### 2 · Kontrol Edilecek (Test) İmza")
        st.caption("Kendi yeni imzanızı ya da başka birinin taklit denemesini çekip ekleyin.")
        test_dosya = st.file_uploader(
            "📷 Test imzasını çekin veya seçin",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            accept_multiple_files=False,
            key=f"test_uploader_{st.session_state['test_sayac']}",
        )

        if test_dosya is not None:
            try:
                with st.spinner("Test imzası işleniyor..."):
                    test_bgr = yuklenen_dosyayi_oku(test_dosya.getvalue())
                    test_profil = imza_profili_cikar(test_bgr, otomatik_kagit_kirp=oto_kagit)
                st.session_state["test_imza"] = {"ad": test_dosya.name, "profil": test_profil}
                st.session_state["test_sayac"] += 1
                st.session_state["son_karsilastirma"] = None
                st.rerun()
            except ValueError as hata:
                st.error(str(hata))

        test_oge = st.session_state["test_imza"]
        if test_oge is not None:
            tp = test_oge["profil"]
            t_kirp = " · ✂️ Kağıt ayıklandı" if tp.get("kagit_kirpildi") else ""
            t_sol, t_sag = st.columns([1.4, 1.0])
            t_sol.image(
                bgr_to_rgb(tp["analiz"]["on_isleme"]["bgr"]),
                caption=f"Test İmzası · Tereddüt: {tp['tereddut_skoru']:.0f}/100{t_kirp}",
                width="stretch",
            )
            with t_sag:
                st.success("Test imzası hazır. Aşağıdaki butona basarak sonucu görebilirsiniz.")
                if st.button("🔄 Test İmzasını Temizle", width="stretch"):
                    st.session_state["test_imza"] = None
                    st.session_state["test_sayac"] += 1
                    st.session_state["son_karsilastirma"] = None
                    st.rerun()

    # --- KART 3: SONUÇLANDIR BUTONU ---
    hazir = len(st.session_state["ref_imzalar"]) >= 1 and st.session_state["test_imza"] is not None
    if st.button(
        "🛡️ İmzaları Karşılaştır ve Sonuçlandır",
        type="primary",
        disabled=not hazir,
        width="stretch",
    ):
        ref_profilleri = [oge["profil"] for oge in st.session_state["ref_imzalar"]]
        test_profili = st.session_state["test_imza"]["profil"]
        st.session_state["son_karsilastirma"] = imzalari_karsilastir(ref_profilleri, test_profili)
        st.rerun()

    if not hazir:
        st.caption("Karşılaştırma için en az 1 referans imza ve 1 test imzası ekleyin.")

    # --- SONUÇ PANELİ ---
    karsilastirma = st.session_state.get("son_karsilastirma")
    if karsilastirma is not None and hazir:
        simge = {"uyusuyor": "✅", "riskli": "⚠️", "uyusmuyor": "❌"}.get(karsilastirma["karar_kodu"], "ℹ️")
        renk = karsilastirma["karar_rengi"]
        oran = karsilastirma["uyum_yuzdesi"]

        with st.container(border=True):
            st.markdown(
                f"""
                <div style="padding:14px 16px; border-radius:12px; border-left:6px solid {renk};
                            background-color:rgba(148, 163, 184, 0.08); margin-bottom:14px;">
                    <div style="font-size:0.86rem; opacity:0.80;">
                        {karsilastirma['ref_sayisi']} Referans İmza · Klasik Görüntü İşleme Kararı ({PROFIL_SURUM})
                    </div>
                    <div style="font-size:1.42rem; font-weight:800; color:{renk}; margin:4px 0;">
                        {simge} {karsilastirma['karar_etiketi']}
                    </div>
                    <div style="font-size:1.02rem; font-weight:600;">
                        Genel Uyum: <strong>%{oran:.1f}</strong>
                        &nbsp;·&nbsp;
                        Test Tereddüt Skoru: <strong>{karsilastirma['test_tereddut']:.1f} / 100</strong>
                    </div>
                    <div class="score-bar-track">
                        <div class="score-bar-fill" style="width:{min(max(oran, 2.0), 100.0):.1f}%; background:{renk};"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            yapi_baski_ort = 0.55 * karsilastirma["yapisal_uyum"] + 0.45 * karsilastirma["baski_uyumu"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Genel Uyum", f"%{oran:.1f}", f"{karsilastirma['ref_sayisi']} referans")
            m2.metric(
                "Şekil & Halka",
                f"%{karsilastirma['sekil_uyumu']:.1f}",
                f"Halka %{karsilastirma.get('halka_uyumu', 0.0):.0f}",
            )
            m3.metric(
                "Basış & Yapı",
                f"%{yapi_baski_ort:.1f}",
                f"B:%{karsilastirma.get('basis_uyumu', karsilastirma['baski_uyumu']):.0f} · Y:%{karsilastirma['yapisal_uyum']:.0f}",
            )
            m4.metric(
                "Akıcılık Uyumu",
                f"%{karsilastirma['akicilik_uyumu']:.1f}",
                f"Tereddüt {karsilastirma['ref_tereddut_ort']:.0f} → {karsilastirma['test_tereddut']:.0f}",
            )

            st.markdown("##### Değerlendirme Özeti")
            for madde in karsilastirma["aciklamalar"]:
                st.markdown(f"- {madde}")

            ref_ilk = st.session_state["ref_imzalar"][0]["profil"]
            test_p = st.session_state["test_imza"]["profil"]
            ref_isi_rgb = bgr_to_rgb(ref_ilk["analiz"]["skorlama"]["bindirme_bgr"])
            test_isi_rgb = bgr_to_rgb(test_p["analiz"]["skorlama"]["bindirme_bgr"])

            st.markdown("##### Basınç ve Tereddüt Isı Haritası Karşılaştırması")
            h1, h2 = st.columns(2)
            h1.image(
                ref_isi_rgb,
                caption=f"Referans #1 Isı Haritası (Tereddüt: {ref_ilk['tereddut_skoru']:.1f}/100)",
                width="stretch",
            )
            h2.image(
                test_isi_rgb,
                caption=f"Test İmzası Isı Haritası (Tereddüt: {test_p['tereddut_skoru']:.1f}/100)",
                width="stretch",
            )

            with st.expander("🔬 Ayrıntılı Teknik Veriler (Tablo, 1-px İskelet & Yakınlaştırma)", expanded=False):
                if karsilastirma["karsilastirma_tablosu"]:
                    st.table(karsilastirma["karsilastirma_tablosu"])

                i1, i2 = st.columns(2)
                i1.image(
                    ref_ilk["analiz"]["morfoloji"]["iskelet_maskesi"],
                    caption=f"Referans #1 — 1-px İskelet (Kopukluk: %{ref_ilk['analiz']['morfoloji']['kopukluk_yuzde']:.2f})",
                    clamp=True,
                    width="stretch",
                )
                i2.image(
                    test_p["analiz"]["morfoloji"]["iskelet_maskesi"],
                    caption=f"Test İmzası — 1-px İskelet (Kopukluk: %{test_p['analiz']['morfoloji']['kopukluk_yuzde']:.2f})",
                    clamp=True,
                    width="stretch",
                )

                z1, z2, z3 = st.columns(3)
                z_oran = z1.slider("Test Isı Haritası Büyütme", 1.0, 4.0, 2.0, step=0.25, key="ana_zoom_oran")
                z_x = z2.slider("Yatay Konum (%)", 0, 100, 50, step=5, key="ana_zoom_x")
                z_y = z3.slider("Dikey Konum (%)", 0, 100, 50, step=5, key="ana_zoom_y")
                st.image(
                    goruntu_yakinlastir(test_isi_rgb, z_oran, z_x, z_y),
                    caption=f"Yakınlaştırılmış Test Isı Haritası ({z_oran:.2f}×)",
                    width="stretch",
                )


# ==============================================================================
# 4. EKRAN 2 — TEKNİK ANALİZ & DERS AŞAMALARI (H1–H4)
# ==============================================================================

def teknik_analiz_ekrani_goster() -> None:
    """Tekli imza üzerinde tüm Ders 2–11 aşamalarını ve parametre etkilerini gösterir."""
    with st.expander("⚙️ Girdi Seçimi ve Klasik Yöntem Parametreleri (Ders 4–11)", expanded=True):
        ayar_sol, ayar_sag = st.columns(2)
        girdi_bgr = None
        ref_arka_plan = None

        with ayar_sol:
            kaynak = st.radio(
                "Girdi kaynağı:",
                options=["Örnek Sentetik İmza (Demo)", "Dosyadan İmza Yükle"],
                index=0,
                horizontal=True,
                key="tek_kaynak",
            )
            if kaynak == "Örnek Sentetik İmza (Demo)":
                senaryo = st.selectbox(
                    "Sentetik test senaryosu:",
                    options=[
                        "Tereddütlü (Gölgeli + Gürültü)",
                        "Tereddütlü (Temiz)",
                        "Akıcı (Gölgeli + Gürültü — H1)",
                        "Akıcı (Temiz)",
                    ],
                    index=0,
                    key="tek_senaryo",
                )
                if senaryo == "Akıcı (Temiz)":
                    girdi_bgr, gercek_fg = akici_imza_uret(duzensiz_aydinlatma=False)
                elif senaryo == "Akıcı (Gölgeli + Gürültü — H1)":
                    girdi_bgr, gercek_fg = akici_imza_uret(duzensiz_aydinlatma=True)
                elif senaryo == "Tereddütlü (Temiz)":
                    girdi_bgr, gercek_fg = tereddutlu_imza_uret(duzensiz_aydinlatma=False)
                else:
                    girdi_bgr, gercek_fg = tereddutlu_imza_uret(duzensiz_aydinlatma=True)
                ref_arka_plan = gercek_fg == 0
            else:
                yuklenen = st.file_uploader(
                    "İmza resmi seçin",
                    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                    key="tek_yuklenen",
                )
                if yuklenen is not None:
                    try:
                        girdi_bgr = yuklenen_dosyayi_oku(yuklenen.getvalue())
                    except ValueError as hata:
                        st.error(str(hata))
                        return

            mobil_efekt = st.toggle(
                "Mobil Kamera Benzetimi Ekle (Sıcak Işık + Eğim)",
                value=False,
                key="tek_mobil",
            )
            if girdi_bgr is not None and mobil_efekt:
                girdi_bgr = mobil_kamera_benzetimi(girdi_bgr, egim_derece=1.2)
                ref_arka_plan = None

        with ayar_sag:
            p1, p2 = st.columns(2)
            blok_boyutu = p1.slider("Adaptif Blok (Ders 10)", 15, 95, 51, step=2, key="tek_blok")
            c_sabiti = p2.slider("Adaptif C Sabiti (Ders 10)", 3.0, 25.0, 13.0, step=0.5, key="tek_c")

            p3, p4 = st.columns(2)
            inceltme_yontemi = p3.selectbox("İskelet (Ders 11)", ["thin", "skeletonize"], index=0, key="tek_inc")
            renk_haritasi = p4.selectbox("Isı Rengi (Ders 4)", ["JET", "HOT"], index=0, key="tek_cmap")

            p5, p6 = st.columns(2)
            opaklik = p5.slider("Isı Opaklığı", 0.30, 1.00, 0.80, step=0.05, key="tek_opak")
            histogram_esitle = p6.toggle("Histogram Eşitle (Ders 6)", value=False, key="tek_heq")

    if girdi_bgr is None:
        st.info("Analiz için yukarıdan bir demo senaryosu seçin veya imza fotoğrafı yükleyin.")
        return

    sonuc = imza_analiz_et(
        goruntu_bgr=girdi_bgr,
        blok_boyutu=blok_boyutu,
        c_sabiti=c_sabiti,
        inceltme_yontemi=inceltme_yontemi,
        histogram_esitle=histogram_esitle,
        renk_haritasi_turu=renk_haritasi,
        opaklik=opaklik,
        referans_arka_plan=ref_arka_plan,
    )

    on = sonuc["on_isleme"]
    esik = sonuc["esikleme"]
    morf = sonuc["morfoloji"]
    ozn = sonuc["oznitelikler"]
    skor = sonuc["skorlama"]
    sure = sonuc["sureler"]
    hedef = sonuc["hedefler"]

    sinif_etiket = "Tereddütlü İmza" if skor["tereddut_skoru"] >= 35.0 else "Akıcı İmza"

    st.markdown(
        f"""
        <div style="padding:14px 18px; border-radius:12px; border-left:6px solid {skor['seviye_rengi']};
                    background-color:rgba(148,163,184,0.08); margin-bottom:14px;">
            <div style="font-size:0.88rem; opacity:0.82;">Sınıflandırma Kararı: <strong>{sinif_etiket}</strong> (Eşik: 35.0)</div>
            <div style="font-size:1.35rem; font-weight:800; color:{skor['seviye_rengi']};">
                Tereddüt Skoru: {skor['tereddut_skoru']:.1f} / 100 — {skor['seviye_etiketi']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Tereddüt Skoru (H3)", f"{skor['tereddut_skoru']:.1f} / 100", f"{ozn['blob_sayisi']} duraksama")
    k2.metric(
        "Ön İşleme (H1)",
        f"{sure['on_isleme_ms']:.1f} ms",
        "H1 < 150 ms OK" if hedef["h1_on_isleme_uygun"] else "Hedef aşıldı",
    )
    k3.metric(
        "Toplam Süre (H3)",
        f"{sure['toplam_ms']:.1f} ms",
        f"{sure['toplam_sn']:.3f} sn (< 1 sn)",
    )
    k4.metric(
        "Arka Plan FP Azalma",
        f"%{esik['fp_azalma_yuzde']:.1f}",
        f"Otsu %{esik['otsu_arka_plan_fp']*100:.1f} → %{esik['adaptif_arka_plan_fp']*100:.1f}",
    )
    k5.metric(
        "İskelet Kopukluk",
        f"%{morf['kopukluk_yuzde']:.2f}",
        f"1px uyum %{morf['bir_piksel_uyum_yuzde']:.1f}",
    )

    girdi_rgb = bgr_to_rgb(on["bgr"])
    bindirme_rgb = bgr_to_rgb(skor["bindirme_bgr"])

    with st.container(border=True):
        st.markdown("#### Mürekkep Kalınlığı ve Basınç/Tereddüt Isı Haritası")
        sol, sag = st.columns(2)
        sol.image(girdi_rgb, caption="Girdi İmza Görüntüsü", width="stretch")
        sag.image(
            bindirme_rgb,
            caption=f"Isı Haritası Bindirmesi ({renk_haritasi}) + D1..Dn Duraksama Noktaları",
            width="stretch",
        )

        with st.expander("🔍 İmza ve Isı Haritasını Yakınlaştır (Büyüt / Küçült İnceleme Aracı)", expanded=False):
            zk1, zk2, zk3 = st.columns(3)
            yakinlastirma = zk1.slider("Büyütme Oranı", 1.0, 4.0, 2.0, step=0.25, key="tek_zoom_oran")
            yatay_odak = zk2.slider("Yatay Konum (%)", 0, 100, 50, step=5, key="tek_zoom_x")
            dikey_odak = zk3.slider("Dikey Konum (%)", 0, 100, 50, step=5, key="tek_zoom_y")

            zs1, zs2 = st.columns(2)
            zs1.image(
                goruntu_yakinlastir(girdi_rgb, yakinlastirma, yatay_odak, dikey_odak),
                caption=f"Yakınlaştırılmış Girdi ({yakinlastirma:.2f}×)",
                width="stretch",
            )
            zs2.image(
                goruntu_yakinlastir(bindirme_rgb, yakinlastirma, yatay_odak, dikey_odak),
                caption=f"Yakınlaştırılmış Isı Haritası ({yakinlastirma:.2f}×)",
                width="stretch",
            )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Ön İşleme & Histogram",
            "2. Otsu vs. Adaptif",
            "3. Morfoloji & İskelet",
            "4. Gradyan & Metrikler",
        ]
    )

    with tab1:
        c1, c2, c3 = st.columns(3)
        c1.image(on["gri"], caption="Gri Ton (Ders 2)", clamp=True, width="stretch")
        c2.image(on["l_ham"], caption="CIELAB L* Kanalı (Ders 4)", clamp=True, width="stretch")
        c3.image(on["l_gerilmis"], caption="Doğrusal Kontrast Germe (Ders 5)", clamp=True, width="stretch")

        c4, c5, c6 = st.columns(3)
        c4.image(on["gurultusuz_l"], caption="Medyan + Gauss Filtre (Ders 8)", clamp=True, width="stretch")
        c5.image(on["negatif_l"], caption="Görüntü Negatifi: 255 - L* (Ders 5)", clamp=True, width="stretch")
        c6.image(
            harita_renklendir(on["murekkep_koyulugu"], cv2.COLORMAP_HOT),
            caption="Black-Hat Mürekkep Koyuluğu (Ders 11)",
            width="stretch",
        )

        hist_fig = histogram_grafigi_ciz(on["hist_ham"], on["hist_kontrast"])
        st.pyplot(hist_fig)
        plt.close(hist_fig)

    with tab2:
        t1, t2 = st.columns(2)
        t1.image(
            esik["otsu_maske"],
            caption=f"Global Otsu (T={esik['otsu_esik_degeri']:.1f}) | Arka Plan FP: %{esik['otsu_arka_plan_fp']*100:.2f}",
            clamp=True,
            width="stretch",
        )
        t2.image(
            esik["adaptif_maske"],
            caption=f"Adaptif Gauss (blok={esik['blok_boyutu']}, C={esik['c_sabiti']:.1f}) | Arka Plan FP: %{esik['adaptif_arka_plan_fp']*100:.2f}",
            clamp=True,
            width="stretch",
        )
        st.info(
            f"Global Otsu'ya göre arka plan yanlış pozitif piksel azalması: **%{esik['fp_azalma_yuzde']:.2f}**"
        )

    with tab3:
        m1, m2 = st.columns(2)
        m1.image(morf["temiz_maske"], caption="Açma + Kapama + Delik Doldurma (Ders 11)", clamp=True, width="stretch")
        m2.image(morf["sinir_maskesi"], caption="Sınır Çıkarımı: A - (A erode B) (Ders 11)", clamp=True, width="stretch")

        m3, m4 = st.columns(2)
        m3.image(
            morf["iskelet_maskesi"],
            caption=f"1-px İskelet ({inceltme_yontemi}) | Kopukluk: %{morf['kopukluk_yuzde']:.2f}",
            clamp=True,
            width="stretch",
        )
        m4.image(
            harita_renklendir(morf["uzaklik_haritasi"], cv2.COLORMAP_JET),
            caption="Öklid Uzaklık Dönüşümü (EDT Yarıçap Haritası)",
            width="stretch",
        )

    with tab4:
        g1, g2 = st.columns(2)
        g1.image(
            harita_renklendir(ozn["sobel_haritasi"], cv2.COLORMAP_HOT),
            caption=f"Sobel Gradyan Büyüklüğü (Ders 9) | Ort: {ozn['sobel_buyukluk_ort']:.1f}",
            width="stretch",
        )
        g2.image(
            ozn["canny_haritasi"],
            caption=f"Canny Kenar Haritası (Ders 9) | Oran: {ozn['canny_iskelet_orani']:.2f}",
            clamp=True,
            width="stretch",
        )

        s_sol, s_sag = st.columns([1.2, 1.0])
        with s_sol:
            katki_fig = katki_grafigi_ciz(skor["faktor_katkilari"])
            st.pyplot(katki_fig)
            plt.close(katki_fig)
        with s_sag:
            st.markdown("**Açıklanabilir Değerlendirme:**")
            for madde in skor["aciklamalar"]:
                st.markdown(f"- {madde}")
            st.image(bgr_to_rgb(skor["salt_isi_bgr"]), caption=f"Salt Isı Haritası ({renk_haritasi})", width="stretch")

        st.markdown("#### Nicel Öznitelik ve Süre Tablosu")
        tablo_verisi = [
            {"Metrik": "Ortalama Çizgi Kalınlığı", "Değer": f"{ozn['kalinlik_ortalama']:.2f} px"},
            {"Metrik": "Çizgi Kalınlığı Varyansı", "Değer": f"{ozn['kalinlik_varyans']:.3f} px²"},
            {"Metrik": "Kalınlık Değişim Katsayısı (CV)", "Değer": f"{ozn['kalinlik_cv']:.3f}"},
            {"Metrik": "Ortalama Mürekkep Yoğunluğu", "Değer": f"{ozn['murekkep_yogunluk_ort']:.3f}"},
            {"Metrik": "Tespit Edilen Duraksama (Blob)", "Değer": f"{ozn['blob_sayisi']} adet ({ozn['bin_px_basina_blob']:.2f} / 1000 px)"},
            {"Metrik": "Sobel Yön Salınımı (radyan)", "Değer": f"{ozn['sobel_yon_salinimi']:.4f}"},
            {"Metrik": "Sınır Pürüzlülüğü", "Değer": f"{ozn['sinir_puruzlulugu']:.4f}"},
            {"Metrik": "Kenar Titreme İndeksi", "Değer": f"{ozn['kenar_titreme_indeksi']:.3f}"},
            {"Metrik": "Ön İşleme / Eşikleme / Morfoloji", "Değer": f"{sure['on_isleme_ms']:.1f} / {sure['esikleme_ms']:.1f} / {sure['morfoloji_ms']:.1f} ms"},
            {"Metrik": "Öznitelik / Puanlama / Toplam", "Değer": f"{sure['oznitelik_ms']:.1f} / {sure['skorlama_ms']:.1f} / {sure['toplam_ms']:.1f} ms"},
        ]
        st.table(tablo_verisi)

        if ozn["duraksama_noktalari"]:
            st.markdown("#### Tespit Edilen Duraksama Noktaları")
            st.table(ozn["duraksama_noktalari"])


# ==============================================================================
# 5. EKRAN 3 — DENEYSEL SONUÇLAR (CEDAR + CANLI 80 ÖRNEKLİ H3 TESTİ)
# ==============================================================================

def deneysel_sonuclar_ekrani_goster() -> None:
    """Gerçek CEDAR veri kümesi sonuçlarını ve 80 örnekli canlı H3 sınıflandırma testini sunar."""
    with st.container(border=True):
        st.markdown("#### 1 · Açık Kaynaklı CEDAR Veri Kümesi Doğrulaması (55 Yazar · 2.200 İmza)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ort. Ön İşleme (H1)", "4.76 ms", "Hedef < 150 ms")
        c2.metric("Ort. Toplam Süre (H3)", "75.77 ms", "Hedef < 1000 ms")
        c3.metric("İskelet Kopukluk (H2)", "%0.0019", "1-px uyum %100.0")
        c4.metric("Klasik Doğrulama", "%85.5", "Farklı kişi reddi %95.0")

        st.table(
            [
                {"Ölçüt": "Değerlendirilen Veri Kümesi", "Sonuç": "55 Yazar (440 referans, 880 orijinal + 880 sahte = 2.200 gerçek PNG)"},
                {"Ölçüt": "H1 / H3 Ortalama Süre", "Sonuç": "4.76 ms ön işleme | 75.77 ms toplam analiz"},
                {"Ölçüt": "H2 İskelet Kalitesi", "Sonuç": "%100.00 1-px uyum | %0.0019 kopukluk (< %2)"},
                {"Ölçüt": "Yazar-Bağımlı Doğrulama (55 Yazar)", "Sonuç": "Doğruluk %84.72 | F1 %84.57 (ORG z=0.827 vs FORG z=1.898)"},
                {"Ölçüt": "Bölgesel Sobel + Zarf Karşılaştırma (3 Ref)", "Sonuç": "Gerçek ort. %81.8 vs Usta Taklit %63.7 vs Farklı Kişi %35.7 (Doğruluk %85.5)"},
            ]
        )

    with st.container(border=True):
        st.markdown("#### 2 · Akıcı / Tereddütlü + Mobil Kamera Benzetimi Canlı Testi (80 Örnek)")
        st.caption(
            "Temiz, gölgeli, gürültülü ve mobil-kamera benzetimli 80 imza üzerinde canlı doğruluk/F1 ölçümü."
        )
        if st.button("▶️ 80 Örnekli H3 Sınıflandırma Testini Çalıştır", type="primary", width="stretch"):
            with st.spinner("80 imza klasik yöntemlerle analiz ediliyor..."):
                rapor = akici_tereddutlu_degerlendir(skor_esigi=35.0)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Doğruluk (Accuracy)", f"%{rapor['dogruluk_yuzde']:.2f}")
            m2.metric("F1 Skoru", f"%{rapor['f1_yuzde']:.2f}")
            m3.metric("Ort. Ön İşleme", f"{rapor['ort_on_isleme_ms']:.2f} ms")
            m4.metric("Ort. Toplam Süre", f"{rapor['ort_toplam_ms']:.2f} ms")
            st.table(
                [
                    {"Metrik": "Akıcı / Tereddütlü Ort. Skor", "Değer": f"{rapor['akici_skor_ort']:.2f} / {rapor['tereddut_skor_ort']:.2f}"},
                    {"Metrik": "Karmaşıklık Matrisi (TP / TN / FP / FN)", "Değer": f"{rapor['tp']} / {rapor['tn']} / {rapor['fp']} / {rapor['fn']}"},
                    {"Metrik": "Gölgeli Zeminde Ort. FP Azalma", "Değer": f"%{rapor['ort_fp_azalma_yuzde']:.2f}"},
                    {"Metrik": "İskelet Ort. Kopukluk Oranı", "Değer": f"%{rapor['ort_kopukluk_yuzde']:.4f}"},
                ]
            )


# ==============================================================================
# 6. PROGRAMIN BAŞLANGIÇ NOKTASI (main)
# ==============================================================================

def main() -> None:
    """Uygulamayı başlatır ve modern üst menüyle ilgili ekrana yönlendirir."""
    st.set_page_config(
        page_title="YZM209 İmza Doğrulama ve Tereddüt Analiz Sistemi",
        page_icon="✒️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    uygulama_stili_uygula()

    st.markdown(
        """
        <div class="app-hero">
            <div class="app-hero-title">✒️ İmza Doğrulama ve Tereddüt Analiz Sistemi</div>
            <div class="app-hero-sub">YZM209 Sayısal Görüntü İşleme · Klasik Morfoloji, Adaptif Eşikleme, EDT ve Sobel/Canny</div>
            <div class="app-badges">
                <span class="app-badge">⚡ v4.0 · Basış Haritası + Halka + Sobel</span>
                <span class="app-badge">📱 Mobil &amp; Web Uyumlu</span>
                <span class="app-badge">📊 2.200 CEDAR Doğrulamalı</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    secenekler = [
        "🛡️ İmza Doğrulama",
        "🔬 Teknik Analiz",
        "📊 Deneysel Sonuçlar",
    ]
    aktif_ekran = st.segmented_control(
        "Uygulama Menüsü",
        options=secenekler,
        default=secenekler[0],
        label_visibility="collapsed",
        width="stretch",
    )
    if aktif_ekran is None:
        aktif_ekran = secenekler[0]

    if aktif_ekran == secenekler[0]:
        dogrulama_ekrani_goster()
    elif aktif_ekran == secenekler[1]:
        teknik_analiz_ekrani_goster()
    else:
        deneysel_sonuclar_ekrani_goster()


if __name__ == "__main__":
    main()
