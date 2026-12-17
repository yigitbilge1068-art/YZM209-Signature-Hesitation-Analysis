"""
YZM209 - Sayısal Görüntü İşleme Bireysel Proje Arayüzü (`app.py` — v4.5).

Modern Uygulama Arayüzü (Masaüstü + iPhone Uyumlu):
- 🛡️ İmza Doğrulama: Anında fotoğraf yükleme + Sonuçlandır'a basınca tam kalite
  (1400px, beyaz kağıt ayıklama, ışık/gölge dengeleme, basış haritası, halka ve Sobel) analizi
- 🔬 Teknik Analiz: Yüklediğiniz kendi imzalarınızı (veya demo örneklerini) tüm Ders 2–11
  aşamalarıyla (CIELAB, Histogram, Otsu vs Adaptif, 1-px İskelet, EDT, Sobel/Canny, Büyütme) inceler
- 📊 Deneysel Sonuçlar: Uluslararası CEDAR (2.200 gerçek imza) ve canlı 80 örnekli test özeti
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

# Streamlit Cloud sıcak güncellemesinde eski alt modül önbellekte kalırsa v4.5'e zorla yenile
if getattr(_comparison_mod, "PROFIL_SURUM", "") != "v4.5":
    _comparison_mod = importlib.reload(_comparison_mod)

PROFIL_SURUM = getattr(_comparison_mod, "PROFIL_SURUM", "v4.5")
aydinlatma_dengele = _comparison_mod.aydinlatma_dengele
beyaz_kagit_bolgesi_bul = _comparison_mod.beyaz_kagit_bolgesi_bul
imza_profili_cikar = _comparison_mod.imza_profili_cikar
imzalari_karsilastir = _comparison_mod.imzalari_karsilastir


# ==============================================================================
# 1. YARDIMCI GÖRÜNTÜ VE GRAFİK FONKSİYONLARI
# ==============================================================================

def bgr_to_rgb(goruntu: np.ndarray) -> np.ndarray:
    """OpenCV Gri/BGR/BGRA matrisini ekranda doğru renk için RGB sırasına çevirir."""
    if goruntu.ndim == 2:
        return cv2.cvtColor(goruntu, cv2.COLOR_GRAY2RGB)
    if goruntu.shape[2] == 4:
        # Saydam PNG varsa beyaz zeminle birleştirip RGB döndür
        alfa = goruntu[:, :, 3:4].astype(np.float32) / 255.0
        bgr_on = goruntu[:, :, :3].astype(np.float32)
        birlesik = np.clip(bgr_on * alfa + 255.0 * (1.0 - alfa), 0, 255).astype(np.uint8)
        return cv2.cvtColor(birlesik, cv2.COLOR_BGR2RGB)
    return cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)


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


def yuklenen_dosyayi_oku(baytlar: bytes, maks_ham_boyut: int = 1600) -> np.ndarray:
    """Yüklenen fotoğrafı iPhone EXIF döndürmesini düzelterek hızlıca tam kalitede (1600px'e kadar) okur."""
    try:
        pil_img = Image.open(io.BytesIO(baytlar))
        pil_img = ImageOps.exif_transpose(pil_img)  # Telefon çekimlerinin yan dönmesini engeller
        # 12MP dev telefon fotoğraflarını analiz kalitesini (1400px) koruyarak 1600px'e hafifçe indir (anında yükleme)
        if max(pil_img.size) > maks_ham_boyut:
            pil_img.thumbnail((maks_ham_boyut, maks_ham_boyut), Image.Resampling.LANCZOS)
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
    """Sayfa geçişlerinde yüklenen imzaları hafızada tutar; eski sürüm verilerini güvenle yeniler."""
    if st.session_state.get("profil_surum") != PROFIL_SURUM:
        st.session_state["ref_imzalar"] = []
        st.session_state["test_imza"] = None
        st.session_state["son_karsilastirma"] = None
        st.session_state["son_karsilastirma_ayar"] = None
        st.session_state["profil_surum"] = PROFIL_SURUM
    st.session_state.setdefault("ref_imzalar", [])
    st.session_state.setdefault("ref_sayac", 0)
    st.session_state.setdefault("test_imza", None)
    st.session_state.setdefault("test_sayac", 0)
    st.session_state.setdefault("son_karsilastirma", None)
    st.session_state.setdefault("son_karsilastirma_ayar", None)


# ==============================================================================
# 3. EKRAN 1 — MODERN İMZA DOĞRULAMA (ANINDA YÜKLEME + TAM KALİTE ANALİZ)
# ==============================================================================

def dogrulama_ekrani_goster() -> None:
    """Anında fotoğraf yükleme ve Sonuçlandır butonunda tam kalite klasik DIP doğrulama ekranı."""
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

    # Temiz çekim / ışık iyileştirme anahtarları
    ayar1, ayar2 = st.columns(2)
    with ayar1:
        oto_kagit = st.toggle(
            "✂️ Beyaz kağıdı otomatik ayıkla",
            value=True,
            key="ana_oto_kagit",
            help="Masa veya kitap kapağı üstünde çekilen fotoğraflarda beyaz kağıdı otomatik kırpar.",
        )
    with ayar2:
        isik_dengele = st.toggle(
            "💡 Oda ışığı / gölge dengeleme",
            value=True,
            key="ana_isik_dengele",
            help="Düzensiz lamba ışığı veya telefon gölgesini kontrastı bozmadan yumuşakça dengeler.",
        )
    mevcut_ayar = (oto_kagit, isik_dengele)

    # --- KART 1: REFERANS (GERÇEK) İMZALAR — ANINDA YÜKLEME ---
    with st.container(border=True):
        st.markdown("#### 1 · Gerçek (Referans) İmzalar")
        st.caption(
            "Kendi imzanızdan **2–3 farklı fotoğraf** eklemeniz önerilir — böylece sistem elinizin doğal sapmasını tanır. Fotoğraflar anında eklenir, tam kalite analiz **Sonuçlandır**'a basınca yapılır."
        )
        ref_dosyalar = st.file_uploader(
            "📷 Referans fotoğraf çekin veya galeriden seçin",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            accept_multiple_files=True,
            key=f"ref_uploader_{st.session_state['ref_sayac']}",
        )

        if ref_dosyalar:
            eklenen = 0
            for dosya in ref_dosyalar:
                try:
                    bgr = yuklenen_dosyayi_oku(dosya.getvalue())
                    st.session_state["ref_imzalar"].append(
                        {"ad": dosya.name, "bgr": bgr, "profil": None, "ayar": None}
                    )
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
                p = oge.get("profil")
                if p is not None and oge.get("ayar") == mevcut_ayar:
                    kirp_not = " · ✂️" if p.get("kagit_kirpildi") else ""
                    goster_rgb = bgr_to_rgb(p["analiz"]["on_isleme"]["bgr"])
                    altyazi = f"Referans #{idx + 1} · Tereddüt: {p['tereddut_skoru']:.0f}/100{kirp_not}"
                else:
                    goster_rgb = bgr_to_rgb(oge["bgr"])
                    altyazi = f"Referans #{idx + 1} · Yüklendi (analize hazır)"

                sutun.image(goster_rgb, caption=altyazi, width="stretch")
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

    # --- KART 2: KONTROL EDİLECEK (TEST) İMZA — ANINDA YÜKLEME ---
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
                test_bgr = yuklenen_dosyayi_oku(test_dosya.getvalue())
                st.session_state["test_imza"] = {
                    "ad": test_dosya.name,
                    "bgr": test_bgr,
                    "profil": None,
                    "ayar": None,
                }
                st.session_state["test_sayac"] += 1
                st.session_state["son_karsilastirma"] = None
                st.rerun()
            except ValueError as hata:
                st.error(str(hata))

        test_oge = st.session_state["test_imza"]
        if test_oge is not None:
            tp = test_oge.get("profil")
            if tp is not None and test_oge.get("ayar") == mevcut_ayar:
                t_kirp = " · ✂️ Kağıt ayıklandı" if tp.get("kagit_kirpildi") else ""
                t_rgb = bgr_to_rgb(tp["analiz"]["on_isleme"]["bgr"])
                t_altyazi = f"Test İmzası · Tereddüt: {tp['tereddut_skoru']:.0f}/100{t_kirp}"
            else:
                t_rgb = bgr_to_rgb(test_oge["bgr"])
                t_altyazi = "Test İmzası · Yüklendi (analize hazır)"

            t_sol, t_sag = st.columns([1.4, 1.0])
            t_sol.image(t_rgb, caption=t_altyazi, width="stretch")
            with t_sag:
                st.success("Test imzası hazır. Aşağıdaki butona basarak tam kalite analizi başlatın.")
                if st.button("🔄 Test İmzasını Temizle", width="stretch"):
                    st.session_state["test_imza"] = None
                    st.session_state["test_sayac"] += 1
                    st.session_state["son_karsilastirma"] = None
                    st.rerun()

    # --- KART 3: TAM KALİTE ANALİZ VE SONUÇLANDIRMA ---
    hazir = len(st.session_state["ref_imzalar"]) >= 1 and st.session_state["test_imza"] is not None
    if st.button(
        "🛡️ İmzaları Karşılaştır ve Sonuçlandır",
        type="primary",
        disabled=not hazir,
        width="stretch",
    ):
        toplam_is = len(st.session_state["ref_imzalar"]) + 2
        ilerleme = st.progress(0, text="Tam kalite görüntü analizi başlıyor...")
        adim = 0

        for idx, oge in enumerate(st.session_state["ref_imzalar"]):
            adim += 1
            if oge.get("profil") is None or oge.get("ayar") != mevcut_ayar:
                ilerleme.progress(
                    int(adim * 100 / toplam_is),
                    text=f"Referans #{idx + 1} tam kalitede analiz ediliyor...",
                )
                oge["profil"] = imza_profili_cikar(
                    oge["bgr"],
                    otomatik_kagit_kirp=oto_kagit,
                    isik_dengeleme=isik_dengele,
                )
                oge["ayar"] = mevcut_ayar

        test_oge = st.session_state["test_imza"]
        adim += 1
        if test_oge.get("profil") is None or test_oge.get("ayar") != mevcut_ayar:
            ilerleme.progress(
                int(adim * 100 / toplam_is),
                text="Test imzası tam kalitede analiz ediliyor...",
            )
            test_oge["profil"] = imza_profili_cikar(
                test_oge["bgr"],
                otomatik_kagit_kirp=oto_kagit,
                isik_dengeleme=isik_dengele,
            )
            test_oge["ayar"] = mevcut_ayar

        ilerleme.progress(95, text="İmzalar klasik yöntemlerle karşılaştırılıyor...")
        ref_profilleri = [oge["profil"] for oge in st.session_state["ref_imzalar"]]
        st.session_state["son_karsilastirma"] = imzalari_karsilastir(ref_profilleri, test_oge["profil"])
        st.session_state["son_karsilastirma_ayar"] = mevcut_ayar
        ilerleme.empty()
        st.rerun()

    if not hazir:
        st.caption("Karşılaştırma için en az 1 referans imza ve 1 test imzası ekleyin.")

    # --- SONUÇ PANELİ ---
    karsilastirma = st.session_state.get("son_karsilastirma")
    if karsilastirma is not None and hazir:
        if st.session_state.get("son_karsilastirma_ayar") != mevcut_ayar:
            st.warning(
                "Kağıt ayıklama veya ışık dengeleme ayarı değişti — güncel ayarlarla yeniden hesaplamak için **Sonuçlandır** butonuna tekrar basın."
            )

        ref_ilk = st.session_state["ref_imzalar"][0].get("profil")
        test_p = st.session_state["test_imza"].get("profil")
        if ref_ilk is None or test_p is None:
            return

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

            st.info(
                "🔬 Yüklediğiniz bu imzaların CIELAB, Histogram, Otsu/Adaptif, 1-px İskelet ve Sobel/Canny adımlarını tek tek görmek için üstteki menüden **Teknik Analiz** sekmesine geçebilirsiniz."
            )


# ==============================================================================
# 4. EKRAN 2 — TEKNİK ANALİZ & DERS AŞAMALARI (KENDİ İMZALARINLA SENKRON)
# ==============================================================================

def teknik_analiz_ekrani_goster() -> None:
    """Yüklenen kendi imzalarınızı veya demo örneklerini tüm Ders 2–11 aşamalarıyla inceler."""
    _oturum_durumu_hazirla()

    # İmza Doğrulama ekranına eklenmiş tüm gerçek fotoğrafları topla
    yuklu_imzalar: list[tuple[str, dict]] = []
    if st.session_state.get("test_imza") is not None:
        yuklu_imzalar.append(("Test İmzası (Yüklenen)", st.session_state["test_imza"]))
    for idx, oge in enumerate(st.session_state.get("ref_imzalar", [])):
        yuklu_imzalar.append((f"Referans #{idx + 1} (Yüklenen)", oge))

    # Yeni imza eklendiğinde Teknik Analiz otomatik olarak kullanıcının kendi imzasına geçsin
    onceki_sayi = st.session_state.get("tek_son_yuklu_sayi", 0)
    if len(yuklu_imzalar) > 0 and onceki_sayi == 0:
        st.session_state["tek_kaynak"] = "Yüklenen İmzalarımdan Seç"
    st.session_state["tek_son_yuklu_sayi"] = len(yuklu_imzalar)

    with st.expander("⚙️ İmza Seçimi ve Klasik Yöntem Parametreleri (Ders 4–11)", expanded=True):
        ayar_sol, ayar_sag = st.columns(2)
        girdi_bgr = None
        ref_arka_plan = None
        gercek_foto = False
        secilen_etiket = ""

        with ayar_sol:
            if yuklu_imzalar:
                kaynak_secenekleri = [
                    "Yüklenen İmzalarımdan Seç",
                    "Yeni Dosya Yükle",
                    "Örnek Sentetik İmza (Demo)",
                ]
                if st.session_state.get("tek_kaynak") not in kaynak_secenekleri:
                    st.session_state["tek_kaynak"] = kaynak_secenekleri[0]
            else:
                kaynak_secenekleri = [
                    "Yeni Dosya Yükle",
                    "Örnek Sentetik İmza (Demo)",
                ]
                if st.session_state.get("tek_kaynak") not in kaynak_secenekleri:
                    st.session_state["tek_kaynak"] = "Örnek Sentetik İmza (Demo)"

            kaynak = st.radio(
                "Analiz edilecek imza:",
                options=kaynak_secenekleri,
                horizontal=True,
                key="tek_kaynak",
            )

            if kaynak == "Yüklenen İmzalarımdan Seç" and yuklu_imzalar:
                secilen_etiket = st.selectbox(
                    "İncelemek istediğiniz imzanızı seçin:",
                    options=[etiket for etiket, _ in yuklu_imzalar],
                    key="tek_yuklu_secim",
                )
                secilen_oge = dict(yuklu_imzalar)[secilen_etiket]
                girdi_bgr = secilen_oge["bgr"]
                gercek_foto = True
            elif kaynak == "Yeni Dosya Yükle":
                yuklenen = st.file_uploader(
                    "İmza resmi seçin",
                    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                    key="tek_yuklenen",
                )
                if yuklenen is not None:
                    try:
                        girdi_bgr = yuklenen_dosyayi_oku(yuklenen.getvalue())
                        secilen_etiket = yuklenen.name
                        gercek_foto = True
                    except ValueError as hata:
                        st.error(str(hata))
                        return
            else:
                if not yuklu_imzalar:
                    st.caption("💡 İmza Doğrulama ekranına kendi fotoğraflarınızı yüklerseniz burada otomatik olarak açılır.")
                senaryo = st.selectbox(
                    "Sentetik test senaryosu (Ders Demo):",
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
                secilen_etiket = senaryo

            kagit_kirpildi = False
            if gercek_foto and girdi_bgr is not None:
                f1, f2 = st.columns(2)
                tek_oto_kagit = f1.toggle(
                    "✂️ Beyaz kağıdı ayıkla",
                    value=st.session_state.get("ana_oto_kagit", True),
                    key="tek_oto_kagit",
                )
                tek_isik = f2.toggle(
                    "💡 Işık / gölge dengele",
                    value=st.session_state.get("ana_isik_dengele", True),
                    key="tek_isik_dengele",
                )
                if tek_oto_kagit:
                    girdi_bgr, kagit_kirpildi = beyaz_kagit_bolgesi_bul(girdi_bgr)
                if tek_isik:
                    girdi_bgr = aydinlatma_dengele(girdi_bgr)
                if kagit_kirpildi:
                    st.caption("✂️ Masa/kitap arka planı temizlendi — sadece imza kağıdı analiz ediliyor.")
            elif girdi_bgr is not None:
                mobil_efekt = st.toggle(
                    "Mobil Kamera Benzetimi Ekle (Sıcak Işık + Eğim)",
                    value=False,
                    key="tek_mobil",
                )
                if mobil_efekt:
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
        st.info("Analiz için yukarıdan bir imza seçin veya yeni fotoğraf yükleyin.")
        return

    sonuc = imza_analiz_et(
        goruntu_bgr=girdi_bgr,
        maks_boyut=1400,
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
            <div style="font-size:0.88rem; opacity:0.82;">
                İncelenen İmza: <strong>{secilen_etiket}</strong> &nbsp;·&nbsp; Karar: <strong>{sinif_etiket}</strong>
            </div>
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
        sol.image(girdi_rgb, caption=f"İşlenen İmza ({secilen_etiket})", width="stretch")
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
# 5. EKRAN 3 — DENEYSEL SONUÇLAR (SADE TÜRKÇE KANIT & CANLI TEST)
# ==============================================================================

def deneysel_sonuclar_ekrani_goster() -> None:
    """Projenin gerçek 2.200 imzalık CEDAR testini ve 80 örnekli canlı doğrulamasını sade dille sunar."""
    st.info(
        "**Bu sayfa neyi kanıtlıyor?** Projemiz yalnızca tek bir denemede değil, uluslararası **CEDAR veri kümesindeki 55 farklı kişiye ait 2.200 gerçek imzada** ve **80 örnekli gölgeli/mobil kamera testinde** ölçülmüştür. Derin öğrenme kullanmadan sistemin ne kadar hızlı ve güvenilir çalıştığını gösterir."
    )

    with st.container(border=True):
        st.markdown("#### 1 · Gerçek İnsan İmzalarıyla Test (CEDAR — 55 Kişi · 2.200 İmza)")
        st.caption(
            "Her kişinin gerçek imzaları, o kişiyi taklit etmeye çalışan kişilerin sahte imzalarıyla ve tamamen farklı kişilerin imzalarıyla karşılaştırıldı."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Aynı Kişi Ort. Uyum", "%82.0", "Yüksek tutarlılık")
        c2.metric("Usta Taklit Ort. Uyum", "%62.6", "Belirgin düşüş")
        c3.metric("Farklı Kişi Reddi", "%95.0", "Ort. %33.4 uyum")
        c4.metric("Ortalama Analiz Hızı", "75.8 ms", "1 sn hedefinden 13× hızlı")

        st.table(
            [
                {
                    "Ölçülen Konu": "Test Edilen Gerçek İmza Sayısı",
                    "Sonuç": "55 farklı yazar · toplam 2.200 gerçek imza (440 referans, 880 gerçek test, 880 taklit)",
                },
                {
                    "Ölçülen Konu": "Ön İşleme Hızı (Hedef: 150 ms altı)",
                    "Sonuç": "4.8 ms — hedef sürenin 30 katından daha hızlı",
                },
                {
                    "Ölçülen Konu": "İskelet İnceliği ve Kopukluk (Hedef: %2 altı)",
                    "Sonuç": "%100 tek piksel incelik · %0.0019 kopukluk (neredeyse sıfır kopma)",
                },
                {
                    "Ölçülen Konu": "Toplam İmza Analiz Süresi (Hedef: 1 sn altı)",
                    "Sonuç": "75.8 ms — saniyede yaklaşık 13 imza işleyebilir",
                },
                {
                    "Ölçülen Konu": "Klasik Yöntemle Doğrulama Başarısı (3 Referans)",
                    "Sonuç": "%84.5–%85.5 genel doğruluk · tamamen farklı imzalarda %95 reddetme",
                },
            ]
        )

        with st.expander("🎓 Sunumda Hocaya Nasıl Anlatılır? (3 Kısa Cümle)", expanded=False):
            st.markdown(
                """
                - **Neden bu test yapıldı?** Kendi attığımız 2–3 imza tek başına bilimsel kanıt sayılmaz; uluslararası 55 kişilik CEDAR veri kümesindeki 2.200 gerçek imzayla yöntemi test ettik.
                - **Sonuç ne çıktı?** Aynı kişinin gerçek imzaları ortalama **%82** uyum verirken, o imzayı taklit etmeye çalışanlar **%62.6**'ya, bambaşka kişiler ise **%33.4**'e düştü.
                - **Hız ve kalite hedefleri tuttu mu?** Ön işleme **4.8 ms** (< 150 ms), toplam analiz **75.8 ms** (< 1 sn) ve iskelet kopukluğu **%0.0019** (< %2) ile tüm proje hedefleri rahatlıkla sağlandı.
                """
            )

    with st.container(border=True):
        st.markdown("#### 2 · Canlı Gölgeli & Mobil Kamera Testi (80 Örnek)")
        st.caption(
            "Oda ışığı, kağıt gölgesi, tuz-biber gürültüsü ve eğik telefon çekimini simüle eden 40 akıcı + 40 tereddütlü imzayı şu an bilgisayarınızda canlı olarak sınar."
        )
        if st.button("▶️ 80 İmzayla Canlı Sistemi Test Et", type="primary", width="stretch"):
            with st.spinner("80 gölgeli ve mobil benzetimli imza canlı olarak analiz ediliyor..."):
                rapor = akici_tereddutlu_degerlendir(skor_esigi=35.0)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Genel Doğruluk", f"%{rapor['dogruluk_yuzde']:.1f}", "Doğru karar oranı")
            m2.metric("Dengeli Başarı (F1)", f"%{rapor['f1_yuzde']:.1f}", "Hata dengesi")
            m3.metric("Ön İşleme Hızı", f"{rapor['ort_on_isleme_ms']:.1f} ms", "Hedef < 150 ms")
            m4.metric("Toplam Analiz Hızı", f"{rapor['ort_toplam_ms']:.1f} ms", "Hedef < 1000 ms")
            st.table(
                [
                    {
                        "Ölçüt": "Akıcı İmza vs. Tereddütlü İmza Ort. Puanı",
                        "Sonuç": f"Akıcı: {rapor['akici_skor_ort']:.1f}/100  |  Tereddütlü: {rapor['tereddut_skor_ort']:.1f}/100",
                    },
                    {
                        "Ölçüt": "Doğru ve Hatalı Tespit Sayısı (80 İmza)",
                        "Sonuç": f"{rapor['tp'] + rapor['tn']} Doğru  |  {rapor['fp'] + rapor['fn']} Hatalı (TP={rapor['tp']}, TN={rapor['tn']}, FP={rapor['fp']}, FN={rapor['fn']})",
                    },
                    {
                        "Ölçüt": "Gölgeli Kağıtta Arka Plan Hatası Azalması",
                        "Sonuç": f"Global Otsu'ya göre %{rapor['ort_fp_azalma_yuzde']:.1f} daha temiz (Hedef >= %30)",
                    },
                    {
                        "Ölçüt": "1-px İskelet Kopukluk Oranı",
                        "Sonuç": f"%{rapor['ort_kopukluk_yuzde']:.4f} (Hedef < %2)",
                    },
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
        f"""
        <div class="app-hero">
            <div class="app-hero-title">✒️ İmza Doğrulama ve Tereddüt Analiz Sistemi</div>
            <div class="app-hero-sub">YZM209 Sayısal Görüntü İşleme · Klasik Morfoloji, Adaptif Eşikleme, EDT ve Sobel/Canny</div>
            <div class="app-badges">
                <span class="app-badge">⚡ {PROFIL_SURUM} · Tam Kalite + Işık Dengeleme</span>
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
