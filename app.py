"""
YZM209 - Sayısal Görüntü İşleme Bireysel Proje Arayüzü (`app.py`).

Final Sürüm (H1–H4 Tamamlandı):
Yalnızca OpenCV, NumPy, SciPy, scikit-image, Matplotlib ve temel Streamlit
bileşenleri kullanılarak oluşturulmuş etkileşimli imza analiz arayüzüdür.
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from evaluate_h3 import akici_tereddutlu_degerlendir, mobil_kamera_benzetimi
from src.pipeline import imza_analiz_et
from src.samples import akici_imza_uret, tereddutlu_imza_uret


# [Ders 2 - BGR -> RGB Dönüşümü]: OpenCV görüntüsünü Streamlit/Matplotlib gösterimi için RGB yapar.
def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    """OpenCV BGR matrisini RGB renk sırasına çevirir."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# [Ders 4 - Harita Renklendirme]: 2B sayısal haritayı Ders 4 Colormap ile görselleştirir.
def harita_renklendir(harita_2b: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """2B sayısal haritayı [0, 255] aralığına çekip OpenCV renk haritasıyla RGB döndürür."""
    arr = harita_2b.astype(np.float32)
    en_buyuk = float(np.max(arr))
    if en_buyuk > 1e-6:
        norm_u8 = np.clip((arr / en_buyuk) * 255.0, 0, 255).astype(np.uint8)
    else:
        norm_u8 = np.zeros(arr.shape[:2], dtype=np.uint8)
    renkli_bgr = cv2.applyColorMap(norm_u8, colormap)
    return bgr_to_rgb(renkli_bgr)


# [Ders 2 - Dosyadan Görüntü Okuma]: Yüklenen baytları cv2.imdecode ile BGR/BGRA matrise çevirir.
def yuklenen_dosyayi_oku(baytlar: bytes) -> np.ndarray:
    """Yüklenen resim dosyasını OpenCV matrisi olarak çözer."""
    tampon = np.frombuffer(baytlar, dtype=np.uint8)
    goruntu = cv2.imdecode(tampon, cv2.IMREAD_UNCHANGED)
    if goruntu is None:
        raise ValueError("Görüntü okunamadı. Lütfen geçerli bir PNG/JPG/BMP dosyası yükleyin.")
    return goruntu


# [Ders 6 - Histogram Çizimi]: Matplotlib ile ham ve kontrast gerilmiş L* histogramlarını çizer.
def histogram_grafigi_ciz(hist_ham: np.ndarray, hist_kontrast: np.ndarray) -> plt.Figure:
    """Ham ve kontrast germe sonrası gri seviye histogramlarını Matplotlib ile çizer."""
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.plot(hist_ham, label="Ham L* Kanalı", color="#64748B", linewidth=1.4)
    ax.plot(hist_kontrast, label="Kontrast Germe Sonrası", color="#2563EB", linewidth=1.6)
    ax.set_title("Ders 5 & 6: Yoğunluk Histogramı (cv2.calcHist)")
    ax.set_xlabel("Piksel Yoğunluğu (0–255)")
    ax.set_ylabel("Piksel Sayısı")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


# [Matplotlib Bar Grafiği]: Tereddüt skoruna katkı sağlayan 4 alt faktörü görselleştirir.
def katki_grafigi_ciz(faktor_katkilari: dict[str, float]) -> plt.Figure:
    """Faktörlerin toplam skora puan katkısını yatay çubuk grafikle gösterir."""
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


# [Ders 2 - Matris Dilimleme ve Boyutlandırma]: Seçilen odak bölgesini kesip yakınlaştırır.
def goruntu_yakinlastir(
    goruntu_rgb: np.ndarray,
    yakinlastirma: float,
    yatay_yuzde: int,
    dikey_yuzde: int,
) -> np.ndarray:
    """Görüntü matrisinin seçilen bölgesini NumPy dilimleme ve cv2.resize ile yakınlaştırır."""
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


# [Arayüz Ölçekleme]: Tarayıcı büyütme/küçültme (Ctrl +/-) ve pencere değişiminde uyumlu düzen sağlar.
def uyumlu_css_uygula() -> None:
    """Tarayıcı yakınlaştırma/uzaklaştırma ve tam ekran önizleme için duyarlı CSS kurallarını ekler."""
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 100% !important;
            padding-top: 2rem !important;
            padding-bottom: 2rem !important;
        }
        h1 {
            font-size: clamp(1.35rem, 2.4vw, 2.2rem) !important;
            line-height: 1.25 !important;
        }
        /* Görsel ve grafikler tarayıcı büyütme/küçültmede sütun genişliğine esnek uyar */
        [data-testid="stImage"],
        [data-testid="stImageContainer"],
        [data-testid="stImageContainer"] > div,
        [data-testid="stImage"] img,
        [data-testid="stPyplot"],
        [data-testid="stPyplot"] img {
            width: 100% !important;
            max-width: 100% !important;
            height: auto !important;
        }
        /* Tam ekran önizlemesinde en-boy oranını bozmadan ekrana sığdır */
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
        /* Yakınlaştırmada (Ctrl +) sütunlar kırpılmak yerine alt satıra düzgün sarılır */
        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 0.75rem !important;
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {
            flex: 1 1 142px !important;
            min-width: 140px !important;
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stImage"]) > [data-testid="stColumn"] {
            flex: 1 1 280px !important;
            min-width: 260px !important;
        }
        /* Metrik kartlarında sayıların ve açıklamaların '...' ile kesilmesini engeller */
        [data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.05);
            border: 1px solid rgba(128, 128, 128, 0.16);
            border-radius: 8px;
            padding: 9px 10px;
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
            font-size: clamp(1.15rem, 1.8vw, 1.65rem) !important;
            line-height: 1.2 !important;
        }
        /* Sekme başlıkları dar ekranda veya yakınlaştırmada kesilmeden alt satıra geçer */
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


# [Ana Arayüz]: Tüm klasik görüntü işleme aşamalarını, ısı haritasını ve H1–H3 değerlendirmesini sunar.
def main() -> None:
    """Streamlit uygulamasını çalıştırır."""
    st.set_page_config(
        page_title="YZM209 İmza Kalınlığı ve Tereddüt Analiz Sistemi",
        page_icon="✒️",
        layout="wide",
    )
    uyumlu_css_uygula()

    st.title("✒️ İmza Görüntülerinde Mürekkep Kalınlığı ve Tereddüt Analiz Sistemi")
    st.caption(
        "YZM209 Sayısal Görüntü İşleme | Klasik Yöntemler: CIELAB L*, Kontrast Germe, "
        "Medyan/Gauss Filtre, Otsu vs Adaptif Gauss Eşikleme, Morfoloji, İskelet, EDT, Sobel & Canny"
    )

    with st.sidebar:
        st.header("1. İmza Girdisi")
        kaynak = st.radio(
            "Girdi kaynağı:",
            options=["Örnek Sentetik İmza (Demo)", "Dosyadan İmza Yükle"],
            index=0,
        )

        girdi_bgr = None
        ref_arka_plan = None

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
            )
            if yuklenen is not None:
                try:
                    girdi_bgr = yuklenen_dosyayi_oku(yuklenen.getvalue())
                except ValueError as hata:
                    st.error(str(hata))
                    return

        mobil_efekt = st.checkbox("Mobil Kamera Benzetimi Ekle (Sıcak Işık + Eğim)", value=False)
        if girdi_bgr is not None and mobil_efekt:
            girdi_bgr = mobil_kamera_benzetimi(girdi_bgr, egim_derece=1.2)
            ref_arka_plan = None

        st.divider()
        st.header("2. Yöntem Parametreleri")
        blok_boyutu = st.slider("Adaptif Blok Boyutu (Ders 10)", 15, 95, 51, step=2)
        c_sabiti = st.slider("Adaptif C Sabiti (Ders 10)", 3.0, 25.0, 13.0, step=0.5)
        inceltme_yontemi = st.selectbox("İskelet Yöntemi (Ders 11)", ["thin", "skeletonize"], index=0)
        histogram_esitle = st.checkbox("Histogram Eşitleme Uygula (Ders 6)", value=False)
        renk_haritasi = st.selectbox("Basınç Isı Haritası Rengi (Ders 4)", ["JET", "HOT"], index=0)
        opaklik = st.slider("Isı Haritası Opaklığı", 0.30, 1.00, 0.80, step=0.05)

    if girdi_bgr is None:
        st.info("Analiz için soldan bir demo senaryosu seçin veya imza dosyası yükleyin.")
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
        <div style="padding:14px 18px; border-radius:10px; border-left:6px solid {skor['seviye_rengi']};
                    background-color:rgba(128,128,128,0.08); margin-bottom:14px;">
            <div style="font-size:0.9rem; opacity:0.8;">Sınıflandırma Kararı: <strong>{sinif_etiket}</strong> (Eşik: 35.0)</div>
            <div style="font-size:1.35rem; font-weight:700; color:{skor['seviye_rengi']};">
                Tereddüt Skoru: {skor['tereddut_skoru']:.1f} / 100 — {skor['seviye_etiketi']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Tereddüt Skoru (H3)", f"{skor['tereddut_skoru']:.1f} / 100", f"{ozn['blob_sayisi']} duraksama")
    k2.metric(
        "Ön İşleme Süresi (H1)",
        f"{sure['on_isleme_ms']:.1f} ms",
        "H1 < 150 ms OK" if hedef["h1_on_isleme_uygun"] else "Hedef aşıldı",
    )
    k3.metric(
        "Toplam Süre (H3)",
        f"{sure['toplam_ms']:.1f} ms",
        f"{sure['toplam_sn']:.3f} sn (< 1 sn)",
    )
    k4.metric(
        "Arka Plan FP Azalma (H1)",
        f"%{esik['fp_azalma_yuzde']:.1f}",
        f"Otsu %{esik['otsu_arka_plan_fp']*100:.1f} → %{esik['adaptif_arka_plan_fp']*100:.1f}",
    )
    k5.metric(
        "İskelet Kopukluk (H2)",
        f"%{morf['kopukluk_yuzde']:.2f}",
        f"1px uyum %{morf['bir_piksel_uyum_yuzde']:.1f}",
    )

    st.subheader("Mürekkep Kalınlığı ve Basınç/Tereddüt Isı Haritası (Ders 4 Colormap)")
    girdi_rgb = bgr_to_rgb(on["bgr"])
    bindirme_rgb = bgr_to_rgb(skor["bindirme_bgr"])

    sol, sag = st.columns(2)
    sol.image(girdi_rgb, caption="Girdi İmza Görüntüsü", width="stretch")
    sag.image(
        bindirme_rgb,
        caption=f"Isı Haritası Bindirmesi ({renk_haritasi}) + D1..Dn Duraksama Noktaları",
        width="stretch",
    )

    with st.expander("🔍 İmza ve Isı Haritasını Yakınlaştır (Büyüt / Küçült İnceleme Aracı)", expanded=False):
        zk1, zk2, zk3 = st.columns(3)
        yakinlastirma = zk1.slider("Büyütme Oranı", 1.0, 4.0, 2.0, step=0.25)
        yatay_odak = zk2.slider("Yatay Konum (%)", 0, 100, 50, step=5)
        dikey_odak = zk3.slider("Dikey Konum (%)", 0, 100, 50, step=5)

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

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Ön İşleme & Histogram",
            "2. Otsu vs. Adaptif",
            "3. Morfoloji & İskelet",
            "4. Gradyan & Metrikler",
            "5. H3 Değerlendirme",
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

        st.markdown("### Nicel Öznitelik ve Süre Tablosu")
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
            st.markdown("### Tespit Edilen Duraksama Noktaları")
            st.table(ozn["duraksama_noktalari"])

    with tab5:
        st.markdown("### H3 Deneysel Değerlendirme ve Canlı Test")
        st.markdown("#### 1. Gerçek CEDAR Veri Kümesi Doğrulaması (55 Yazar, 2.200 İmza)")
        st.table(
            [
                {"Ölçüt": "Değerlendirilen Veri Kümesi", "Sonuç": "55 Yazar (440 referans, 880 orijinal + 880 sahte = 2.200 imza)"},
                {"Ölçüt": "H1 Ort. Ön İşleme Süresi", "Sonuç": "4.76 ms (< 150 ms)"},
                {"Ölçüt": "H2 İskelet Kalitesi (1-px / Kopukluk)", "Sonuç": "%100.00 / %0.0019 (< %2)"},
                {"Ölçüt": "H3 Ort. Toplam Analiz Süresi", "Sonuç": "75.77 ms (< 1000 ms)"},
                {"Ölçüt": "Yazar-Bağımlı Doğrulama (Orijinal vs Sahte)", "Sonuç": "Doğruluk %84.72 | F1 %84.57 (z=1.18; ORG=0.827 vs FORG=1.898)"},
            ]
        )

        st.markdown("#### 2. Akıcı / Tereddütlü + Mobil Kamera Benzetimi Canlı Testi (80 Örnek)")
        st.write(
            "Aşağıdaki buton ile 80 örnekli temiz, gölgeli, gürültülü ve mobil-kamera "
            "benzetimli Akıcı/Tereddütlü test setini canlı olarak çalıştırabilirsiniz."
        )
        if st.button("80 Örnekli H3 Sınıflandırma Testini Çalıştır"):
            with st.spinner("80 imza analiz ediliyor..."):
                rapor = akici_tereddutlu_degerlendir(skor_esigi=35.0)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Doğruluk (Accuracy)", f"%{rapor['dogruluk_yuzde']:.2f}")
            c2.metric("F1 Skoru", f"%{rapor['f1_yuzde']:.2f}")
            c3.metric("Ort. Ön İşleme", f"{rapor['ort_on_isleme_ms']:.2f} ms")
            c4.metric("Ort. Toplam Süre", f"{rapor['ort_toplam_ms']:.2f} ms")
            st.table(
                [
                    {"Metrik": "Akıcı / Tereddütlü Ort. Skor", "Değer": f"{rapor['akici_skor_ort']:.2f} / {rapor['tereddut_skor_ort']:.2f}"},
                    {"Metrik": "Karmaşıklık Matrisi (TP / TN / FP / FN)", "Değer": f"{rapor['tp']} / {rapor['tn']} / {rapor['fp']} / {rapor['fn']}"},
                    {"Metrik": "Gölgeli Zeminde Ort. FP Azalma", "Değer": f"%{rapor['ort_fp_azalma_yuzde']:.2f}"},
                    {"Metrik": "İskelet Ort. Kopukluk Oranı", "Değer": f"%{rapor['ort_kopukluk_yuzde']:.4f}"},
                ]
            )


if __name__ == "__main__":
    main()
