"""
YZM209 - Sayısal Görüntü İşleme Bireysel Proje Arayüzü (`app.py`).

1. Hafta Sürümü:
Ön işleme (CIELAB L*, doğrusal kontrast germe, medyan/Gauss filtre,
histogram ve görüntü negatifi) ile Global Otsu vs Adaptif Gauss eşikleme
karşılaştırmasını etkileşimli olarak görselleştirir.
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.pipeline import imza_analiz_et
from src.samples import akici_imza_uret, tereddutlu_imza_uret


# [Ders 2 - BGR -> RGB Dönüşümü]: OpenCV görüntüsünü Streamlit/Matplotlib gösterimi için RGB yapar.
def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    """OpenCV BGR matrisini RGB renk sırasına çevirir."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# [Ders 4 - Harita Renklendirme]: 2B sayısal haritayı Ders 4 Colormap ile görselleştirir.
def harita_renklendir(harita_2b: np.ndarray, colormap: int = cv2.COLORMAP_HOT) -> np.ndarray:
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


# [Ana Arayüz - 1. Hafta]: Ön işleme ve adaptif eşikleme (H1) sonuçlarını etkileşimli sunar.
def main() -> None:
    """Streamlit uygulamasını çalıştırır."""
    st.set_page_config(
        page_title="YZM209 İmza Analiz Sistemi (1. Hafta)",
        page_icon="✒️",
        layout="wide",
    )

    st.title("✒️ İmza Görüntülerinde Adaptif Eşikleme ve Ön İşleme Analizi")
    st.caption(
        "YZM209 Sayısal Görüntü İşleme — 1. Hafta Prototipi (H1): "
        "CIELAB L*, Doğrusal Kontrast Germe, Medyan/Gauss Filtre ve Otsu vs Adaptif Gauss Eşikleme"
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
                    "Akıcı İmza (Gölgeli Kağıt + Gürültü — H1 Testi)",
                    "Akıcı / Kararlı İmza (Temiz)",
                    "Tereddütlü İmza (Gölgeli Kağıt + Gürültü)",
                    "Tereddütlü / Titrek İmza (Temiz)",
                ],
                index=0,
            )
            if senaryo == "Akıcı / Kararlı İmza (Temiz)":
                girdi_bgr, gercek_fg = akici_imza_uret(duzensiz_aydinlatma=False)
            elif senaryo == "Akıcı İmza (Gölgeli Kağıt + Gürültü — H1 Testi)":
                girdi_bgr, gercek_fg = akici_imza_uret(duzensiz_aydinlatma=True)
            elif senaryo == "Tereddütlü / Titrek İmza (Temiz)":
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

        st.divider()
        st.header("2. 1. Hafta Parametreleri")
        blok_boyutu = st.slider("Adaptif Blok Boyutu (Ders 10)", 15, 95, 51, step=2)
        c_sabiti = st.slider("Adaptif C Sabiti (Ders 10)", 3.0, 25.0, 13.0, step=0.5)
        histogram_esitle = st.checkbox("Histogram Eşitleme Uygula (Ders 6)", value=False)

    if girdi_bgr is None:
        st.info("Analiz için soldan bir demo senaryosu seçin veya imza dosyası yükleyin.")
        return

    sonuc = imza_analiz_et(
        goruntu_bgr=girdi_bgr,
        blok_boyutu=blok_boyutu,
        c_sabiti=c_sabiti,
        histogram_esitle=histogram_esitle,
        referans_arka_plan=ref_arka_plan,
    )

    on = sonuc["on_isleme"]
    esik = sonuc["esikleme"]
    sure = sonuc["sureler"]
    hedef = sonuc["hedefler"]

    # H1 Metrik Kartları
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Ön İşleme Süresi (H1)",
        f"{sure['on_isleme_ms']:.1f} ms",
        "Hedef < 150 ms OK" if hedef["h1_on_isleme_uygun"] else "Hedef aşıldı",
    )
    k2.metric(
        "Toplam H1 Süresi",
        f"{sure['toplam_ms']:.1f} ms",
        f"Eşikleme: {sure['esikleme_ms']:.1f} ms",
    )
    k3.metric(
        "Arka Plan FP Azalma (H1)",
        f"%{esik['fp_azalma_yuzde']:.1f}",
        "Hedef >= %30 OK" if hedef["h1_fp_azalma_uygun"] else "Düz/Gölgesiz zemin",
    )
    k4.metric(
        "Otsu vs Adaptif FP",
        f"%{esik['adaptif_arka_plan_fp']*100:.2f}",
        f"Global Otsu: %{esik['otsu_arka_plan_fp']*100:.2f}",
    )

    # Ana Görsel Kıyaslama
    st.subheader("Girdi Görüntüsü ve Adaptif Gauss İkili Maskesi")
    sol, sag = st.columns(2)
    sol.image(bgr_to_rgb(on["bgr"]), caption="Girdi İmza Görüntüsü", width="stretch")
    sag.image(
        esik["adaptif_maske"],
        caption=f"Adaptif Gauss Maskesi (blok={esik['blok_boyutu']}, C={esik['c_sabiti']:.1f})",
        clamp=True,
        width="stretch",
    )

    # Sekmeli Aşama Görselleri (1. Hafta Kapsamı)
    tab1, tab2, tab3 = st.tabs(
        [
            "1. Ön İşleme & Histogram (Ders 2, 4, 5, 6, 8)",
            "2. Eşikleme: Otsu vs. Adaptif (Ders 10)",
            "3. Morfoloji & Tereddüt Skoru (Hafta 2–3)",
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
        st.info(
            "Morfolojik inceltme (skeletleştirme), Öklid uzaklık dönüşümü (EDT), "
            "duraksama noktası (blob) çıkarımı, Sobel/Canny kenar titreme analizi "
            "ve 0–100 Tereddüt Skoru / ısı haritası modülleri sonraki haftalarda (Hafta 2–3) eklenecektir."
        )


if __name__ == "__main__":
    main()
