"""
Karar Destek için CBS ve Makine Öğrenmesi Tabanlı Arsa Değerleme Sistemi — İstanbul / Şile
BSM419 / CME434 Coğrafi Bilgi Sistemleri, Bilgisayar Mühendisliği Bölümü, Karabük Üniversitesi

Grup Üyeleri:
- Merve Keleş (2210205026)
- Yağmur Pınarbaşı (2310205530)
- Rüveyda Özbek (2210205337)
- İsranur Elcenabi (2210205072)

Danışman: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab
"""
from __future__ import annotations

import json
from pathlib import Path

import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.gis_engine import (
    FACILITY_TO_COL,
    IMAR_OPTIONS,
    PRESET_SCENARIO_LOCATIONS,
    PROJECT_ROOT,
    RASTER_COLS,
    TAPU_OPTIONS,
    array_to_png_data_uri,
    dataframe_to_geojson_str,
    enrich_listings_with_predictions,
    evaluate_fair_price,
    load_boundary_geojson,
    load_model_and_metadata,
    load_offline_grid,
    load_public_listings,
    make_template_csv,
    make_template_geojson,
    predict_full_grid,
    predict_single_location,
    render_offline_matplotlib_map,
    retrain_model_and_update_maps,
    run_facility_scenario,
    sample_features_at_latlon,
    validate_and_enrich_upload,
    wgs84_to_utm35n,
)

# ---------------------------------------------------------------------------
# SAYFA AYARLARI VE PROJE SABİTLERİ
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Şile Arsa Değerleme — CBS & ML Karar Destek Sistemi",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_TITLE = "Karar Destek için CBS ve Makine Öğrenmesi Tabanlı Arsa Değerleme Sistemi"
STUDY_AREA = "İstanbul / Şile İlçesi"
COURSE_INFO = "BSM419 / CME434 Coğrafi Bilgi Sistemleri — Bilgisayar Mühendisliği Bölümü, Karabük Üniversitesi"
ADVISOR = "Danışman: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
TEAM_MEMBERS = [
    ("Merve Keleş", "2210205026"),
    ("Yağmur Pınarbaşı", "2310205530"),
    ("Rüveyda Özbek", "2210205337"),
    ("İsranur Elcenabi", "2210205072"),
]

DISCLAIMER_TEXT = (
    "⚠️ **Yasal Bilgilendirme / Sorumluluk Reddi:** Bu web CBS uygulamasının ürettiği arazi değeri "
    "(TL/m²), fiyat endeksi ve senaryo sonuçları yalnızca makine öğrenmesi ve coğrafi bilgi sistemleri "
    "tabanlı **yol gösterici tahminlerdir**; SPK lisanslı bir gayrimenkul değerleme uzmanının **resmî "
    "ekspertiz raporu değildir**."
)

# Temiz görsel stil
st.markdown(
    """
    <style>
    .project-banner {
        background: linear-gradient(135deg, #0f2942 0%, #1d4e6f 100%);
        color: #ffffff;
        padding: 16px 22px;
        border-radius: 10px;
        margin-bottom: 12px;
    }
    .project-banner h2 {
        margin: 0 0 6px 0;
        font-size: 1.45rem;
        color: #ffffff;
    }
    .project-banner p {
        margin: 2px 0;
        font-size: 0.9rem;
        color: #e2eef7;
    }
    .disclaimer-box {
        background-color: #fff8e6;
        border-left: 5px solid #e0a800;
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 0.88rem;
        color: #4a3800;
        margin-bottom: 14px;
    }
    .legend-bar {
        display: flex;
        align-items: center;
        gap: 10px;
        flex-wrap: wrap;
        font-size: 0.85rem;
        padding: 8px 12px;
        background: #f7f9fb;
        border: 1px solid #dce3ea;
        border-radius: 8px;
        margin-bottom: 10px;
    }
    .swatch {
        display: inline-block;
        width: 14px;
        height: 14px;
        border-radius: 3px;
        margin-right: 4px;
        vertical-align: middle;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# ÖNBELLEKLİ VERİ YÜKLEME VE OTURUM DURUMU (SESSION STATE)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Yerel CBS katmanları ve eğitilmiş model yükleniyor...")
def init_static_resources():
    grid = load_offline_grid()
    boundary = load_boundary_geojson()
    listings = load_public_listings()
    model, meta = load_model_and_metadata()
    return grid, boundary, listings, model, meta


grid, boundary_geojson, base_listings, base_model, base_meta = init_static_resources()

if "active_model" not in st.session_state:
    st.session_state.active_model = base_model
    st.session_state.active_meta = base_meta
    st.session_state.active_listings = base_listings.copy()
    st.session_state.active_pred_map = grid["pred_tl_m2"].copy()
    st.session_state.active_idx_map = grid["price_index"].copy()
    st.session_state.active_median = float(base_meta["mapping_summary"]["median_tl_m2"])
    st.session_state.model_history = [
        {
            "Sürüm": base_meta["model_version"],
            "Tarih": base_meta["trained_at"],
            "Model": base_meta["best_model"],
            "Veri Sayısı": base_meta["n_samples"],
            "Mekânsal CV R²": base_meta["metrics"]["r2"],
            "RMSE (TL/m²)": base_meta["metrics"]["rmse_tl_m2"],
            "MAE (TL/m²)": base_meta["metrics"]["mae_tl_m2"],
            "Medyan (TL/m²)": round(float(base_meta["mapping_summary"]["median_tl_m2"]), 0),
        }
    ]
    st.session_state.uploaded_valid_df = None
    st.session_state.clicked_latlon = (41.1680, 29.6220)
    st.session_state.scenario_latlon = (41.1560, 29.7010)
    st.session_state.last_fac_scenario = None
    st.session_state.last_zoning_scenario = None


def add_sile_frame(m: folium.Map, basemap_mode: str) -> None:
    """Şile ilçe sınırını en üst katmanda belirgin çerçeve olarak çizer (mouse tıklamasını engellemez)."""
    is_offline = basemap_mode.startswith("Çevrimdışı")
    folium.GeoJson(
        boundary_geojson,
        name="Şile İlçe Çerçevesi",
        interactive=False,
        style_function=lambda _: {
            "fillColor": "#e8eef2" if is_offline else "none",
            "color": "#0f2942",
            "weight": 3.2,
            "opacity": 1.0,
            "fillOpacity": 0.35 if is_offline else 0.0,
        },
    ).add_to(m)


def build_base_folium_map(basemap_mode: str, center=(41.12, 29.62), zoom=10, add_frame: bool = True) -> folium.Map:
    """
    Çevrimiçi altlık isteğe bağlıdır; 'OpenStreetMap' ile Karadeniz ve çevre ilçeler
    (Beykoz, Çekmeköy, Pendik, Kandıra) net görünür. 'Çevrimdışı' seçildiğinde hiçbir
    harici tile çağrısı yapılmadan tamamen yerel Şile sınır poligonu ve rasterlarla çalışır.
    """
    if basemap_mode == "Çevrimiçi: OpenStreetMap":
        m = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap", control_scale=True)
    elif basemap_mode == "Çevrimiçi: CartoDB Positron":
        m = folium.Map(location=center, zoom_start=zoom, tiles="CartoDB positron", control_scale=True)
    elif basemap_mode == "Çevrimiçi: Uydu (Esri World Imagery)":
        m = folium.Map(
            location=center,
            zoom_start=zoom,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery",
            control_scale=True,
        )
    else:
        m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True)

    if add_frame:
        add_sile_frame(m, basemap_mode)
    return m


# ---------------------------------------------------------------------------
# KENAR ÇUBUĞU (HER SAYFADA PROJE, EKİP, DANIŞMAN VE MODEL BİLGİSİ)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"### 🗺️ {STUDY_AREA}")
    st.caption(COURSE_INFO)
    st.markdown(f"**{ADVISOR}**")
    st.markdown("**Grup Üyeleri:**")
    for name, num in TEAM_MEMBERS:
        st.markdown(f"- {name} (`{num}`)")

    st.divider()
    st.markdown("#### ⚙️ Sistem & Harita Ayarları")
    basemap_mode = st.selectbox(
        "Altlık Harita Modu",
        [
            "Çevrimiçi: OpenStreetMap",
            "Çevrimiçi: Uydu (Esri World Imagery)",
            "Çevrimiçi: CartoDB Positron",
            "Çevrimdışı (Altlık Yok — Yerel Katmanlar)",
        ],
        help="OpenStreetMap modunda Karadeniz ve komşu ilçeler net görünür. Çevrimiçi altlık isteğe bağlıdır; sistem Çevrimdışı modda da tam çalışır.",
    )
    fair_threshold = st.slider(
        "Makul Fiyat Eşiği (±%)",
        min_value=5,
        max_value=30,
        value=15,
        step=1,
        help="İstenen fiyat tahminden bu orandan fazla düşükse 'Ucuz', yüksekse 'Pahalı', aradaysa 'Makul' etiketlenir.",
    )

    st.divider()
    meta_now = st.session_state.active_meta
    st.markdown("#### 🤖 Aktif Model Bilgisi")
    st.markdown(
        f"- **Model:** {meta_now['best_model']}\n"
        f"- **Sürüm:** `{meta_now['model_version']}`\n"
        f"- **Tarih:** {meta_now['trained_at']}\n"
        f"- **Eğitim Verisi:** {meta_now['n_samples']} parsel\n"
        f"- **Mekânsal CV R²:** `{meta_now['metrics']['r2']:.4f}`\n"
        f"- **RMSE:** `{meta_now['metrics']['rmse_tl_m2']:,.0f} TL/m²`\n"
        f"- **İlçe Medyanı:** `{st.session_state.active_median:,.0f} TL/m²`"
    )
    st.caption("🔒 Tüm hesaplamalar (tahmin, senaryo, yeniden eğitim) %100 yerel arka uçta çalışır; harici API çağrısı yapılmaz.")


# ---------------------------------------------------------------------------
# SABİT ÜST BAŞLIK + ZORUNLU UYARI NOTU (HER SAYFADA GÖRÜNÜR)
# ---------------------------------------------------------------------------
members_inline = " · ".join([f"{n} ({num})" for n, num in TEAM_MEMBERS])
st.markdown(
    f"""
    <div class="project-banner">
        <h2>{PROJECT_TITLE} — {STUDY_AREA}</h2>
        <p><strong>{COURSE_INFO}</strong> | <strong>{ADVISOR}</strong></p>
        <p><strong>Grup Üyeleri:</strong> {members_inline}</p>
    </div>
    <div class="disclaimer-box">{DISCLAIMER_TEXT}</div>
    """,
    unsafe_allow_html=True,
)

# Aktif ilan tablosunu mevcut modelle zenginleştir
enriched_df = enrich_listings_with_predictions(
    st.session_state.active_listings,
    st.session_state.active_model,
    st.session_state.active_meta["imar_medians"],
    st.session_state.active_median,
    threshold_pct=float(fair_threshold),
)

# ---------------------------------------------------------------------------
# ANA SEKMELER (PDF SAYFA 3'TEKİ TÜM 9 GEREKSİNİM)
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📍 Konum Değerleme & Makul Fiyat",
    "🔎 İlan Arama & Filtreleme",
    "🗺️ Fiyat Endeksi Haritası (Medyan=100)",
    "🧪 Senaryo Analizi (Emsal / Metro / Park)",
    "📤 Veri Yükleme & Model Güncelleme",
    "📊 Model Performansı & Veri Sözlüğü",
])


# ===========================================================================
# SEKME 1: HARİTADA KONUM TIKLAMA / İLAN SEÇME + ALICILAR İÇİN MAKUL FİYAT
# ===========================================================================
with tab1:
    st.subheader("📍 Haritada Konum Seçerek Anlık Değerleme ve Makul Fiyat Kontrolü")
    st.write(
        "Haritada **herhangi bir noktaya tıklayın** veya sağdaki listeden **mevcut bir ilan seçin**. "
        "Sistem hiçbir harici API çağırmadan yerel raster katmanlarından 17 mekânsal özniteliği okur, "
        "tahmini **TL/m²**, **Fiyat Endeksi (Medyan = 100)** ve **Makul Fiyat (±%15)** sonucunu hesaplar."
    )

    col_map, col_ctrl = st.columns([1.35, 1.0], gap="large")

    with col_ctrl:
        input_mode = st.radio(
            "Değerleme Yöntemi",
            ["Haritada Konum Tıkla / Koordinat Gir", "Mevcut İlan Listesinden Seç"],
            horizontal=True,
        )

        selected_listing_row = None
        if input_mode == "Mevcut İlan Listesinden Seç":
            options = [
                f"{r['parcel_id']} | {r['mahalle'].title()} | {r['imar_durumu']} | {int(r['m2'])} m² | {r['fiyat_tl']:,.0f} TL"
                for _, r in enriched_df.iterrows()
            ]
            pick_idx = st.selectbox("İlan Seçin", range(len(options)), format_func=lambda i: options[i])
            selected_listing_row = enriched_df.iloc[pick_idx]
            lat_val = float(selected_listing_row["latitude"])
            lon_val = float(selected_listing_row["longitude"])
            st.session_state.clicked_latlon = (lat_val, lon_val)
            def_imar = selected_listing_row["imar_durumu"]
            def_tapu = selected_listing_row["tapu_durumu"]
            def_m2 = float(selected_listing_row["m2"])
            def_emsal = float(selected_listing_row["kaks_emsal"])
            def_gabari = float(selected_listing_row["gabari"])
            def_asking = float(selected_listing_row["fiyat_tl"])
        else:
            lat_c, lon_c = st.session_state.clicked_latlon
            c_la, c_lo = st.columns(2)
            lat_val = c_la.number_input("Enlem (Latitude)", min_value=40.94, max_value=41.24, value=float(lat_c), format="%.5f", step=0.001)
            lon_val = c_lo.number_input("Boylam (Longitude)", min_value=29.30, max_value=29.96, value=float(lon_c), format="%.5f", step=0.001)
            st.session_state.clicked_latlon = (lat_val, lon_val)
            def_imar, def_tapu, def_m2, def_emsal, def_gabari, def_asking = (
                "konut", "mustakil tapulu", 500.0, 0.35, 6.50, 12000000.0
            )

        st.markdown("##### Parsel Özellikleri & İstenen Fiyat")
        c1, c2 = st.columns(2)
        imar_in = c1.selectbox(
            "İmar Durumu",
            IMAR_OPTIONS,
            index=IMAR_OPTIONS.index(def_imar) if def_imar in IMAR_OPTIONS else 0,
        )
        tapu_in = c2.selectbox(
            "Tapu Durumu",
            TAPU_OPTIONS,
            index=TAPU_OPTIONS.index(def_tapu) if def_tapu in TAPU_OPTIONS else 0,
        )
        c3, c4, c5 = st.columns(3)
        m2_in = c3.number_input("Parsel Alanı (m²)", min_value=20.0, max_value=100000.0, value=float(def_m2), step=50.0)
        emsal_in = c4.number_input("Kaks (Emsal)", min_value=0.05, max_value=3.0, value=float(min(max(def_emsal, 0.05), 3.0)), step=0.05)
        gabari_in = c5.number_input("Gabari (m)", min_value=3.0, max_value=20.0, value=float(min(max(def_gabari, 3.0), 20.0)), step=0.5)

        asking_price_tl = st.number_input(
            "Alıcı Kontrolü — Satıcının İstediği Toplam Fiyat (TL)",
            min_value=100000.0,
            max_value=500000000.0,
            value=float(max(def_asking, 100000.0)),
            step=250000.0,
            format="%.0f",
        )

    with col_map:
        m1 = build_base_folium_map(basemap_mode, center=(41.12, 29.62), zoom=10, add_frame=False)
        # Hafif şeffaf değer haritası (Şile dışı ve deniz tamamen şeffaf, altındaki harita görünür)
        overlay_uri = array_to_png_data_uri(st.session_state.active_pred_map, cmap_name="YlOrRd", alpha=0.48)
        folium.raster_layers.ImageOverlay(
            image=overlay_uri,
            bounds=grid["wgs_bounds"],
            name="Tahmini Arazi Değeri (TL/m²)",
            opacity=0.55,
            interactive=False,
        ).add_to(m1)
        # Şile ilçe çerçevesini rasterın üstüne çiz (tıklamayı engellemez)
        add_sile_frame(m1, basemap_mode)

        # Mevcut ilan noktaları (tıklanabilir popup)
        fg_pts = folium.FeatureGroup(name="İlan Noktaları (326)", show=True)
        for _, r in enriched_df.iterrows():
            col_dot = "#1b8a5a" if r["fiyat_durumu"] == "Ucuz" else ("#d62728" if r["fiyat_durumu"] == "Pahalı" else "#f0ad4e")
            popup_html = (
                f"<b>{r['parcel_id']} — {r['mahalle'].title()}</b><br>"
                f"İmar: {r['imar_durumu']} | {int(r['m2'])} m² | Emsal: {r['kaks_emsal']:.2f}<br>"
                f"İstenen: <b>{r['unit_tl_m2']:,.0f} TL/m²</b> ({r['fiyat_tl']:,.0f} TL)<br>"
                f"Tahmin: <b>{r['tahmin_tl_m2']:,.0f} TL/m²</b> (Endeks: {r['fiyat_endeksi']:.0f})<br>"
                f"Durum: <b>{r['fiyat_durumu']} ({r['fark_yuzde']:+.1f}%)</b>"
            )
            folium.CircleMarker(
                location=[r["latitude"], r["longitude"]],
                radius=4,
                color=col_dot,
                fill=True,
                fill_opacity=0.85,
                popup=folium.Popup(popup_html, max_width=280),
                tooltip=f"{r['mahalle'].title()} | {r['unit_tl_m2']:,.0f} TL/m² ({r['fiyat_durumu']})",
            ).add_to(fg_pts)
        fg_pts.add_to(m1)

        # Seçili konum işaretçisi
        folium.Marker(
            location=st.session_state.clicked_latlon,
            popup="Seçili Değerleme Konumu",
            tooltip="Seçili Konum",
            icon=folium.Icon(color="blue", icon="crosshairs", prefix="fa"),
        ).add_to(m1)
        folium.LayerControl(collapsed=True).add_to(m1)

        map_out = st_folium(m1, height=460, width=None, key="tab1_map")
        if map_out and map_out.get("last_clicked") and input_mode == "Haritada Konum Tıkla / Koordinat Gir":
            new_lat = round(float(map_out["last_clicked"]["lat"]), 5)
            new_lon = round(float(map_out["last_clicked"]["lng"]), 5)
            if (new_lat, new_lon) != st.session_state.clicked_latlon:
                st.session_state.clicked_latlon = (new_lat, new_lon)
                st.rerun()

    # Yerel öznitelik okuma & tahmin sonucu
    lat_use, lon_use = st.session_state.clicked_latlon
    local_feats, feat_err = sample_features_at_latlon(grid, lat_use, lon_use)

    if feat_err or local_feats is None:
        st.error(f"❌ {feat_err}")
    else:
        pred_res = predict_single_location(
            st.session_state.active_model,
            local_feats,
            imar_in,
            emsal_in,
            gabari_in,
            m2_in,
            tapu_in,
            st.session_state.active_median,
        )
        fair_res = evaluate_fair_price(asking_price_tl, m2_in, pred_res["pred_tl_m2"], threshold_pct=float(fair_threshold))

        st.markdown("---")
        st.markdown(f"### Değerleme Sonucu — {fair_res['badge']}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Tahmini Birim Değer", f"{pred_res['pred_tl_m2']:,.0f} TL/m²")
        k2.metric("Tahmini Toplam Değer", f"{pred_res['pred_total_tl']:,.0f} TL")
        k3.metric("Arazi Fiyat Endeksi", f"{pred_res['price_index']:.1f}", delta=f"{pred_res['price_index'] - 100:+.1f} (Medyan=100)")
        k4.metric("İstenen vs. Tahmin", f"{fair_res['asking_tl_m2']:,.0f} TL/m²", delta=f"{fair_res['diff_pct']:+.1f}% ({fair_res['label']})", delta_color="inverse")

        st.info(
            f"**Karar Özeti:** İstenen toplam **{asking_price_tl:,.0f} TL** ({fair_res['asking_tl_m2']:,.0f} TL/m²), "
            f"modelin tahmin ettiği **{pred_res['pred_total_tl']:,.0f} TL** ({pred_res['pred_tl_m2']:,.0f} TL/m²) "
            f"değerine göre **{fair_res['diff_total_tl']:+,.0f} TL ({fair_res['diff_pct']:+.1f}%)** fark göstermektedir. "
            f"±%{fair_threshold} eşiğine göre etiket: **{fair_res['label']}**."
        )

        with st.expander("📡 Bu Konum İçin Yerel Katmanlardan Hesaplanan 17 Mekânsal Öznitelik"):
            feat_table = pd.DataFrame([
                {"Öznitelik": k, "Değer": round(local_feats[k], 3)} for k in RASTER_COLS
            ])
            st.dataframe(feat_table, use_container_width=True, hide_index=True)

        # Tekil değerleme raporunu indir
        report_payload = {
            "proje": PROJECT_TITLE,
            "model_surumu": st.session_state.active_meta["model_version"],
            "model_tarihi": st.session_state.active_meta["trained_at"],
            "konum_wgs84": {"latitude": lat_use, "longitude": lon_use},
            "parsel_girdileri": {
                "imar_durumu": imar_in, "tapu_durumu": tapu_in,
                "m2": m2_in, "kaks_emsal": emsal_in, "gabari": gabari_in,
                "istenen_fiyat_tl": asking_price_tl,
            },
            "tahmin_ve_makul_fiyat": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in fair_res.items()},
            "fiyat_endeksi_medyan_100": round(pred_res["price_index"], 1),
            "not": "Yol gösterici tahmindir; resmî ekspertiz raporu değildir.",
        }
        dc1, dc2 = st.columns(2)
        dc1.download_button(
            "⬇️ Bu Konumun Değerleme Raporunu İndir (JSON)",
            data=json.dumps(report_payload, ensure_ascii=False, indent=2),
            file_name="sile_konum_degerleme_raporu.json",
            mime="application/json",
        )
        dc2.download_button(
            "⬇️ Bu Konumun Değerleme Raporunu İndir (CSV)",
            data=pd.DataFrame([{
                "latitude": lat_use, "longitude": lon_use, "imar_durumu": imar_in,
                "m2": m2_in, "kaks_emsal": emsal_in, "istenen_tl": asking_price_tl,
                "tahmin_tl_m2": round(pred_res["pred_tl_m2"], 2),
                "tahmin_toplam_tl": round(pred_res["pred_total_tl"], 0),
                "fiyat_endeksi": round(pred_res["price_index"], 1),
                "fark_yuzde": round(fair_res["diff_pct"], 1),
                "etiket": fair_res["label"],
            }]).to_csv(index=False),
            file_name="sile_konum_degerleme_raporu.csv",
            mime="text/csv",
        )


# ===========================================================================
# SEKME 2: BÜTÇE/ALAN/İMAR ARAMA + DEĞER SINIFI FİLTRELEME + İNDİRME
# ===========================================================================
with tab2:
    st.subheader("🔎 İlan Arama, Değer Sınıfı Filtreleme ve En Uygun Fırsatlar")

    f1, f2, f3 = st.columns(3)
    max_budget_val = float(enriched_df["fiyat_tl"].max())
    budget_range = f1.slider(
        "Bütçe Aralığı (Milyon TL)",
        min_value=0.0,
        max_value=round(max_budget_val / 1e6 + 1, 0),
        value=(0.0, min(35.0, round(max_budget_val / 1e6 + 1, 0))),
        step=0.5,
    )
    m2_range = f2.slider(
        "Parsel Alanı (m²)",
        min_value=0,
        max_value=int(enriched_df["m2"].max()),
        value=(0, min(5000, int(enriched_df["m2"].max()))),
        step=50,
    )
    imar_sel = f3.multiselect(
        "İmar Durumu",
        options=sorted(enriched_df["imar_durumu"].unique()),
        default=sorted(enriched_df["imar_durumu"].unique()),
    )

    f4, f5, f6 = st.columns(3)
    sinif_opts = ["Düşük (<10 bin)", "Orta (10–18 bin)", "Yüksek (18–30 bin)", "Çok Yüksek (>30 bin)"]
    deger_sel = f4.multiselect("Değer Sınıfı (Tahmini TL/m²)", options=sinif_opts, default=sinif_opts)
    durum_sel = f5.multiselect("Makul Fiyat Etiketi", options=["Ucuz", "Makul", "Pahalı"], default=["Ucuz", "Makul", "Pahalı"])
    tapu_sel = f6.multiselect("Tapu Durumu", options=sorted(enriched_df["tapu_durumu"].unique()), default=sorted(enriched_df["tapu_durumu"].unique()))

    filtered = enriched_df[
        (enriched_df["fiyat_tl"] >= budget_range[0] * 1e6)
        & (enriched_df["fiyat_tl"] <= budget_range[1] * 1e6)
        & (enriched_df["m2"] >= m2_range[0])
        & (enriched_df["m2"] <= m2_range[1])
        & (enriched_df["imar_durumu"].isin(imar_sel))
        & (enriched_df["deger_sinifi"].isin(deger_sel))
        & (enriched_df["fiyat_durumu"].isin(durum_sel))
        & (enriched_df["tapu_durumu"].isin(tapu_sel))
    ].sort_values("firsat_skoru", ascending=False).reset_index(drop=True)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Eşleşen İlan Sayısı", f"{len(filtered)} / {len(enriched_df)}")
    s2.metric("Ucuz (Fırsat) İlan", f"{(filtered['fiyat_durumu'] == 'Ucuz').sum()}")
    s3.metric("Ortalama Tahmin", f"{filtered['tahmin_tl_m2'].mean():,.0f} TL/m²" if len(filtered) else "-")
    s4.metric("En İyi Fırsat Avantajı", f"%{filtered['firsat_skoru'].max():.1f} ucuz" if len(filtered) else "-")

    if len(filtered) == 0:
        st.warning("Seçilen filtrelere uyan ilan bulunamadı. Bütçe veya alan aralığını genişletin.")
    else:
        col_m2, col_ch = st.columns([1.35, 1.0], gap="large")
        with col_m2:
            m2_map = build_base_folium_map(
                basemap_mode,
                center=(41.12, 29.62),
                zoom=10,
            )
            for idx, r in filtered.iterrows():
                is_top = idx < 10 and r["fiyat_durumu"] == "Ucuz"
                col_c = "#1b8a5a" if r["fiyat_durumu"] == "Ucuz" else ("#d62728" if r["fiyat_durumu"] == "Pahalı" else "#f0ad4e")
                popup_txt = (
                    f"<b>{r['parcel_id']} — {r['mahalle'].title()}</b><br>"
                    f"İmar: {r['imar_durumu']} | {int(r['m2'])} m²<br>"
                    f"İstenen: {r['fiyat_tl']:,.0f} TL ({r['unit_tl_m2']:,.0f} TL/m²)<br>"
                    f"Tahmin: {r['tahmin_toplam_tl']:,.0f} TL ({r['tahmin_tl_m2']:,.0f} TL/m²)<br>"
                    f"<b>{r['fiyat_durumu']} ({r['fark_yuzde']:+.1f}%)</b>"
                )
                folium.CircleMarker(
                    location=[r["latitude"], r["longitude"]],
                    radius=7 if is_top else 4.5,
                    color="#003d1f" if is_top else col_c,
                    fill=True,
                    fill_color=col_c,
                    fill_opacity=0.9,
                    popup=folium.Popup(popup_txt, max_width=270),
                    tooltip=f"#{idx+1} {r['mahalle'].title()} | {r['fiyat_durumu']} ({r['fark_yuzde']:+.1f}%)",
                ).add_to(m2_map)
            st_folium(m2_map, height=430, width=None, key="tab2_map")

        with col_ch:
            st.markdown("##### İmar Durumuna Göre Tahmini Değer (TL/m²)")
            fig_bar, ax_b = plt.subplots(figsize=(5.5, 4.2), dpi=120)
            imar_grp = filtered.groupby("imar_durumu")["tahmin_tl_m2"].median().sort_values()
            ax_b.barh(imar_grp.index, imar_grp.values, color="#1d4e6f")
            ax_b.set_xlabel("Medyan Tahmini Değer (TL/m²)")
            ax_b.grid(axis="x", alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_bar)
            plt.close(fig_bar)

        st.markdown("##### En Uygun Değerli Seçenekler (Fırsat Skoruna Göre Sıralı)")
        show_cols = [
            "parcel_id", "mahalle", "imar_durumu", "tapu_durumu", "m2", "kaks_emsal",
            "fiyat_tl", "unit_tl_m2", "tahmin_tl_m2", "fiyat_endeksi", "fark_yuzde",
            "fiyat_durumu", "deger_sinifi",
        ]
        st.dataframe(filtered[show_cols], use_container_width=True, hide_index=True)

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "⬇️ Filtrelenmiş Değerleme Sonuçlarını İndir (CSV)",
            data=filtered[show_cols + ["latitude", "longitude"]].to_csv(index=False),
            file_name="sile_filtrelenmis_ilan_degerleme.csv",
            mime="text/csv",
        )
        dl2.download_button(
            "⬇️ Filtrelenmiş Değerleme Sonuçlarını İndir (GeoJSON)",
            data=dataframe_to_geojson_str(filtered[show_cols + ["latitude", "longitude"]]),
            file_name="sile_filtrelenmis_ilan_degerleme.geojson",
            mime="application/geo+json",
        )


# ===========================================================================
# SEKME 3: ARAZİ DEĞERİ & FİYAT ENDEKSİ HARİTASI (MEDYAN = 100)
# ===========================================================================
with tab3:
    st.subheader("🗺️ Şile Arazi Değeri (TL/m²) ve Fiyat Endeksi Haritası (Medyan = 100)")
    med_val = st.session_state.active_median

    st.markdown(
        f"""
        <div class="legend-bar">
            <strong>Fiyat Endeksi Göstergesi (Çalışma Alanı Medyanı = 100 ≈ {med_val:,.0f} TL/m²):</strong>
            <span><span class="swatch" style="background:#1a9850;"></span>&lt; 75 (Çok Uygun)</span>
            <span><span class="swatch" style="background:#91cf60;"></span>75 – 90 (Uygun)</span>
            <span><span class="swatch" style="background:#ffffbf;border:1px solid #aaa;"></span>90 – 110 (Medyan Civarı)</span>
            <span><span class="swatch" style="background:#fc8d59;"></span>110 – 140 (Yüksek)</span>
            <span><span class="swatch" style="background:#d73027;"></span>&gt; 140 (Çok Yüksek)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_opt1, c_opt2 = st.columns(2)
    layer_choice = c_opt1.radio(
        "Görüntülenecek Harita Katmanı",
        ["Arazi Fiyat Endeksi (Medyan = 100)", "Tahmini Arazi Değeri (TL/m²)"],
        horizontal=True,
    )
    render_mode = c_opt2.radio(
        "Harita Motoru",
        ["Etkileşimli Web Haritası (Folium)", "Tam Çevrimdışı Harita (Matplotlib — İnternetsiz)"],
        horizontal=True,
    )

    if layer_choice.startswith("Arazi Fiyat"):
        arr_show = st.session_state.active_idx_map
        cmap_use = "RdYlGn_r"
        vcenter_use = 100.0
        cbar_lbl = f"Fiyat Endeksi (100 = {med_val:,.0f} TL/m²)"
    else:
        arr_show = st.session_state.active_pred_map
        cmap_use = "YlOrRd"
        vcenter_use = None
        cbar_lbl = "Tahmini Arazi Değeri (TL/m²)"

    if render_mode.startswith("Etkileşimli"):
        m3 = build_base_folium_map(basemap_mode, center=(41.12, 29.62), zoom=10, add_frame=False)
        uri3 = array_to_png_data_uri(arr_show, cmap_name=cmap_use, vcenter=vcenter_use, alpha=0.72)
        folium.raster_layers.ImageOverlay(
            image=uri3,
            bounds=grid["wgs_bounds"],
            name=layer_choice,
            opacity=0.75,
            interactive=False,
        ).add_to(m3)
        add_sile_frame(m3, basemap_mode)
        folium.LayerControl().add_to(m3)
        st_folium(m3, height=480, width=None, key="tab3_map")
    else:
        fig_off = render_offline_matplotlib_map(
            arr_show,
            grid,
            title=f"Şile {layer_choice} — Model {st.session_state.active_meta['model_version']}",
            cbar_label=cbar_lbl,
            cmap_name=cmap_use,
            vcenter=vcenter_use,
            points_df=enriched_df,
        )
        st.pyplot(fig_off)
        plt.close(fig_off)

    # Mahalle Bazlı Fiyat Endeksi Özeti
    st.markdown("#### 🏘️ Mahalle Bazlı Arazi Fiyat Endeksi (Çalışma Alanı Medyanı = 100)")
    mah_df = (
        enriched_df.groupby("mahalle")
        .agg(
            ilan_sayisi=("parcel_id", "count"),
            gercek_medyan_tl_m2=("unit_tl_m2", "median"),
            tahmin_medyan_tl_m2=("tahmin_tl_m2", "median"),
        )
        .reset_index()
    )
    mah_df["fiyat_endeksi_medyan_100"] = np.round((mah_df["tahmin_medyan_tl_m2"] / max(med_val, 1.0)) * 100.0, 1)
    mah_df = mah_df.sort_values("fiyat_endeksi_medyan_100", ascending=False).reset_index(drop=True)
    mah_df["gercek_medyan_tl_m2"] = mah_df["gercek_medyan_tl_m2"].round(0)
    mah_df["tahmin_medyan_tl_m2"] = mah_df["tahmin_medyan_tl_m2"].round(0)

    cm1, cm2 = st.columns([1.15, 1.0])
    with cm1:
        st.dataframe(mah_df, use_container_width=True, hide_index=True, height=340)
    with cm2:
        top_mah = mah_df.head(15).iloc[::-1]
        fig_m, ax_m = plt.subplots(figsize=(6, 4.4), dpi=120)
        colors_m = ["#d73027" if v >= 140 else ("#fc8d59" if v >= 110 else "#1a9850") for v in top_mah["fiyat_endeksi_medyan_100"]]
        ax_m.barh(top_mah["mahalle"].str.title(), top_mah["fiyat_endeksi_medyan_100"], color=colors_m)
        ax_m.axvline(100, color="#111111", linestyle="--", linewidth=1.2, label="İlçe Medyanı (100)")
        ax_m.set_xlabel("Fiyat Endeksi (Medyan = 100)")
        ax_m.set_title("En Yüksek Fiyat Endeksli İlk 15 Mahalle")
        ax_m.legend()
        plt.tight_layout()
        st.pyplot(fig_m)
        plt.close(fig_m)

    st.download_button(
        "⬇️ Mahalle Fiyat Endeksi Tablosunu İndir (CSV)",
        data=mah_df.to_csv(index=False),
        file_name="sile_mahalle_fiyat_endeksi.csv",
        mime="text/csv",
    )


# ===========================================================================
# SEKME 4: SENARYO ANALİZİ (EMSAL DEĞİŞTİRME + YENİ METRO / PARK EKLEME)
# ===========================================================================
with tab4:
    st.subheader("🧪 Planlama ve Yatırım Senaryoları (Emsal Değişimi & Yeni Altyapı/Park)")
    st.write(
        "Belediyeler, şehir plancıları ve yatırımcılar için **what-if (ne olursa?)** simülasyonları: "
        "imar/emsal değişikliğinin veya yeni bir metro istasyonu / park projesinin tahmin edilen "
        "arazi değerlerine etkisini yerel olarak hesaplayın."
    )

    scen_type = st.radio(
        "Senaryo Türü Seçin",
        [
            "🚇 Yeni Metro İstasyonu / Park / Tesis Ekleme Senaryosu",
            "🏗️ İmar & Emsal Değişikliği Senaryosu",
        ],
        horizontal=True,
    )

    if scen_type.startswith("🚇"):
        sc1, sc2 = st.columns([1.25, 1.0], gap="large")
        with sc2:
            fac_type = st.selectbox("Eklenecek Yeni Tesis Türü", list(FACILITY_TO_COL.keys()))
            preset = st.selectbox("Hazır Konum veya Haritada Tıklama", list(PRESET_SCENARIO_LOCATIONS.keys()))
            if PRESET_SCENARIO_LOCATIONS[preset] is not None:
                st.session_state.scenario_latlon = PRESET_SCENARIO_LOCATIONS[preset]

            sla, slo = st.session_state.scenario_latlon
            st.caption(
                f"Seçili Proje Konumu: **{sla:.5f} K, {slo:.5f} D** "
                "(Haritada başka bir noktaya tıklayarak değiştirebilirsiniz. Mevcut tesislerin uzak olduğu "
                "bölgelerde mesafe düşüşü daha büyük olduğundan değer değişimi daha belirgin görünür.)"
            )

            if st.button("🚀 Yeni Tesis Senaryosunu Çalıştır", type="primary", use_container_width=True):
                with st.spinner("Yerel UTM 35N mesafeleri güncelleniyor ve tüm Şile için değer değişimi hesaplanıyor..."):
                    res_fac = run_facility_scenario(
                        st.session_state.active_model,
                        grid,
                        st.session_state.active_listings,
                        st.session_state.active_meta["imar_medians"],
                        st.session_state.active_meta["reference_profile_for_mapping"],
                        st.session_state.active_pred_map,
                        sla,
                        slo,
                        fac_type,
                    )
                    res_fac["fac_type"] = fac_type
                    res_fac["fac_latlon"] = (sla, slo)
                    st.session_state.last_fac_scenario = res_fac

        with sc1:
            m4 = build_base_folium_map(basemap_mode, center=(41.12, 29.62), zoom=10, add_frame=False)
            if st.session_state.last_fac_scenario is not None:
                delta_arr = st.session_state.last_fac_scenario["delta_map"]
                max_abs = float(np.nanpercentile(np.abs(delta_arr[np.isfinite(delta_arr)]), 99)) if np.any(np.isfinite(delta_arr)) else 100.0
                max_abs = max(max_abs, 100.0)
                uri_d = array_to_png_data_uri(delta_arr, cmap_name="RdYlGn", vmin=-max_abs, vmax=max_abs, vcenter=0.0, alpha=0.75)
                folium.raster_layers.ImageOverlay(
                    image=uri_d,
                    bounds=grid["wgs_bounds"],
                    name="Değer Değişimi (Δ TL/m²)",
                    opacity=0.78,
                    interactive=False,
                ).add_to(m4)
            add_sile_frame(m4, basemap_mode)

            folium.Marker(
                location=st.session_state.scenario_latlon,
                popup=f"Yeni Proje: {fac_type}",
                tooltip="Yeni Tesis Konumu",
                icon=folium.Icon(color="purple", icon="star", prefix="fa"),
            ).add_to(m4)
            folium.LayerControl().add_to(m4)

            m4_out = st_folium(m4, height=400, width=None, key="tab4_fac_map")
            if m4_out and m4_out.get("last_clicked"):
                nl = (round(float(m4_out["last_clicked"]["lat"]), 5), round(float(m4_out["last_clicked"]["lng"]), 5))
                if nl != st.session_state.scenario_latlon:
                    st.session_state.scenario_latlon = nl
                    st.rerun()

        if st.session_state.last_fac_scenario is not None:
            rf = st.session_state.last_fac_scenario
            st.markdown(f"#### Senaryo Sonuçları — {rf['fac_type']}")
            mk1, mk2, mk3, mk4 = st.columns(4)
            mk1.metric("Etkilenen 90m Hücre", f"{rf['affected_pixels']:,}")
            mk2.metric("İlçe Geneli Ort. Değişim", f"{rf['mean_delta_tl_m2']:+,.1f} TL/m²")
            mk3.metric("Maks. Değer Artışı", f"{rf['max_delta_tl_m2']:+,.0f} TL/m²")
            mk4.metric("Yeni Medyan Değer", f"{rf['scen_median']:,.0f} TL/m²", delta=f"{rf['scen_median'] - st.session_state.active_median:+,.0f}")

            fx, fy = wgs84_to_utm35n(*rf["fac_latlon"])
            fig_sc = render_offline_matplotlib_map(
                rf["delta_map"],
                grid,
                title=f"Senaryo Değer Değişimi (Δ TL/m²) — {rf['fac_type']}",
                cbar_label="Değer Değişimi (Δ TL/m²)",
                cmap_name="RdYlGn",
                vcenter=0.0,
                highlight_xy=(fx, fy, rf["fac_type"]),
            )
            st.pyplot(fig_sc)
            plt.close(fig_sc)

            st.markdown("##### Mevcut İlanlar Üzerindeki Senaryo Etkisi (En Çok Artıştan Azalana)")
            st.dataframe(rf["impact_df"].head(25), use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Senaryo Etki Tablosunu İndir (CSV)",
                data=rf["impact_df"].to_csv(index=False),
                file_name="sile_senaryo_tesis_etkisi.csv",
                mime="text/csv",
            )

    else:
        # İmar / Emsal Değişikliği Senaryosu
        st.markdown("##### Mevcut Referans Profil vs. Yeni İmar/Emsal Senaryosu")
        zc1, zc2 = st.columns(2)
        with zc1:
            st.markdown("**Mevcut (Baz) Profil**")
            base_imar = st.selectbox("Baz İmar", IMAR_OPTIONS, index=0, key="z_b_imar")
            base_emsal = st.number_input("Baz Emsal", 0.05, 3.0, 0.30, 0.05, key="z_b_ems")
            base_gab = st.number_input("Baz Gabari (m)", 3.0, 20.0, 6.5, 0.5, key="z_b_gab")
            base_m2 = st.number_input("Parsel Alanı (m²)", 50.0, 50000.0, 500.0, 50.0, key="z_b_m2")
        with zc2:
            st.markdown("**Yeni (Senaryo) Profil**")
            new_imar = st.selectbox("Yeni İmar", IMAR_OPTIONS, index=0, key="z_n_imar")
            new_emsal = st.number_input("Yeni Emsal", 0.05, 3.0, 0.60, 0.05, key="z_n_ems")
            new_gab = st.number_input("Yeni Gabari (m)", 3.0, 20.0, 9.5, 0.5, key="z_n_gab")
            tapu_z = st.selectbox("Tapu Durumu", TAPU_OPTIONS, index=0, key="z_tapu")

        if st.button("🚀 Emsal / İmar Değişikliği Senaryosunu Çalıştır", type="primary"):
            with st.spinner("Tüm Şile ızgarası için önceki ve sonraki değerler hesaplanıyor..."):
                bp = {"imar_durumu": base_imar, "kaks_emsal": base_emsal, "gabari": base_gab, "m2": base_m2, "tapu_durumu": tapu_z}
                np_prof = {"imar_durumu": new_imar, "kaks_emsal": new_emsal, "gabari": new_gab, "m2": base_m2, "tapu_durumu": tapu_z}
                b_map, _, b_med = predict_full_grid(st.session_state.active_model, grid, bp)
                n_map, _, n_med = predict_full_grid(st.session_state.active_model, grid, np_prof)
                d_map = n_map - b_map
                st.session_state.last_zoning_scenario = {
                    "b_med": b_med, "n_med": n_med, "d_map": d_map,
                    "bp": bp, "np": np_prof,
                }

        if st.session_state.last_zoning_scenario is not None:
            zs = st.session_state.last_zoning_scenario
            diff_med = zs["n_med"] - zs["b_med"]
            pct_med = (diff_med / max(zs["b_med"], 1.0)) * 100.0
            zm1, zm2, zm3 = st.columns(3)
            zm1.metric("Baz Medyan Değer", f"{zs['b_med']:,.0f} TL/m²")
            zm2.metric("Senaryo Medyan Değer", f"{zs['n_med']:,.0f} TL/m²", delta=f"{diff_med:+,.0f} TL/m² ({pct_med:+.1f}%)")
            zm3.metric("500 m² Parsel Medyan Farkı", f"{diff_med * zs['bp']['m2']:+,.0f} TL")

            fig_z = render_offline_matplotlib_map(
                zs["d_map"],
                grid,
                title=f"Emsal/İmar Senaryosu Değer Değişimi ({zs['bp']['imar_durumu']} {zs['bp']['kaks_emsal']} → {zs['np']['imar_durumu']} {zs['np']['kaks_emsal']})",
                cbar_label="Değer Değişimi (Δ TL/m²)",
                cmap_name="RdYlGn",
                vcenter=0.0,
            )
            st.pyplot(fig_z)
            plt.close(fig_z)


# ===========================================================================
# SEKME 5: YENİ VERİ YÜKLEME (CSV/GeoJSON DOĞRULAMA) & MODELİ GÜNCELLEME
# ===========================================================================
with tab5:
    st.subheader("📤 Yeni Veri Yükleme (CSV / GeoJSON) ve Modeli Canlı Yeniden Eğitme")
    st.write(
        "Şablona uygun yeni ilan verilerini yükleyin; sistem sütunları ve Şile koordinat sınırlarını doğrular, "
        "eksik uzaktan algılama/OSM özniteliklerini **yerel arka uç katmanlarından otomatik hesaplar** ve "
        "modeli yeniden eğitip haritaları ve doğruluk metriklerini canlı olarak günceller."
    )

    st.markdown("##### 1. Örnek Şablonları İndirin")
    t1, t2 = st.columns(2)
    t1.download_button("📄 Örnek CSV Şablonu İndir", data=make_template_csv(), file_name="yeni_ilan_sablonu.csv", mime="text/csv")
    t2.download_button("🌐 Örnek GeoJSON Şablonu İndir", data=make_template_geojson(), file_name="yeni_ilan_sablonu.geojson", mime="application/geo+json")

    st.markdown("##### 2. Yeni Veri Dosyasını Yükleyin ve Doğrulayın")
    up_file = st.file_uploader("CSV veya GeoJSON dosyası seçin", type=["csv", "geojson", "json"])
    if up_file is not None:
        clean_new_df, errs, warns = validate_and_enrich_upload(
            up_file.getvalue(),
            up_file.name,
            grid,
            st.session_state.active_meta["imar_medians"],
        )
        for w_msg in warns:
            st.warning(f"⚠️ {w_msg}")
        if errs:
            st.error("❌ Doğrulama Hataları:\n" + "\n".join([f"- {e}" for e in errs]))
        if clean_new_df is not None and len(clean_new_df) > 0:
            st.session_state.uploaded_valid_df = clean_new_df
            st.success(f"✅ {len(clean_new_df)} adet geçerli yeni ilan doğrulandı ve yerel 17 öznitelikle zenginleştirildi!")
            st.dataframe(
                clean_new_df[["parcel_id", "mahalle", "imar_durumu", "m2", "unit_tl_m2", "latitude", "longitude", "ndvi_mean", "dist_cent", "dist_coas"]],
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("##### 3. Modeli Yeniden Eğit ve Haritaları Güncelle")
    new_cnt = len(st.session_state.uploaded_valid_df) if st.session_state.uploaded_valid_df is not None else 0
    rc1, rc2 = st.columns([1.0, 1.2])
    model_choice = rc1.selectbox("Yeniden Eğitim Modeli", ["LightGBM", "XGBoost", "Random Forest"])
    merge_mode = rc2.radio(
        "Eğitim Veri Kümesi",
        [f"Mevcut ({len(st.session_state.active_listings)}) + Yeni Yüklenen ({new_cnt})", f"Mevcut Veri ile Yeniden Eğit ({len(st.session_state.active_listings)})"],
        horizontal=True,
    )

    if st.button("🔄 Modeli Yeniden Eğit ve Haritaları Güncelle", type="primary"):
        if merge_mode.startswith("Mevcut (") and st.session_state.uploaded_valid_df is not None and new_cnt > 0:
            common_cols = [c for c in st.session_state.active_listings.columns if c in st.session_state.uploaded_valid_df.columns]
            combined = pd.concat(
                [st.session_state.active_listings[common_cols], st.session_state.uploaded_valid_df[common_cols]],
                ignore_index=True,
            )
        else:
            combined = st.session_state.active_listings.copy()

        with st.spinner("2.5 km Mekânsal Blok CV ile model yeniden eğitiliyor ve Şile haritası güncelleniyor..."):
            prev_m = st.session_state.active_meta
            upd = retrain_model_and_update_maps(combined, grid, model_choice, prev_m)

            st.session_state.active_model = upd["model"]
            st.session_state.active_meta = upd["metadata"]
            st.session_state.active_listings = combined
            st.session_state.active_pred_map = upd["pred_map"]
            st.session_state.active_idx_map = upd["index_map"]
            st.session_state.active_median = upd["median_tl_m2"]
            st.session_state.model_history.append({
                "Sürüm": upd["metadata"]["model_version"],
                "Tarih": upd["metadata"]["trained_at"],
                "Model": upd["metadata"]["best_model"],
                "Veri Sayısı": upd["metadata"]["n_samples"],
                "Mekânsal CV R²": upd["metadata"]["metrics"]["r2"],
                "RMSE (TL/m²)": upd["metadata"]["metrics"]["rmse_tl_m2"],
                "MAE (TL/m²)": upd["metadata"]["metrics"]["mae_tl_m2"],
                "Medyan (TL/m²)": round(upd["median_tl_m2"], 0),
            })

        st.success(
            f"✅ Model **{upd['metadata']['model_version']}** sürümüne güncellendi ({upd['metadata']['trained_at']})! "
            f"Tüm haritalar, fiyat endeksi ve tahmin sekmeleri yeni modelle güncellendi."
        )

    st.markdown("##### Güncelleme Öncesi ve Sonrası Model Doğruluğu & Sürüm Geçmişi")
    hist_df = pd.DataFrame(st.session_state.model_history)
    st.dataframe(hist_df, use_container_width=True, hide_index=True)

    if len(st.session_state.model_history) > 1:
        st.markdown("##### Güncellenmiş Arazi Fiyat Endeksi Haritası (Medyan = 100)")
        fig_upd = render_offline_matplotlib_map(
            st.session_state.active_idx_map,
            grid,
            title=f"Güncellenmiş Fiyat Endeksi — {st.session_state.active_meta['model_version']} ({st.session_state.active_meta['trained_at']})",
            cbar_label=f"Fiyat Endeksi (100 = {st.session_state.active_median:,.0f} TL/m²)",
            cmap_name="RdYlGn_r",
            vcenter=100.0,
        )
        st.pyplot(fig_upd)
        plt.close(fig_upd)

    st.download_button(
        "⬇️ Model Sürüm Geçmişini İndir (JSON)",
        data=json.dumps(st.session_state.model_history, ensure_ascii=False, indent=2),
        file_name="sile_model_surum_gecmisi.json",
        mime="application/json",
    )


# ===========================================================================
# SEKME 6: MODEL PERFORMANSI, SHAP, MORAN'S I / LISA & VERİ SÖZLÜĞÜ
# ===========================================================================
with tab6:
    st.subheader("📊 Model Karşılaştırması, SHAP Açıklaması ve Mekânsal Analizler")

    cmp_csv = PROJECT_ROOT / "models" / "model_karsilastirma.csv"
    if cmp_csv.exists():
        st.markdown("##### 1. Makine Öğrenmesi Modelleri Karşılaştırma Tablosu (2.5 km Mekânsal Blok CV)")
        cmp_df = pd.read_csv(cmp_csv)
        show_c = [c for c in cmp_df.columns if c != "En_Iyi_Parametreler"]
        st.dataframe(cmp_df[show_c], use_container_width=True, hide_index=True)

    fig_cols1, fig_cols2 = st.columns(2)
    p_cmp = PROJECT_ROOT / "outputs" / "figures" / "model_karsilastirma.png"
    p_gvt = PROJECT_ROOT / "outputs" / "figures" / "gercek_vs_tahmin.png"
    if p_cmp.exists():
        fig_cols1.image(str(p_cmp), caption="Model Karşılaştırması (R² ve RMSE)", use_container_width=True)
    if p_gvt.exists():
        fig_cols2.image(str(p_gvt), caption="En İyi Model: Gerçek vs. Tahmin", use_container_width=True)

    st.markdown("##### 2. SHAP Öznitelik Önemi ve Etki Yönü")
    sc_l, sc_r = st.columns(2)
    p_sb = PROJECT_ROOT / "outputs" / "figures" / "shap_importance_bar.png"
    p_sw = PROJECT_ROOT / "outputs" / "figures" / "shap_summary_beeswarm.png"
    if p_sb.exists():
        sc_l.image(str(p_sb), caption="SHAP Öznitelik Önemi (İlk 15)", use_container_width=True)
    if p_sw.exists():
        sc_r.image(str(p_sw), caption="SHAP Özet Grafiği (Etki Yönü)", use_container_width=True)

    st.markdown("##### 3. Mekânsal Özilişki (Global Moran's I & LISA) ve Blok CV")
    mc_l, mc_r = st.columns(2)
    p_mor = PROJECT_ROOT / "outputs" / "maps" / "moran_ve_lisa_haritasi.png"
    p_blk = PROJECT_ROOT / "outputs" / "figures" / "mekansal_bloklar.png"
    if p_mor.exists():
        mc_l.image(str(p_mor), caption="Global Moran's I ve LISA Küme Haritası", use_container_width=True)
    if p_blk.exists():
        mc_r.image(str(p_blk), caption="2.5 km × 2.5 km Mekânsal Blok Çapraz Doğrulama", use_container_width=True)

    dd_path = PROJECT_ROOT / "data" / "public" / "data_dictionary.md"
    if dd_path.exists():
        with st.expander("📖 Veri Sözlüğü (data_dictionary.md — Kaynaklar, Tarihler ve Çözünürlükler)"):
            st.markdown(dd_path.read_text(encoding="utf-8"))

    st.download_button(
        "⬇️ Tüm İlanların Güncel Değerleme Sonuçlarını İndir (CSV)",
        data=enriched_df.to_csv(index=False),
        file_name="sile_tum_degerleme_sonuclari.csv",
        mime="text/csv",
    )
