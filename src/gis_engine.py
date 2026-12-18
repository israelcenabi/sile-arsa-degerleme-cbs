"""
BSM419 / CME434 Coğrafi Bilgi Sistemleri Final Projesi — İstanbul / Şile Arsa Değerleme
Tamamen Yerel (API'siz) CBS ve Makine Öğrenmesi Arka Uç Motoru
"""
from __future__ import annotations

import base64
import io
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Proje dizini (app.py ile aynı kök)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Şile çalışma alanı sınırları (WGS84 doğrulama kutusu)
SILE_LAT_MIN, SILE_LAT_MAX = 40.94, 41.24
SILE_LON_MIN, SILE_LON_MAX = 29.30, 29.96

CAT_COLS = ["imar_durumu", "tapu_durumu"]
NUM_LISTING_COLS = ["kaks_emsal", "gabari", "m2"]
GEE_COLS = [
    "ndvi_mean", "ndbi_mean", "mndwi_mean", "viirs_ntl",
    "elevation", "slope", "built_sh", "forest_sh", "built_chg",
]
OSM_COLS = [
    "dist_cent", "dist_road", "dist_tran", "dist_schl",
    "dist_hosp", "dist_park", "dist_coas", "dist_rivr",
]
NUM_COLS = NUM_LISTING_COLS + GEE_COLS + OSM_COLS
FEATURE_COLS = CAT_COLS + NUM_COLS
RASTER_COLS = GEE_COLS + OSM_COLS

IMAR_OPTIONS = [
    "konut", "villa", "tarla", "turizm+konut", "turizm",
    "ticari+konut", "bahçe", "turizm+ticari", "ticari", "sanayi", "arazi",
]
TAPU_OPTIONS = ["mustakil tapulu", "hisseli tapu"]

FACILITY_TO_COL = {
    "Yeni Metro / Toplu Taşıma İstasyonu": "dist_tran",
    "Yeni Park / Rekreasyon Alanı": "dist_park",
    "Yeni Hastane / Sağlık Tesisi": "dist_hosp",
    "Yeni Okul": "dist_schl",
    "Yeni Ana Yol Bağlantısı": "dist_road",
}

PRESET_SCENARIO_LOCATIONS = {
    "Özel (Haritada Tıklanan Konum)": None,
    "Kabakoz / Akçakese — Yeni Metro & Aktarma İstasyonu (41.1560, 29.7010)": (41.1560, 29.7010),
    "Kızılcaköy — Yeni Metro İstasyonu (41.1545, 29.5370)": (41.1545, 29.5370),
    "Teke / Yazımanayır — Yeni Bölge Kent Parkı (41.0720, 29.6750)": (41.0720, 29.6750),
    "Ulupelit / Kervansaray — Yeni Bölge Parkı & Hastane (41.0800, 29.4900)": (41.0800, 29.4900),
    "Ağva / Geredeli — Yeni Sağlık & Ulaşım Merkezi (41.1000, 29.8650)": (41.1000, 29.8650),
}


# ---------------------------------------------------------------------------
# 1. PROJEKSİYON DÖNÜŞÜMLERİ (WGS84 <-> UTM Zone 35N / EPSG:32635)
#    Harici GDAL/pyproj gerekmeden < 1 mm doğrulukta saf matematiksel dönüşüm
# ---------------------------------------------------------------------------
def wgs84_to_utm35n(lat_deg: float, lon_deg: float) -> Tuple[float, float]:
    a = 6378137.0
    f = 1.0 / 298.257223563
    k0 = 0.9996
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)

    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    lon0 = math.radians(27.0)  # UTM 35N merkez meridyeni

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    tan_lat = math.tan(lat)

    N = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    T = tan_lat * tan_lat
    C = ep2 * cos_lat * cos_lat
    A = cos_lat * (lon - lon0)

    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0) * lat
        - (3.0 * e2 / 8.0 + 3.0 * e2**2 / 32.0 + 45.0 * e2**3 / 1024.0) * math.sin(2.0 * lat)
        + (15.0 * e2**2 / 256.0 + 45.0 * e2**3 / 1024.0) * math.sin(4.0 * lat)
        - (35.0 * e2**3 / 3072.0) * math.sin(6.0 * lat)
    )

    x = 500000.0 + k0 * N * (
        A
        + (1.0 - T + C) * A**3 / 6.0
        + (5.0 - 18.0 * T + T**2 + 72.0 * C - 58.0 * ep2) * A**5 / 120.0
    )
    y = k0 * (
        M
        + N * tan_lat * (
            A**2 / 2.0
            + (5.0 - T + 9.0 * C + 4.0 * C**2) * A**4 / 24.0
            + (61.0 - 58.0 * T + T**2 + 600.0 * C - 330.0 * ep2) * A**6 / 720.0
        )
    )
    return float(x), float(y)


def utm35n_to_wgs84(x: float, y: float) -> Tuple[float, float]:
    a = 6378137.0
    f = 1.0 / 298.257223563
    k0 = 0.9996
    e2 = f * (2.0 - f)
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    ep2 = e2 / (1.0 - e2)

    x_adj = x - 500000.0
    M = y / k0
    mu = M / (a * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0))

    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * math.sin(8.0 * mu)
    )

    sin_p = math.sin(phi1)
    cos_p = math.cos(phi1)
    tan_p = math.tan(phi1)
    N1 = a / math.sqrt(1.0 - e2 * sin_p * sin_p)
    T1 = tan_p * tan_p
    C1 = ep2 * cos_p * cos_p
    R1 = a * (1.0 - e2) / ((1.0 - e2 * sin_p * sin_p) ** 1.5)
    D = x_adj / (N1 * k0)

    lat = phi1 - (N1 * tan_p / R1) * (
        D**2 / 2.0
        - (5.0 + 3.0 * T1 + 10.0 * C1 - 4.0 * C1**2 - 9.0 * ep2) * D**4 / 24.0
        + (61.0 + 90.0 * T1 + 298.0 * C1 + 45.0 * T1**2 - 252.0 * ep2 - 3.0 * C1**2) * D**6 / 720.0
    )
    lon = math.radians(27.0) + (
        D
        - (1.0 + 2.0 * T1 + C1) * D**3 / 6.0
        + (5.0 - 2.0 * C1 + 28.0 * T1 - 3.0 * C1**2 + 8.0 * ep2 + 24.0 * T1**2) * D**5 / 120.0
    ) / cos_p
    return math.degrees(lat), math.degrees(lon)


# ---------------------------------------------------------------------------
# 2. YEREL KATMAN, VERİ VE MODEL YÜKLEYİCİLERİ
# ---------------------------------------------------------------------------
def load_offline_grid() -> Dict[str, Any]:
    npz_path = PROJECT_ROOT / "data" / "app_layers" / "sile_offline_grid_90m.npz"
    data = np.load(npz_path, allow_pickle=False)
    features = data["features"].astype(np.float32)
    band_names = [str(b) for b in data["band_names"]]
    valid_mask = data["valid_mask"].astype(bool)
    pred_tl_m2 = data["pred_tl_m2"].astype(np.float32)
    price_index = data["price_index"].astype(np.float32)
    origin_x = float(data["origin_x"])
    origin_y = float(data["origin_y"])
    cell_size = float(data["cell_size"])

    H, W = valid_mask.shape
    # WGS84 köşe sınırları (Folium ImageOverlay için)
    lat_nw, lon_nw = utm35n_to_wgs84(origin_x, origin_y)
    lat_se, lon_se = utm35n_to_wgs84(origin_x + W * cell_size, origin_y - H * cell_size)
    lat_ne, lon_ne = utm35n_to_wgs84(origin_x + W * cell_size, origin_y)
    lat_sw, lon_sw = utm35n_to_wgs84(origin_x, origin_y - H * cell_size)
    wgs_bounds = [
        [min(lat_sw, lat_se), min(lon_nw, lon_sw)],
        [max(lat_nw, lat_ne), max(lon_ne, lon_se)],
    ]

    return {
        "features": features,
        "band_names": band_names,
        "valid_mask": valid_mask,
        "pred_tl_m2": pred_tl_m2,
        "price_index": price_index,
        "origin_x": origin_x,
        "origin_y": origin_y,
        "cell_size": cell_size,
        "height": H,
        "width": W,
        "wgs_bounds": wgs_bounds,
    }


def load_boundary_geojson() -> Dict[str, Any]:
    gj_path = PROJECT_ROOT / "data" / "app_layers" / "sile_boundary_wgs84.geojson"
    with open(gj_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_public_listings() -> pd.DataFrame:
    csv_path = PROJECT_ROOT / "data" / "public" / "regression_dataset_public.csv"
    df = pd.read_csv(csv_path)
    df["imar_durumu"] = df["imar_durumu"].astype(str).str.strip().str.lower()
    df["tapu_durumu"] = df["tapu_durumu"].astype(str).str.strip().str.lower()
    df["mahalle"] = df["mahalle"].astype(str).str.strip().str.lower()
    df["fiyat_tl"] = (df["unit_tl_m2"] * df["m2"]).round(0)
    return df


def _rebuild_best_model_from_metadata(meta: Dict[str, Any]) -> Any:
    """
    scikit-learn sürüm farkı nedeniyle .pkl açılamazsa, model_metadata.json içindeki
    kazanan hiperparametrelerle birebir aynı LightGBM/XGBoost/RF pipeline'ını
    yerel veriden (~0.5 sn) yeniden kurup eğitir.
    """
    import lightgbm as lgb

    best_params = {
        "subsample": 1.0,
        "reg_lambda": 3.0,
        "reg_alpha": 0.1,
        "num_leaves": 31,
        "n_estimators": 400,
        "min_child_samples": 5,
        "max_depth": 8,
        "learning_rate": 0.02,
        "colsample_bytree": 0.8,
    }
    comp = meta.get("all_models_comparison") or []
    if comp and isinstance(comp[0].get("En_Iyi_Parametreler"), str):
        try:
            parsed = json.loads(comp[0]["En_Iyi_Parametreler"])
            if isinstance(parsed, dict):
                best_params.update(parsed)
        except Exception:
            pass

    reg = lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1, **best_params)
    prep = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    pipe = Pipeline([
        ("prep", prep),
        ("model", TransformedTargetRegressor(
            regressor=reg,
            func=np.log1p,
            inverse_func=np.expm1,
        )),
    ])

    df_pub = fill_imar_medians(load_public_listings(), meta["imar_medians"])
    pipe.fit(df_pub[FEATURE_COLS], df_pub["unit_tl_m2"].astype(float))
    return pipe


def load_model_and_metadata() -> Tuple[Any, Dict[str, Any]]:
    model_path = PROJECT_ROOT / "models" / "best_model.pkl"
    meta_path = PROJECT_ROOT / "models" / "model_metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    try:
        model = joblib.load(model_path)
    except Exception:
        # Farklı scikit-learn sürümünde kaydedilmiş .pkl için otomatik uyumlu yeniden kurulum
        model = _rebuild_best_model_from_metadata(meta)
        try:
            joblib.dump(model, model_path)
        except Exception:
            pass
    return model, meta


def fill_imar_medians(df: pd.DataFrame, imar_medians: Dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    for col in ["kaks_emsal", "gabari"]:
        if col in out.columns and col in imar_medians:
            by_imar = imar_medians[col]["by_imar"]
            gmed = imar_medians[col]["global_median"]
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out[col] = out[col].fillna(out["imar_durumu"].map(by_imar)).fillna(gmed)
    return out


# ---------------------------------------------------------------------------
# 3. HERHANGİ BİR KONUMDA YEREL ÖZNİTELİK OKUMA & TAHMİN
# ---------------------------------------------------------------------------
def sample_features_at_latlon(
    grid: Dict[str, Any], lat: float, lon: float, search_radius_px: int = 3
) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    """
    Verilen (lat, lon) için harici API çağırmadan yerel 17-bantlı ızgaradan
    tüm uzaktan algılama ve erişilebilirlik özniteliklerini okur.
    """
    x, y = wgs84_to_utm35n(lat, lon)
    col = int((x - grid["origin_x"]) / grid["cell_size"])
    row = int((grid["origin_y"] - y) / grid["cell_size"])
    H, W = grid["height"], grid["width"]

    if row < 0 or row >= H or col < 0 or col >= W:
        return None, "Seçilen konum Şile çalışma alanı sınırlarının dışındadır."

    target_r, target_c = row, col
    if not grid["valid_mask"][row, col]:
        # Sınır kenarındaki küçük sapmalar için yakın geçerli kara pikselini kontrol et
        found = False
        best_dist = 1e9
        for dr in range(-search_radius_px, search_radius_px + 1):
            for dc in range(-search_radius_px, search_radius_px + 1):
                nr, nc = row + dr, col + dc
                if 0 <= nr < H and 0 <= nc < W and grid["valid_mask"][nr, nc]:
                    d = dr * dr + dc * dc
                    if d < best_dist:
                        best_dist = d
                        target_r, target_c = nr, nc
                        found = True
        if not found:
            return None, "Seçilen nokta Karadeniz veya Şile ilçe sınırı dışında kalmaktadır. Lütfen Şile kara sınırları içinden bir nokta seçin."

    feats = {
        name: float(grid["features"][i, target_r, target_c])
        for i, name in enumerate(grid["band_names"])
    }
    feats["x"] = x
    feats["y"] = y
    return feats, None


def predict_single_location(
    model: Any,
    local_feats: Dict[str, float],
    imar_durumu: str,
    kaks_emsal: float,
    gabari: float,
    m2: float,
    tapu_durumu: str,
    study_median_tl_m2: float,
) -> Dict[str, float]:
    row = {
        "imar_durumu": str(imar_durumu).strip().lower(),
        "tapu_durumu": str(tapu_durumu).strip().lower(),
        "kaks_emsal": float(kaks_emsal),
        "gabari": float(gabari),
        "m2": float(m2),
    }
    for c in RASTER_COLS:
        row[c] = float(local_feats[c])

    X_one = pd.DataFrame([row])[FEATURE_COLS]
    pred_m2 = float(np.clip(model.predict(X_one)[0], 0.0, None))
    pred_total = pred_m2 * float(m2)
    price_index = (pred_m2 / max(study_median_tl_m2, 1.0)) * 100.0
    return {
        "pred_tl_m2": pred_m2,
        "pred_total_tl": pred_total,
        "price_index": price_index,
    }


def evaluate_fair_price(
    asking_total_tl: float, m2: float, pred_tl_m2: float, threshold_pct: float = 15.0
) -> Dict[str, Any]:
    asking_m2 = asking_total_tl / max(m2, 1e-6)
    pred_total = pred_tl_m2 * m2
    diff_tl_m2 = asking_m2 - pred_tl_m2
    diff_total_tl = asking_total_tl - pred_total
    diff_pct = (diff_tl_m2 / max(pred_tl_m2, 1.0)) * 100.0

    if diff_pct < -threshold_pct:
        label = "Ucuz"
        color = "#1b8a5a"
        badge = "🟢 UCUZ (Fırsat)"
    elif diff_pct > threshold_pct:
        label = "Pahalı"
        color = "#d62728"
        badge = "🔴 PAHALI (Yüksek Fiyatlı)"
    else:
        label = "Makul"
        color = "#d9822b"
        badge = "🟡 MAKUL (Piyasa Değerinde)"

    return {
        "asking_tl_m2": asking_m2,
        "pred_tl_m2": pred_tl_m2,
        "pred_total_tl": pred_total,
        "diff_tl_m2": diff_tl_m2,
        "diff_total_tl": diff_total_tl,
        "diff_pct": diff_pct,
        "label": label,
        "badge": badge,
        "color": color,
    }


def enrich_listings_with_predictions(
    df: pd.DataFrame, model: Any, imar_medians: Dict[str, Any], study_median: float, threshold_pct: float = 15.0
) -> pd.DataFrame:
    out = fill_imar_medians(df, imar_medians)
    preds = np.clip(model.predict(out[FEATURE_COLS]), 0.0, None)
    out["tahmin_tl_m2"] = np.round(preds, 2)
    out["tahmin_toplam_tl"] = np.round(out["tahmin_tl_m2"] * out["m2"], 0)
    out["fiyat_endeksi"] = np.round((out["tahmin_tl_m2"] / max(study_median, 1.0)) * 100.0, 1)
    out["fark_yuzde"] = np.round(((out["unit_tl_m2"] - out["tahmin_tl_m2"]) / np.clip(out["tahmin_tl_m2"], 1.0, None)) * 100.0, 1)
    # Alıcı avantajı: negatif fark = ucuz (daha yüksek fırsat skoru)
    out["firsat_skoru"] = np.round(-out["fark_yuzde"], 1)

    def _lbl(pct):
        if pct < -threshold_pct:
            return "Ucuz"
        if pct > threshold_pct:
            return "Pahalı"
        return "Makul"

    out["fiyat_durumu"] = out["fark_yuzde"].apply(_lbl)

    # Değer sınıfı (çeyreklik / anlamlı bantlar)
    bins = [0, 10000, 18000, 30000, float("inf")]
    labels = ["Düşük (<10 bin)", "Orta (10–18 bin)", "Yüksek (18–30 bin)", "Çok Yüksek (>30 bin)"]
    out["deger_sinifi"] = pd.cut(out["tahmin_tl_m2"], bins=bins, labels=labels, include_lowest=True).astype(str)
    return out


# ---------------------------------------------------------------------------
# 4. TÜM ŞİLE IZGARASI TAHMİNİ & SENARYO MOTORU (YEREL, ~1.5-3 sn)
# ---------------------------------------------------------------------------
def predict_full_grid(
    model: Any,
    grid: Dict[str, Any],
    ref_profile: Dict[str, Any],
    override_band: Optional[Tuple[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    90 m Şile ızgarasındaki tüm geçerli pikseller için TL/m² ve Fiyat Endeksi (Medyan=100) üretir.
    override_band: (band_name, yeni_2d_dizi) verilirse o katman senaryo için anlık değiştirilir.
    """
    valid = grid["valid_mask"]
    ys, xs = np.where(valid)
    n = len(ys)

    data_dict: Dict[str, Any] = {
        "imar_durumu": [str(ref_profile["imar_durumu"]).lower()] * n,
        "tapu_durumu": [str(ref_profile["tapu_durumu"]).lower()] * n,
        "kaks_emsal": np.full(n, float(ref_profile["kaks_emsal"]), dtype=np.float32),
        "gabari": np.full(n, float(ref_profile["gabari"]), dtype=np.float32),
        "m2": np.full(n, float(ref_profile["m2"]), dtype=np.float32),
    }

    ov_name = override_band[0] if override_band is not None else None
    ov_arr = override_band[1] if override_band is not None else None

    for b_idx, col in enumerate(grid["band_names"]):
        if col == ov_name and ov_arr is not None:
            data_dict[col] = ov_arr[ys, xs].astype(np.float32)
        else:
            data_dict[col] = grid["features"][b_idx, ys, xs].astype(np.float32)

    X_grid = pd.DataFrame(data_dict)[FEATURE_COLS]
    preds = np.clip(model.predict(X_grid), 0.0, None).astype(np.float32)

    pred_map = np.full(valid.shape, np.nan, dtype=np.float32)
    pred_map[ys, xs] = preds
    med = float(np.median(preds))
    idx_map = np.full(valid.shape, np.nan, dtype=np.float32)
    idx_map[ys, xs] = (preds / max(med, 1.0)) * 100.0
    return pred_map, idx_map, med


def run_facility_scenario(
    model: Any,
    grid: Dict[str, Any],
    listings_df: pd.DataFrame,
    imar_medians: Dict[str, Any],
    ref_profile: Dict[str, Any],
    base_pred_map: np.ndarray,
    fac_lat: float,
    fac_lon: float,
    facility_label: str,
) -> Dict[str, Any]:
    """
    Haritada seçilen konuma yeni bir metro istasyonu / park / hastane / okul / yol
    eklendiğinde yerel UTM 35N Öklid mesafelerini güncelleyip değer değişimini hesaplar.
    """
    target_col = FACILITY_TO_COL[facility_label]
    fac_x, fac_y = wgs84_to_utm35n(fac_lat, fac_lon)

    H, W = grid["height"], grid["width"]
    col_x = grid["origin_x"] + (np.arange(W, dtype=np.float64) + 0.5) * grid["cell_size"]
    row_y = grid["origin_y"] - (np.arange(H, dtype=np.float64) + 0.5) * grid["cell_size"]
    XX, YY = np.meshgrid(col_x, row_y)
    dist_new_grid = np.hypot(XX - fac_x, YY - fac_y).astype(np.float32)

    b_idx = grid["band_names"].index(target_col)
    old_dist_grid = grid["features"][b_idx]
    updated_dist_grid = np.minimum(old_dist_grid, dist_new_grid)

    scen_pred_map, scen_idx_map, scen_med = predict_full_grid(
        model, grid, ref_profile, override_band=(target_col, updated_dist_grid)
    )
    delta_map = scen_pred_map - base_pred_map
    pct_map = np.where(base_pred_map > 0, (delta_map / base_pred_map) * 100.0, np.nan)

    # Mevcut ilan noktaları üzerindeki etki
    df_base = fill_imar_medians(listings_df, imar_medians)
    base_pts = np.clip(model.predict(df_base[FEATURE_COLS]), 0.0, None)

    df_scen = df_base.copy()
    dist_new_pts = np.hypot(df_scen["x"].values - fac_x, df_scen["y"].values - fac_y)
    df_scen[target_col] = np.minimum(df_scen[target_col].values, dist_new_pts)
    scen_pts = np.clip(model.predict(df_scen[FEATURE_COLS]), 0.0, None)

    impact_df = df_base[["parcel_id", "mahalle", "imar_durumu", "m2", "latitude", "longitude"]].copy()
    impact_df["onceki_mesafe_m"] = np.round(df_base[target_col].values, 1)
    impact_df["yeni_mesafe_m"] = np.round(df_scen[target_col].values, 1)
    impact_df["onceki_tahmin_tl_m2"] = np.round(base_pts, 1)
    impact_df["yeni_tahmin_tl_m2"] = np.round(scen_pts, 1)
    impact_df["degisim_tl_m2"] = np.round(scen_pts - base_pts, 1)
    impact_df["degisim_yuzde"] = np.round(((scen_pts - base_pts) / np.clip(base_pts, 1.0, None)) * 100.0, 2)
    impact_df = impact_df.sort_values("degisim_tl_m2", ascending=False).reset_index(drop=True)

    valid_delta = delta_map[np.isfinite(delta_map)]
    affected_pixels = int(np.sum(np.abs(valid_delta) >= 50.0))

    return {
        "target_col": target_col,
        "scen_pred_map": scen_pred_map,
        "scen_idx_map": scen_idx_map,
        "scen_median": scen_med,
        "delta_map": delta_map,
        "pct_map": pct_map,
        "impact_df": impact_df,
        "affected_pixels": affected_pixels,
        "mean_delta_tl_m2": float(np.nanmean(valid_delta)),
        "max_delta_tl_m2": float(np.nanmax(valid_delta)),
        "min_delta_tl_m2": float(np.nanmin(valid_delta)),
    }


# ---------------------------------------------------------------------------
# 5. YENİ VERİ YÜKLEME DOĞRULAMA & YEREL ÖZNİTELİK HESAPLAMA (CSV / GeoJSON)
# ---------------------------------------------------------------------------
def make_template_csv() -> str:
    sample = pd.DataFrame([
        {
            "parcel_id": "YENI_001",
            "latitude": 41.1685,
            "longitude": 29.6220,
            "imar_durumu": "konut",
            "m2": 500,
            "fiyat_tl": 18500000,
            "kaks_emsal": 0.40,
            "gabari": 6.5,
            "tapu_durumu": "mustakil tapulu",
            "mahalle": "balibey",
        },
        {
            "parcel_id": "YENI_002",
            "latitude": 41.1355,
            "longitude": 29.8485,
            "imar_durumu": "villa",
            "m2": 750,
            "fiyat_tl": 19500000,
            "kaks_emsal": 0.35,
            "gabari": 6.5,
            "tapu_durumu": "mustakil tapulu",
            "mahalle": "ağva merkez",
        },
    ])
    return sample.to_csv(index=False)


def make_template_geojson() -> str:
    gj = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [29.6220, 41.1685]},
                "properties": {
                    "parcel_id": "YENI_001",
                    "imar_durumu": "konut",
                    "m2": 500,
                    "fiyat_tl": 18500000,
                    "kaks_emsal": 0.40,
                    "gabari": 6.5,
                    "tapu_durumu": "mustakil tapulu",
                    "mahalle": "balibey",
                },
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [29.8485, 41.1355]},
                "properties": {
                    "parcel_id": "YENI_002",
                    "imar_durumu": "villa",
                    "m2": 750,
                    "fiyat_tl": 19500000,
                    "kaks_emsal": 0.35,
                    "gabari": 6.5,
                    "tapu_durumu": "mustakil tapulu",
                    "mahalle": "ağva merkez",
                },
            },
        ],
    }
    return json.dumps(gj, ensure_ascii=False, indent=2)


def validate_and_enrich_upload(
    file_bytes: bytes, filename: str, grid: Dict[str, Any], imar_medians: Dict[str, Any]
) -> Tuple[Optional[pd.DataFrame], List[str], List[str]]:
    """
    Yüklenen CSV veya GeoJSON dosyasını şablona göre doğrular.
    Eksik olan 17 GEE/OSM özniteliğini yerel ızgaradan otomatik hesaplar.
    Dönüş: (temiz_df veya None, hatalar_listesi, uyarilar_listesi)
    """
    errors: List[str] = []
    warnings_list: List[str] = []

    fname = filename.lower()
    try:
        if fname.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python", encoding="utf-8-sig")
            df.columns = [str(c).strip() for c in df.columns]
        elif fname.endswith(".geojson") or fname.endswith(".json"):
            gj = json.loads(file_bytes.decode("utf-8-sig"))
            if gj.get("type") != "FeatureCollection" or not isinstance(gj.get("features"), list):
                return None, ["GeoJSON dosyası geçerli bir 'FeatureCollection' yapısında değil."], []
            rows = []
            for idx, ft in enumerate(gj["features"], start=1):
                props = dict(ft.get("properties") or {})
                geom = ft.get("geometry") or {}
                if geom.get("type") == "Point" and isinstance(geom.get("coordinates"), list) and len(geom["coordinates"]) >= 2:
                    props.setdefault("longitude", geom["coordinates"][0])
                    props.setdefault("latitude", geom["coordinates"][1])
                else:
                    errors.append(f"Satır {idx}: Geometri tipi 'Point' değil veya koordinat eksik.")
                rows.append(props)
            df = pd.DataFrame(rows)
        else:
            return None, ["Desteklenmeyen dosya biçimi. Lütfen yalnızca .csv veya .geojson yükleyin."], []
    except Exception as exc:
        return None, [f"Dosya okunamadı: {exc}"], []

    if df.empty:
        return None, ["Yüklenen dosya boş (0 satır)."], []

    # Gizlilik koruması: URL veya ilan_no varsa otomatik çıkar ve uyar
    for priv_col in ["url", "URL", "ilan_no", "ILAN_NO", "telefon", "satici"]:
        if priv_col in df.columns:
            df = df.drop(columns=[priv_col])
            warnings_list.append(f"Gizlilik kuralı gereği '{priv_col}' sütunu otomatik olarak kaldırıldı.")

    # Zorunlu sütun kontrolü
    required_base = ["latitude", "longitude", "imar_durumu", "m2"]
    missing_base = [c for c in required_base if c not in df.columns]
    if missing_base:
        errors.append(f"Eksik zorunlu sütun(lar): {', '.join(missing_base)}")

    has_price = ("unit_tl_m2" in df.columns) or ("fiyat_tl" in df.columns) or ("fiyat" in df.columns)
    if not has_price:
        errors.append("Fiyat bilgisi eksik: 'unit_tl_m2' veya 'fiyat_tl' sütunlarından en az biri bulunmalıdır.")

    if errors:
        return None, errors, warnings_list

    # Sayısal dönüşümler ve satır bazlı doğrulama
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["m2"] = pd.to_numeric(df["m2"], errors="coerce")

    if "unit_tl_m2" in df.columns:
        df["unit_tl_m2"] = pd.to_numeric(df["unit_tl_m2"], errors="coerce")
    else:
        pcol = "fiyat_tl" if "fiyat_tl" in df.columns else "fiyat"
        df["fiyat_tl"] = pd.to_numeric(df[pcol], errors="coerce")
        df["unit_tl_m2"] = df["fiyat_tl"] / df["m2"]

    if "fiyat_tl" not in df.columns:
        df["fiyat_tl"] = df["unit_tl_m2"] * df["m2"]

    if "tapu_durumu" not in df.columns:
        df["tapu_durumu"] = "mustakil tapulu"
        warnings_list.append("'tapu_durumu' sütunu olmadığı için varsayılan 'mustakil tapulu' atandı.")
    if "kaks_emsal" not in df.columns:
        df["kaks_emsal"] = np.nan
    if "gabari" not in df.columns:
        df["gabari"] = np.nan
    if "mahalle" not in df.columns:
        df["mahalle"] = "yeni_veri"
    if "parcel_id" not in df.columns:
        df["parcel_id"] = [f"NEW_{i:03d}" for i in range(1, len(df) + 1)]

    df["imar_durumu"] = df["imar_durumu"].astype(str).str.strip().str.lower()
    df["tapu_durumu"] = df["tapu_durumu"].astype(str).str.strip().str.lower()
    df["mahalle"] = df["mahalle"].astype(str).str.strip().str.lower()

    # Koordinat & değer doğrulama
    bad_rows = []
    enriched_rows = []
    need_raster_cols = [c for c in RASTER_COLS if c not in df.columns]
    if need_raster_cols:
        warnings_list.append(
            f"{len(need_raster_cols)} adet GEE/OSM özniteliği dosyada yoktu; yerel arka uç raster katmanlarından otomatik hesaplandı."
        )

    for idx, r in df.iterrows():
        line_no = idx + 2
        la, lo, m2v, uv = r["latitude"], r["longitude"], r["m2"], r["unit_tl_m2"]
        if pd.isna(la) or pd.isna(lo):
            bad_rows.append(f"Satır {line_no}: latitude/longitude sayısal değil veya boş.")
            continue
        if not (SILE_LAT_MIN <= la <= SILE_LAT_MAX and SILE_LON_MIN <= lo <= SILE_LON_MAX):
            bad_rows.append(
                f"Satır {line_no}: Koordinat ({la:.4f}, {lo:.4f}) Şile sınırları ([{SILE_LAT_MIN}–{SILE_LAT_MAX}], [{SILE_LON_MIN}–{SILE_LON_MAX}]) dışında."
            )
            continue
        if pd.isna(m2v) or m2v <= 0 or pd.isna(uv) or uv <= 0:
            bad_rows.append(f"Satır {line_no}: 'm2' ve 'fiyat/unit_tl_m2' değerleri 0'dan büyük olmalıdır.")
            continue

        row_dict = r.to_dict()
        x, y = wgs84_to_utm35n(float(la), float(lo))
        row_dict["x"] = x
        row_dict["y"] = y

        if need_raster_cols:
            feats, err = sample_features_at_latlon(grid, float(la), float(lo))
            if err or feats is None:
                bad_rows.append(f"Satır {line_no}: {err}")
                continue
            for c in need_raster_cols:
                row_dict[c] = feats[c]
        else:
            for c in RASTER_COLS:
                row_dict[c] = float(pd.to_numeric(row_dict[c], errors="coerce"))

        enriched_rows.append(row_dict)

    if bad_rows:
        errors.extend(bad_rows[:10])
        if len(bad_rows) > 10:
            errors.append(f"... ve {len(bad_rows) - 10} adet ek hatalı satır.")
        if not enriched_rows:
            return None, errors, warnings_list

    out_df = pd.DataFrame(enriched_rows)
    out_df = fill_imar_medians(out_df, imar_medians)
    return out_df, errors, warnings_list


# ---------------------------------------------------------------------------
# 6. MODELİ YENİDEN EĞİTME & GÜNCELLEME (2.5 km Mekânsal Blok CV)
# ---------------------------------------------------------------------------
def _make_regressor(model_choice: str):
    if model_choice == "LightGBM":
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            n_estimators=250, learning_rate=0.05, num_leaves=15,
            max_depth=6, min_child_samples=10, subsample=0.85,
            colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1,
        )
    if model_choice == "XGBoost":
        import xgboost as xgb
        return xgb.XGBRegressor(
            n_estimators=250, learning_rate=0.05, max_depth=4,
            subsample=0.85, colsample_bytree=0.8, min_child_weight=3,
            random_state=42, n_jobs=-1, verbosity=0,
        )
    return RandomForestRegressor(
        n_estimators=300, max_depth=16, min_samples_leaf=2,
        max_features=0.7, random_state=42, n_jobs=-1,
    )


def retrain_model_and_update_maps(
    combined_df: pd.DataFrame,
    grid: Dict[str, Any],
    model_choice: str,
    prev_meta: Dict[str, Any],
) -> Dict[str, Any]:
    df_use = fill_imar_medians(combined_df, prev_meta["imar_medians"])
    X = df_use[FEATURE_COLS].copy()
    y = df_use["unit_tl_m2"].astype(float).values

    # 2.5 km × 2.5 km Düzenli Izgara Mekânsal Blok CV (5 dengeli fold)
    block_size = 2500.0
    bx = np.floor(df_use["x"].values / block_size).astype(int)
    by = np.floor(df_use["y"].values / block_size).astype(int)
    blk_ids = pd.Series([f"{a}_{b}" for a, b in zip(bx, by)])
    blk_med = pd.Series(y).groupby(blk_ids).median().sort_values()
    blk_to_fold = {b: i % 5 for i, b in enumerate(blk_med.index)}
    folds = blk_ids.map(blk_to_fold).values

    def build_pipe():
        prep = ColumnTransformer(
            transformers=[
                ("num", SimpleImputer(strategy="median"), NUM_COLS),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        return Pipeline([
            ("prep", prep),
            ("model", TransformedTargetRegressor(
                regressor=_make_regressor(model_choice),
                func=np.log1p,
                inverse_func=np.expm1,
            )),
        ])

    oof = np.zeros(len(y), dtype=float)
    for f in range(5):
        tr, te = folds != f, folds == f
        if te.sum() == 0 or tr.sum() == 0:
            continue
        p = build_pipe()
        p.fit(X.iloc[tr], y[tr])
        oof[te] = np.clip(p.predict(X.iloc[te]), 0.0, None)

    new_r2 = float(r2_score(y, oof))
    new_rmse = float(np.sqrt(mean_squared_error(y, oof)))
    new_mae = float(mean_absolute_error(y, oof))
    new_mdape = float(np.median(np.abs((y - oof) / np.clip(y, 1.0, None))) * 100.0)

    # Tüm veriyle final model eğitimi
    final_model = build_pipe()
    final_model.fit(X, y)

    # Yeni sürüm numarası (v1.0 -> v1.1 -> v1.2 ...)
    old_ver = str(prev_meta.get("model_version", "v1.0"))
    try:
        parts = old_ver.lstrip("v").split(".")
        new_ver = f"v{parts[0]}.{int(parts[1]) + 1}"
    except Exception:
        new_ver = "v1.1"

    ref_profile = prev_meta["reference_profile_for_mapping"]
    new_pred_map, new_idx_map, new_median = predict_full_grid(final_model, grid, ref_profile)

    new_meta = json.loads(json.dumps(prev_meta))
    new_meta["model_version"] = new_ver
    new_meta["trained_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    new_meta["best_model"] = f"{model_choice} (Güncellendi — {new_ver})"
    new_meta["n_samples"] = int(len(df_use))
    new_meta["metrics"] = {
        "r2": round(new_r2, 4),
        "rmse_tl_m2": round(new_rmse, 2),
        "mae_tl_m2": round(new_mae, 2),
        "mdape_pct": round(new_mdape, 2),
    }
    new_meta["mapping_summary"]["median_tl_m2"] = round(new_median, 2)
    new_meta["mapping_summary"]["mean_tl_m2"] = round(float(np.nanmean(new_pred_map)), 2)

    return {
        "model": final_model,
        "metadata": new_meta,
        "pred_map": new_pred_map,
        "index_map": new_idx_map,
        "median_tl_m2": new_median,
    }


# ---------------------------------------------------------------------------
# 7. HARİTA OVERLAY VE ÇEVRİMDIŞI GÖRSELLEŞTİRME YARDIMCILARI
# ---------------------------------------------------------------------------
def array_to_png_data_uri(
    arr: np.ndarray,
    cmap_name: str = "YlOrRd",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    vcenter: Optional[float] = None,
    alpha: float = 0.78,
) -> str:
    """2B sayısal raster dizisini Folium ImageOverlay için şeffaf PNG data-URI'ye çevirir."""
    valid = np.isfinite(arr)
    if not np.any(valid):
        rgba = np.zeros((*arr.shape, 4), dtype=np.uint8)
    else:
        vals = arr[valid]
        lo = float(np.percentile(vals, 2)) if vmin is None else float(vmin)
        hi = float(np.percentile(vals, 98)) if vmax is None else float(vmax)
        if hi <= lo:
            hi = lo + 1.0

        cmap = plt.get_cmap(cmap_name)
        if vcenter is not None and lo < vcenter < hi:
            norm = TwoSlopeNorm(vmin=lo, vcenter=vcenter, vmax=hi)
            scaled = np.zeros_like(arr, dtype=np.float32)
            scaled[valid] = norm(np.clip(arr[valid], lo, hi))
        else:
            scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)

        rgba = (cmap(np.where(valid, scaled, 0.0)) * 255).astype(np.uint8)
        rgba[..., 3] = np.where(valid, int(alpha * 255), 0).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_offline_matplotlib_map(
    arr: np.ndarray,
    grid: Dict[str, Any],
    title: str,
    cbar_label: str,
    cmap_name: str = "YlOrRd",
    vcenter: Optional[float] = None,
    points_df: Optional[pd.DataFrame] = None,
    highlight_xy: Optional[Tuple[float, float, str]] = None,
):
    """Tamamen çevrimdışı (internetsiz) yüksek kaliteli harita üretir."""
    ox, oy, cs = grid["origin_x"], grid["origin_y"], grid["cell_size"]
    H, W = grid["height"], grid["width"]
    extent = [ox, ox + W * cs, oy - H * cs, oy]

    valid = np.isfinite(arr)
    vals = arr[valid]
    lo = float(np.percentile(vals, 2)) if len(vals) else 0.0
    hi = float(np.percentile(vals, 98)) if len(vals) else 1.0
    if hi <= lo:
        hi = lo + 1.0

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=130)
    if vcenter is not None and lo < vcenter < hi:
        im = ax.imshow(arr, extent=extent, cmap=cmap_name, norm=TwoSlopeNorm(vmin=lo, vcenter=vcenter, vmax=hi))
    else:
        im = ax.imshow(arr, extent=extent, cmap=cmap_name, vmin=lo, vmax=hi)

    if points_df is not None and len(points_df) > 0:
        ax.scatter(points_df["x"], points_df["y"], s=10, c="#111111", alpha=0.45, label=f"İlanlar (n={len(points_df)})")

    if highlight_xy is not None:
        hx, hy, hlabel = highlight_xy
        ax.scatter([hx], [hy], s=140, c="#0055ff", marker="*", edgecolor="white", linewidth=1.2, zorder=5, label=hlabel)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(cbar_label)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Doğu — UTM Zone 35N (m)")
    ax.set_ylabel("Kuzey — UTM Zone 35N (m)")
    ax.grid(alpha=0.25)
    if points_df is not None or highlight_xy is not None:
        ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    return fig


def dataframe_to_geojson_str(df: pd.DataFrame) -> str:
    features = []
    drop_cols = {"geometry"}
    for _, r in df.iterrows():
        props = {}
        for k, v in r.items():
            if k in drop_cols:
                continue
            if pd.isna(v):
                props[k] = None
            elif isinstance(v, (np.integer,)):
                props[k] = int(v)
            elif isinstance(v, (np.floating,)):
                props[k] = round(float(v), 4)
            else:
                props[k] = str(v)
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [float(r["longitude"]), float(r["latitude"])]},
            "properties": props,
        })
    return json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False, indent=2)
