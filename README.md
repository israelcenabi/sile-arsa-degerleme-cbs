# Karar Destek için CBS ve Makine Öğrenmesi Tabanlı Arsa Değerleme Sistemi — İstanbul / Şile

[![Zenodo DOI](https://img.shields.io/badge/Zenodo%20DOI-10.5281%2Fzenodo.XXXXXXX-blue)](https://zenodo.org/)
[![Streamlit App](https://img.shields.io/badge/Web%20CBS%20Uygulaması-Canlı%20Sistem-FF4B4B?logo=streamlit)](https://sile-arsa-degerleme-cbs-6an3thhvbhmd5cxcsync8e.streamlit.app/)

- **Ders:** CME434 / BSM419 Coğrafi Bilgi Sistemleri, Bilgisayar Mühendisliği Bölümü, Karabük Üniversitesi
- **Danışman: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**
- **Çalışma Alanı:** İstanbul İli, Şile İlçesi (`EPSG:32635` — WGS 84 / UTM Zone 35N)
- **Barındırılan Web CBS Uygulaması:** *(Yayınlandıktan sonra Streamlit Community Cloud / Hugging Face Spaces URL'si buraya eklenecektir)*

### Grup Üyeleri
| Ad Soyad | Öğrenci Numarası |
|---|---|
| Merve Keleş | 2210205026 |
| Yağmur Pınarbaşı | 2310205530 |
| Rüveyda Özbek | 2210205337 |
| İsranur Elcenabi | 2210205072 |

---

## Proje Özeti

Bu proje, İstanbul / Şile ilçesinde satılık arsa/tarla birim arazi değerini (**TL/m²**) ve **Arazi Fiyat Endeksini (Çalışma Alanı Medyanı = 100)** tahmin eden, tamamen yerel arka uç üzerinde çalışan açık kaynaklı bir **Coğrafi Bilgi Sistemleri (CBS) ve Makine Öğrenmesi Karar Destek Sistemi** geliştirmektedir.

- **Veri Seti:** Şile ilçesinde 2 aylık dönemde (Kasım–Aralık 2026) yayımlanmış **326** satılık arsa/tarla ilanı.
- **Öznitelikler (22 adet):**
  - *İlan Ayrıntıları (5):* `imar_durumu`, `kaks_emsal`, `gabari`, `m2`, `tapu_durumu`
  - *Google Earth Engine Uzaktan Algılama (9 — 250 m çevre ortalaması):* `ndvi_mean`, `ndbi_mean`, `mndwi_mean`, `viirs_ntl`, `elevation`, `slope`, `built_sh`, `forest_sh`, `built_chg`
  - *CBS / OpenStreetMap Erişilebilirlik (8 — UTM 35N metre):* `dist_cent`, `dist_road`, `dist_tran`, `dist_schl`, `dist_hosp`, `dist_park`, `dist_coas`, `dist_rivr`
- **Ayrıntılı Veri Sözlüğü:** [data/public/data_dictionary.md](data/public/data_dictionary.md)

---

## Model Karşılaştırması (2.5 km × 2.5 km Mekânsal Blok Çapraz Doğrulama — 65 Blok)

| Model | Ayar | Mekânsal CV $R^2$ | RMSE (TL/m²) | MAE (TL/m²) | Standart 5-Fold $R^2$ *(Ref.)* |
|---|---|---|---|---|---|
| **LightGBM** | **Ayarlı** | **0.6641** | **6.809,50** | **4.398,12** | 0.7110 |
| XGBoost | Ayarlı | 0.6630 | 6.820,60 | 4.363,25 | 0.7035 |
| Random Forest | Ayarlı | 0.6453 | 6.997,42 | 4.343,49 | 0.7260 |
| Random Forest | Varsayılan | 0.6426 | 7.024,00 | 4.409,99 | 0.7119 |
| LightGBM | Varsayılan | 0.6364 | 7.085,16 | 4.761,40 | 0.6820 |
| XGBoost | Varsayılan | 0.6109 | 7.329,49 | 4.801,42 | 0.7179 |

- **30 m Şile Arazi Değeri Haritası (780,99 km², 867.767 geçerli piksel):** Çalışma alanı medyan tahmini **10.904 TL/m²** (`min: 3.698` – `maks: 54.283 TL/m²`).

---

## Web CBS Karar Destek Sistemi Özellikleri (`app.py`)

Uygulama çalışırken **hiçbir üçüncü taraf API (Google Earth Engine, Google Maps vb.) çağırmaz**; tüm öznitelik katmanları, model, senaryo ve yeniden eğitim işlemleri yerel arka uçta çalışır. Çevrimiçi altlık harita yalnızca isteğe bağlıdır ve uygulama altlık olmadan (**Çevrimdışı Mod**) da tam çalışmaya devam eder:

1. **Konum Tıklama & Anlık Değerleme:** Haritada herhangi bir konuma tıklayarak veya ilan seçerek tahmini TL/m², toplam değer ve fiyat endeksini (Medyan = 100) görüntüleme.
2. **Alıcılar İçin Makul Fiyat Kontrolü:** İstenen fiyatı tahminle karşılaştırarak ayarlanabilir eşiğe (±%15) göre **Ucuz / Makul / Pahalı** olarak etiketleme.
3. **Bütçe, Alan ve İmar Arama + Filtreleme:** İlanları bütçe, m², imar durumu, tapu ve değer sınıfına göre filtreleme ve en avantajlı fırsatları haritada görme.
4. **Senaryo Analizi:** İmar/emsal değişikliği veya haritada yeni bir **metro istasyonu / park / hastane / okul / ana yol** eklemenin tahmini arazi değerlerine etkisini (`Δ TL/m²`) simüle etme.
5. **Arazi Fiyat Endeksi Haritası (Medyan = 100):** Açık renk göstergeli ızgara ve mahalle bazlı fiyat endeksi haritaları.
6. **Yeni Veri Yükleme & Canlı Model Güncelleme:** Şablona uygun CSV veya GeoJSON yükleme (sütun ve koordinat doğrulaması ile), yerel katmanlardan eksik öznitelikleri otomatik hesaplama ve modeli yeniden eğitip güncelleme öncesi/sonrası metrikleri, yeni sürümü ve güncellenmiş haritaları gösterme.
7. **Sonuç İndirme:** Değerleme sonuçlarını CSV, GeoJSON ve JSON olarak dışa aktarma.

---

## Depo Yapısı

```text
.
├── app.py                                      # Streamlit Web CBS Karar Destek Uygulaması
├── src/
│   └── gis_engine.py                           # Yerel (API'siz) CBS, tahmin, senaryo ve yeniden eğitim motoru
├── notebooks/
│   ├── 02_gee_sile_features.js                 # Google Earth Engine Sentinel-2 RGB ve 9 uzaktan algılama katmanı
│   ├── 03_osm_erisilebilirlik_colab.ipynb      # OpenStreetMap (Overpass) vektör & 30 m mesafe rasterları
│   ├── 04_veri_birlestirme_ve_moran_colab.ipynb# Veri birleştirme, veri sözlüğü, Global Moran's I & LISA
│   └── 05_model_egitimi_ve_haritalama_colab.ipynb # RF/XGB/LGBM, 2.5 km Mekânsal CV, SHAP, 30 m haritalama
├── data/
│   ├── public/                                 # Anonimleştirilmiş regresyon verisi, data_dictionary.md, GPKG/SHP, Şile sınırı
│   ├── app_layers/                             # Web CBS için kompakt yerel 17-bantlı ızgara (.npz) ve sınır (.geojson)
│   └── spatial_layers/                         # 30 m GEE/OSM rasterları ve OSM vektör katmanları
├── models/                                     # Eğitilmiş best_model.pkl, model_metadata.json, karşılaştırma ve SHAP CSV'leri
├── outputs/                                    # 30 m GeoTIFF haritalar, Moran's I/LISA ve rapor grafikleri
├── requirements.txt
└── README.md
```

---

## Kurulum ve Yerel Çalıştırma

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Veri Gizliliği ve Yasal Uyarı

- **Veri Gizliliği:** Bu herkese açık depo ve Zenodo arşivi **ham ilan metinlerini, satıcı bilgilerini, ilan URL'lerini ve gerçek İlan Numaralarını içermez**; yalnızca modelin ihtiyaç duyduğu anonimleştirilmiş değişkenler (`parcel_id`: `P001–P326`, koordinatlar, fiyat, m², imar, tarih ve mekânsal öznitelikler) yayımlanmıştır. Ham referans URL'leri ve İlan No'lar yalnızca özel rapor ekinde saklanmaktadır.
- **Yasal Uyarı:** Sistem tarafından üretilen arazi değerleme sonuçları yalnızca yol gösterici akademik/analitik tahminlerdir ve lisanslı bir gayrimenkul değerleme uzmanının resmî ekspertiz raporu niteliği taşımaz.
