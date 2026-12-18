# Veri Sözlüğü (Data Dictionary) — Şile Arsa Değerleme Veri Seti

- **Çalışma Alanı:** Şile İlçesi, İstanbul, Türkiye
- **Toplam İlan Sayısı:** 326 benzersiz satılık arsa/tarla ilanı
- **Projeksiyon Sistemi:** WGS 1984 / UTM Zone 35N (`EPSG:32635`, metre) ve WGS 84 (`EPSG:4326`, derece)
- **Toplam Öznitelik Sayısı:** 27 (en az 15 zorunlu)

## Kimlik, Konum ve Hedef Değişken

| Sütun Adı | Tür | Birim | Açıklama | Kaynak | Tarih | Çözünürlük |
|---|---|---|---|---|---|---|
| `ilan_no` / `parcel_id` | Metin | — | İlan kimlik numarası (GitHub sürümünde anonim `parcel_id`) | Emlak İlanları | Kas–Ara 2026 | Parsel |
| `latitude` | Sayısal | Derece | Parsel merkez enlemi (WGS84) | Harita / İlan Konumu | Kas–Ara 2026 | Nokta |
| `longitude` | Sayısal | Derece | Parsel merkez boylamı (WGS84) | Harita / İlan Konumu | Kas–Ara 2026 | Nokta |
| `x` | Sayısal | Metre | Projeksiyonlu Doğu koordinatı (`EPSG:32635`) | WGS84 → UTM 35N | Kas–Ara 2026 | Nokta |
| `y` | Sayısal | Metre | Projeksiyonlu Kuzey koordinatı (`EPSG:32635`) | WGS84 → UTM 35N | Kas–Ara 2026 | Nokta |
| `unit_tl_m2` | Sayısal | TL/m² | **Hedef değişken (etiket):** Birim arsa fiyatı (`fiyat / m²`) | Emlak İlanları | Kas–Ara 2026 | Parsel |

## 1. İlan Ayrıntıları

| Sütun Adı | Tür | Birim | Açıklama | Kaynak | Tarih | Çözünürlük |
|---|---|---|---|---|---|---|
| `imar_durumu` | Kategorik | — | İmar türü (konut, villa, tarla, turizm, ticari vb.) | Emlak İlanları | Kas–Ara 2026 | Parsel |
| `kaks_emsal` | Sayısal | Oran | Kat Alanı Kat Sayısı (Emsal) | Emlak İlanları | Kas–Ara 2026 | Parsel |
| `gabari` | Sayısal | Metre | İzin verilen maksimum bina yüksekliği | Emlak İlanları | Kas–Ara 2026 | Parsel |
| `m2` | Sayısal | m² | Parsel yüzölçümü | Emlak İlanları | Kas–Ara 2026 | Parsel |
| `tapu_durumu` | Kategorik | — | Tapu niteliği (müstakil tapulu / hisseli tapu) | Emlak İlanları | Kas–Ara 2026 | Parsel |
| `kredi_uygunlugu` | Kategorik | — | Krediye uygunluk durumu | Emlak İlanları | Kas–Ara 2026 | Parsel |
| `takas` | Kategorik | — | Takas seçeneği (evet/hayır) | Emlak İlanları | Kas–Ara 2026 | Parsel |
| `kimden` | Kategorik | — | İlanı veren (emlak ofisinden / sahibinden) | Emlak İlanları | Kas–Ara 2026 | Parsel |
| `mahalle` | Kategorik | — | İlanın bulunduğu mahalle/köy adı | Emlak İlanları | Kas–Ara 2026 | Mahalle |
| `ilan_tarihi` | Tarih | YYYY-AA-GG | İlanın yayımlanma tarihi | Emlak İlanları | Kas–Ara 2026 | Gün |

## 2. Uzaktan Algılama Öznitelikleri (Google Earth Engine — 250 m Çevre Ortalaması)

| Sütun Adı | Tür | Birim | Açıklama | Kaynak (GEE Koleksiyonu) | Tarih | Çözünürlük |
|---|---|---|---|---|---|---|
| `ndvi_mean` | Sayısal | İndeks (-1..1) | Normalize Fark Bitki Örtüsü İndeksi `(B8-B4)/(B8+B4)` | `COPERNICUS/S2_SR_HARMONIZED` | 2025–2026 | 10 m → 30 m |
| `ndbi_mean` | Sayısal | İndeks (-1..1) | Normalize Fark Yapılaşma İndeksi `(B11-B8)/(B11+B8)` | `COPERNICUS/S2_SR_HARMONIZED` | 2025–2026 | 20 m → 30 m |
| `mndwi_mean` | Sayısal | İndeks (-1..1) | Modifiye Normalize Fark Su İndeksi `(B3-B11)/(B3+B11)` | `COPERNICUS/S2_SR_HARMONIZED` | 2025–2026 | 20 m → 30 m |
| `viirs_ntl` | Sayısal | nW/cm²/sr | VIIRS Gece Işıkları parlaklık medyanı | `NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG` | 2025–2026 | ~463 m → 30 m |
| `elevation` | Sayısal | Metre | Deniz seviyesinden yükseklik | `COPERNICUS/DEM/GLO30` | 2021 (GLO-30) | 30 m |
| `slope` | Sayısal | Derece | Arazi eğimi (`ee.Terrain.slope`) | `COPERNICUS/DEM/GLO30` | 2021 (GLO-30) | 30 m |
| `built_sh` | Sayısal | Oran (0..1) | 250 m çevredeki yapılaşmış alan payı (Sınıf 50) | `ESA/WorldCover/v200` | 2021 | 10 m → 30 m |
| `forest_sh` | Sayısal | Oran (0..1) | 250 m çevredeki orman/ağaç örtüsü payı (Sınıf 10) | `ESA/WorldCover/v200` | 2021 | 10 m → 30 m |
| `built_chg` | Sayısal | Fark (-1..1) | Yapılaşma olasılığı değişimi (2024–2025 minus 2019–2020) | `GOOGLE/DYNAMICWORLD/V1` | 2019–2025 | 10 m → 30 m |

## 3. CBS / Erişilebilirlik Öznitelikleri (OpenStreetMap — `EPSG:32635`)

| Sütun Adı | Tür | Birim | Açıklama | Kaynak | Tarih | Çözünürlük |
|---|---|---|---|---|---|---|
| `dist_cent` | Sayısal | Metre | Şile ilçe merkezine (Şile Meydanı) Öklid uzaklığı | OpenStreetMap / Referans Nokta | Aralık 2026 | Vektör / 30 m |
| `dist_road` | Sayısal | Metre | En yakın ana yola (`motorway/trunk/primary/secondary`) uzaklık | OpenStreetMap (Overpass API) | Aralık 2026 | Vektör / 30 m |
| `dist_tran` | Sayısal | Metre | En yakın toplu taşıma durağına uzaklık | OpenStreetMap (Overpass API) | Aralık 2026 | Vektör / 30 m |
| `dist_schl` | Sayısal | Metre | En yakın okula (`amenity=school`) uzaklık | OpenStreetMap (Overpass API) | Aralık 2026 | Vektör / 30 m |
| `dist_hosp` | Sayısal | Metre | En yakın hastane/sağlık tesisine uzaklık | OpenStreetMap (Overpass API) | Aralık 2026 | Vektör / 30 m |
| `dist_park` | Sayısal | Metre | En yakın park/mesire/doğa alanına uzaklık | OpenStreetMap (Overpass API) | Aralık 2026 | Vektör / 30 m |
| `dist_coas` | Sayısal | Metre | Karadeniz kıyı şeridine (`natural=coastline`) uzaklık | OpenStreetMap (Overpass API) | Aralık 2026 | Vektör / 30 m |
| `dist_rivr` | Sayısal | Metre | En yakın nehir/dereye (`waterway=river/stream`) uzaklık | OpenStreetMap (Overpass API) | Aralık 2026 | Vektör / 30 m |
