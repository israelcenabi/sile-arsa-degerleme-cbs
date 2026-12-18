// ============================================================================
// BSM419 Coğrafi Bilgi Sistemleri Final Projesi - Şile Arsa Değerleme
// ADIM 2: Google Earth Engine (GEE) Uzaktan Algılama Öznitelikleri + Sentinel-2 RGB
//
// KULLANIM:
// 1. GEE Code Editor'da (https://code.earthengine.google.com/) sol üstten:
//    Assets -> NEW -> CSV file -> "01_value_points/value_points_gee.csv" yükleyin.
// 2. Yükleme bitince asset yolunu aşağıdaki POINTS_ASSET değişkenine yapıştırın.
// 3. "Run" butonuna basın:
//    - Haritada güncel Sentinel-2 RGB görüntüsünü ve 326 ilan noktasını göreceksiniz.
//    - Console sekmesinde kullanılan görüntü tarihleri yazacaktır (rapor için kaydedin).
// 4. Sağdaki "Tasks" sekmesinde oluşan görevlerin yanındaki "Run" butonlarına basın.
//    Tüm .tif dosyaları ve gee_features_points.csv Google Drive -> "CBS_Sile_GEE" klasörüne inecektir.
//    (Dosya adları ArcMap Shapefile 10 karakter sınırına uygun ve tek bantlı 30m UTM 35N'dir.)
// ============================================================================

// >>> BURAYI KENDİ ASSET YOLUNUZLA DEĞİŞTİRİN <<<
var POINTS_ASSET = 'projects/sincere-passage-517915-m6/assets/value_points_gee';

var points = ee.FeatureCollection(POINTS_ASSET);

// Çalışma alanı: Tüm ilan noktalarını kapsayan kutu + 4 km tampon (Şile tamamı)
var studyArea = ee.Geometry.Rectangle([29.30, 40.94, 29.96, 41.24]);
Map.centerObject(studyArea, 11);

// ----------------------------------------------------------------------------
// 1. GÜNCEL SENTINEL-2 SR GÖRÜNTÜSÜ (RGB + NDVI, NDBI, MNDWI)
// ----------------------------------------------------------------------------
function maskS2clouds(image) {
  var scl = image.select('SCL');
  // 3: bulut gölgesi, 8: orta bulut, 9: yoğun bulut, 10: sirüs maskelenir
  var mask = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10));
  return image.updateMask(mask).divide(10000);
}

// Not: Bulutsuz ve bitki örtüsünün net olduğu dönem (2025 yaz-sonbahar veya 2026)
// Eğer 2026'da görüntü sayısı azsa başlangıç tarihini '2025-06-01' yapabilirsiniz.
var S2_START = '2025-06-01';
var S2_END = '2026-10-31';

var s2Col = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(studyArea)
  .filterDate(S2_START, S2_END)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 15));

print('Sentinel-2 görüntü sayısı:', s2Col.size());
print('Sentinel-2 tarih aralığı (ilk ve son görüntü):',
  ee.Date(s2Col.aggregate_min('system:time_start')).format('YYYY-MM-dd'),
  ee.Date(s2Col.aggregate_max('system:time_start')).format('YYYY-MM-dd'));

var s2 = s2Col.map(maskS2clouds).median().clip(studyArea);

// Rapor 1. Adım: Güncel Sentinel-2 RGB görselleştirme
Map.addLayer(s2, { bands: ['B4', 'B3', 'B2'], min: 0.02, max: 0.28 }, 'Sentinel-2 RGB (Sile)');
Map.addLayer(points, { color: 'red' }, 'Ilan Noktalari (326 adet)');

var ndvi = s2.normalizedDifference(['B8', 'B4']).rename('ndvi');
var ndbi = s2.normalizedDifference(['B11', 'B8']).rename('ndbi');
var mndwi = s2.normalizedDifference(['B3', 'B11']).rename('mndwi');

// ----------------------------------------------------------------------------
// 2. VIIRS GECE IŞIKLARI (Son 1 yıllık medyan, ~463 m)
// ----------------------------------------------------------------------------
var viirsCol = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterBounds(studyArea)
  .filterDate('2025-01-01', '2026-06-01')
  .select('avg_rad');

print('VIIRS aylık görüntü sayısı:', viirsCol.size());
var viirs = viirsCol.median().clip(studyArea).rename('viirs');

// ----------------------------------------------------------------------------
// 3. YÜKSEKLİK VE EĞİM (Copernicus DEM GLO-30, 30 m)
// ----------------------------------------------------------------------------
var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30')
  .filterBounds(studyArea)
  .select('DEM')
  .mosaic()
  .setDefaultProjection('EPSG:4326', null, 30)
  .clip(studyArea)
  .rename('elevation');

var slope = ee.Terrain.slope(dem).rename('slope');

// ----------------------------------------------------------------------------
// 4. ARAZİ ÖRTÜSÜ VE YAPILAŞMIŞ / ORMAN ALAN PAYI (ESA WorldCover v200, 10 m)
// ----------------------------------------------------------------------------
var wc = ee.ImageCollection('ESA/WorldCover/v200').first().clip(studyArea);
var builtMask = wc.eq(50).toFloat().rename('built_sh');   // 50 = Yapılaşmış alan
var forestMask = wc.eq(10).toFloat().rename('forest_sh');  // 10 = Orman/ağaç örtüsü

// ----------------------------------------------------------------------------
// 5. YAPILAŞMA DEĞİŞİMİ (Google Dynamic World V1, 10 m)
//    (2024-2025 dönemi - 2019-2020 dönemi yapılaşma olasılığı farkı)
// ----------------------------------------------------------------------------
var dwOld = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
  .filterBounds(studyArea)
  .filterDate('2019-06-01', '2020-09-30')
  .select('built')
  .mean();

var dwNew = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
  .filterBounds(studyArea)
  .filterDate('2024-06-01', '2025-09-30')
  .select('built')
  .mean();

var builtChange = dwNew.subtract(dwOld).clip(studyArea).rename('built_chg');

// ----------------------------------------------------------------------------
// 6. HER NOKTANIN ÇEVRESİNDEKİ ORTALAMA (250 m yarıçaplı Focal Mean)
// ----------------------------------------------------------------------------
var RADIUS_M = 250;

var rawStack = ee.Image.cat([
  ndvi, ndbi, mndwi, viirs, dem, slope, builtMask, forestMask, builtChange
]).toFloat();

var focalStack = rawStack.focalMean({
  radius: RADIUS_M,
  units: 'meters'
}).rename([
  'ndvi_mean', 'ndbi_mean', 'mndwi_mean', 'viirs_ntl',
  'elevation', 'slope', 'built_sh', 'forest_sh', 'built_chg'
]);

// Haritada hızlı kontrol için NDVI katmanı (kapalı gelir, isterseniz açın)
Map.addLayer(focalStack.select('ndvi_mean'), { min: 0, max: 0.8, palette: ['brown', 'yellow', 'green'] }, 'NDVI (250m ort)', false);

// ----------------------------------------------------------------------------
// 7A. 326 İLAN NOKTASI İÇİN CSV DIŞA AKTARMA
// ----------------------------------------------------------------------------
var sampledPoints = focalStack.sampleRegions({
  collection: points,
  scale: 30,
  geometries: false
});

Export.table.toDrive({
  collection: sampledPoints,
  description: '01_gee_features_points_CSV',
  folder: 'CBS_Sile_GEE',
  fileNamePrefix: 'gee_features_points',
  fileFormat: 'CSV'
});

// ----------------------------------------------------------------------------
// 7B. ARCMAP VE WEB CBS İÇİN 30 m TEK BANTLI GeoTIFF RASTERLARI (EPSG:32635)
//     (ArcMap'te Extract Multi Values to Points ile doğrudan kullanılır!)
// ----------------------------------------------------------------------------
var bandNames = [
  'ndvi_mean', 'ndbi_mean', 'mndwi_mean', 'viirs_ntl',
  'elevation', 'slope', 'built_sh', 'forest_sh', 'built_chg'
];

bandNames.forEach(function (bandName) {
  Export.image.toDrive({
    image: focalStack.select(bandName).toFloat(),
    description: 'TIF_' + bandName,
    folder: 'CBS_Sile_GEE',
    fileNamePrefix: bandName,
    region: studyArea,
    scale: 30,
    crs: 'EPSG:32635',
    maxPixels: 1e9
  });
});

print('Hazır! Sağdaki Tasks sekmesinden CSV ve 9 adet TIF görevini çalıştırın.');
