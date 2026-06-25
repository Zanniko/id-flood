// ============================================================================
// GEE FLOOD MAPPING DATA PIPELINE — MULTI-EVENT
// Sentinel-1 SAR Multi-Temporal Change Detection with Automated Labeling
//
// Thesis: Automated Flood Mapping using Deep Learning with Multi-Temporal
//         Sentinel-1 SAR Imagery
//
// Processes 5 flood events across Indonesia:
//   Events 1a–1c, 3: Training + Validation (spatial block split in Python)
//   Event 2:         Held-out test set (South Kalimantan 2021)
// ============================================================================


// ─── 0. SHARED PIPELINE PARAMETERS ─────────────────────────────────────────
// These apply identically to all events. Per-event overrides are in EVENTS[].
var SHARED_PARAMS = {
  // ── Sentinel-1 sensor ─────────────────────────────────────────────────────
  instrumentMode: 'IW',
  resolution:     10,             // metres — IW GRD native resolution

  // ── JRC GSW threshold ─────────────────────────────────────────────────────
  gswOccThreshold: 80,            // pixels ≥ 80% occurrence → permanent water

  // ── Post-processing filters ───────────────────────────────────────────────
  speckleRadius:        1,        // pixels (square kernel; 1 → 3×3 window)
  maxSlopeAngle:        5,        // degrees — exclude steep terrain
  maxHandHeight:        15,       // metres — HAND filter; pixels > 15 m above nearest drainage excluded

  // ── Otsu thresholding ─────────────────────────────────────────────────────
  otsuMinSeparability:  0.05,     // min η (σ²_B/σ²_T); below → fallback
  otsuFallbackThreshold: -3,      // dB — conservative fallback when histogram is unimodal
  otsuMaxThreshold:     -2.0,     // dB — ceiling; prevents noise-level thresholds
  otsuMinThreshold:     -8,       // dB — floor; C-band VH max Δ ≈ 7 dB (open water)

  // ── Sentinel-2 visual validation ──────────────────────────────────────────
  s2CloudPct:           20,       // max scene-level cloud %
  mndwiThreshold:       0.1,      // MNDWI > this → flood water
};


// ─── 1. EVENT CONFIGURATIONS ────────────────────────────────────────────────
// Each event: AOI bbox, date windows, CRS (UTM zone), connectivity threshold,
// vizEnabled flag, and export folder.
//
// AOI bounding boxes are padded ~0.1–0.2° beyond outermost affected districts.
// Verify visually in GEE after first run.
//
// NOTE on district boundaries: GAUL 2015 (used for export in Section 5) may
// not reflect post-2015 kabupaten splits. For the Python spatial blocking
// pipeline, use geoBoundaries or BPS shapefiles for accurate assignment.

var EVENTS = [
  // ── Event 1a: Aceh & North Sumatra 2025 ───────────────────────────────────
  {
    id:                'sumatra_aceh',
    event:             1,
    description:       'Aceh Utara, Lhokseumawe, Aceh Tamiang',
    bbox:              [96.5, 3.7, 98.2, 5.4],
    preDateStart:      '2025-10-01',
    preDateEnd:        '2025-11-24',
    postDateStart:     '2025-11-25',
    postDateEnd:       '2025-12-15',
    crs:               'EPSG:32647',    // UTM 47N
    connectivityMinPx: 25,              // rural terrain
    vizEnabled:        true,
    folder:            'thesis_flood_data/sumatra_aceh',
  },

  // ── Event 1b: North Sumatra (Deli Serdang / Medan) 2025 ──────────────────
  {
    id:                'sumatra_north',
    event:             1,
    description:       'Deli Serdang, Medan, Sibolga, Tapanuli Tengah/Selatan',
    bbox:              [98.2, 1.2, 99.5, 3.8],
    preDateStart:      '2025-10-01',
    preDateEnd:        '2025-11-24',
    postDateStart:     '2025-11-25',
    postDateEnd:       '2025-12-15',
    crs:               'EPSG:32647',    // UTM 47N
    connectivityMinPx: 25,
    vizEnabled:        false,
    folder:            'thesis_flood_data/sumatra_north',
  },

  // ── Event 1c: West Sumatra (Agam) 2025 ───────────────────────────────────
  {
    id:                'sumatra_west',
    event:             1,
    description:       'Kabupaten Agam (West Sumatra)',
    bbox:              [99.8, -0.3, 100.5, 0.2],
    preDateStart:      '2025-10-01',
    preDateEnd:        '2025-11-24',
    postDateStart:     '2025-11-25',
    postDateEnd:       '2025-12-15',
    crs:               'EPSG:32747',    // UTM 47S (AOI crosses equator, center south)
    connectivityMinPx: 25,
    vizEnabled:        false,
    folder:            'thesis_flood_data/sumatra_west',
  },

  // ── Event 2: South Kalimantan 2021 (HELD-OUT TEST SET) ──────────────────
  {
    id:                'south_kalimantan',
    event:             2,
    description:       'South Kalimantan flood zone (Banjar, Tanah Laut, HST/HSS/HSU, Barito Kuala)',
    bbox:              [114.6, -3.85, 115.9, -2.6],
    preDateStart:      '2020-11-01',
    preDateEnd:        '2021-01-08',
    postDateStart:     '2021-01-09',
    postDateEnd:       '2021-02-05',
    crs:               'EPSG:32750',    // UTM 50S
    connectivityMinPx: 25,
    vizEnabled:        true,
    folder:            'thesis_flood_data/south_kalimantan',
  },

  // ── Event 3: Greater Jakarta 2020 ─────────────────────────────────────────
  {
    id:                'jakarta_metro_2020',
    event:             3,
    description:       'Greater Jakarta (DKI Jakarta, Depok, Tangerang, Bogor)',
    bbox:              [106.3, -7.0, 107.2, -6.0],
    preDateStart:      '2019-11-01',
    preDateEnd:        '2019-12-30',
    postDateStart:     '2019-12-31',
    postDateEnd:       '2020-01-06',
    crs:               'EPSG:32748',    // UTM 48S
    connectivityMinPx: 10,              // urban — smaller flood patches
    vizEnabled:        true,
    folder:            'thesis_flood_data/jakarta_metro_2020',
  },

  // NOTE: jakarta_bekasi_2025 removed — no S1 orbit has scenes in both
  //       pre/post periods (7-day post window too narrow for 12-day revisit).
  //       The area is already covered by jakarta_metro_2020's bbox.
];


// ─── 2. HELPER FUNCTIONS ────────────────────────────────────────────────────

// Speckle filter: focal median on each scene before compositing.
function applySpeckleFilter(image) {
  var r = SHARED_PARAMS.speckleRadius;
  return image
      .focal_median(r, 'square', 'pixels')
      .copyProperties(image, image.propertyNames());
}

// Otsu with separability metric.
// Maximises between-class variance on a bimodal histogram.
// Returns: {threshold, separability (η = σ²_B / σ²_T)}
function otsuWithSeparability(histogram) {
  var counts = ee.Array(ee.Dictionary(histogram).get('histogram'));
  var means  = ee.Array(ee.Dictionary(histogram).get('bucketMeans'));
  var size   = means.length().get([0]);
  var total  = counts.reduce(ee.Reducer.sum(), [0]).get([0]);
  var sum    = means.multiply(counts)
      .reduce(ee.Reducer.sum(), [0]).get([0]);
  var globalMean = sum.divide(total);

  var totalVar = means.subtract(globalMean).pow(2).multiply(counts)
      .reduce(ee.Reducer.sum(), [0]).get([0])
      .divide(total);

  var nSplits = ee.Number(size).subtract(1);
  var indices = ee.List.sequence(1, nSplits);

  var bss = indices.map(function(i) {
    var aCounts = counts.slice(0, 0, i);
    var aCount  = aCounts.reduce(ee.Reducer.sum(), [0]).get([0]);
    var aMeans  = means.slice(0, 0, i);
    var aMean   = aMeans.multiply(aCounts)
        .reduce(ee.Reducer.sum(), [0]).get([0])
        .divide(aCount);
    var bCount  = total.subtract(aCount);
    var bMean   = sum.subtract(aCount.multiply(aMean)).divide(bCount);
    return aCount.multiply(bCount).multiply(
        aMean.subtract(bMean).pow(2));
  });

  var bssArray = ee.Array(bss);
  var maxBSS = bssArray.reduce(ee.Reducer.max(), [0]).get([0]);
  var threshold = means.slice(0, 1).sort(bssArray).get([-1]);
  var eta = maxBSS.divide(total.multiply(total)).divide(totalVar);

  return ee.Dictionary({threshold: threshold, separability: eta});
}

// Compute flood threshold for a single polarization.
// Pipeline: histogram → Otsu → separability guard → clamp.
// floodPlausibleMask (optional): restricts histogram to plausible flood pixels
// (flat, low-elevation, non-water) so Otsu splits flood vs dry lowland
// instead of flood vs mountains/ocean.
function computeFloodThreshold(diffImage, bandName, aoi, floodPlausibleMask) {
  var maskedDiff = ee.Algorithms.If(
      ee.Algorithms.IsEqual(floodPlausibleMask, null),
      diffImage,
      diffImage.updateMask(floodPlausibleMask)
  );
  maskedDiff = ee.Image(maskedDiff);

  var histogram = maskedDiff.reduceRegion({
    reducer:    ee.Reducer.histogram(512, 0.1),
    geometry:   aoi,
    scale:      SHARED_PARAMS.resolution,
    maxPixels:  1e10,
    bestEffort: true
  });

  var histObj = histogram.get(bandName);
  var isNull  = ee.Algorithms.IsEqual(histObj, null);

  var otsuResult = ee.Dictionary(ee.Algorithms.If(
      isNull,
      ee.Dictionary({threshold: SHARED_PARAMS.otsuFallbackThreshold, separability: 0}),
      ee.Algorithms.If(
          ee.Number(ee.Array(ee.Dictionary(histObj).get('histogram'))
              .length().get([0])).gt(1),
          otsuWithSeparability(histObj),
          ee.Dictionary({threshold: SHARED_PARAMS.otsuFallbackThreshold, separability: 0})
      )
  ));

  var rawThreshold = ee.Number(otsuResult.get('threshold'));
  var separability = ee.Number(otsuResult.get('separability'));

  // Separability guard + ceiling guard: fall back if histogram is unimodal
  // OR if Otsu found a threshold shallower than the noise floor (ceiling).
  // When raw > ceiling, Otsu split noise modes, not flood vs dry.
  var threshold = ee.Number(ee.Algorithms.If(
      separability.gte(SHARED_PARAMS.otsuMinSeparability)
          .and(rawThreshold.lte(SHARED_PARAMS.otsuMaxThreshold)),
      rawThreshold,
      SHARED_PARAMS.otsuFallbackThreshold
  ));

  // Floor clamp: prevent over-conservative thresholds
  threshold = threshold.max(SHARED_PARAMS.otsuMinThreshold);

  return ee.Dictionary({
    threshold:    threshold,
    rawThreshold: rawThreshold,
    separability: separability
  });
}

// Sentinel-2 cloud masking via SCL band.
// Excludes: NoData(0), Saturated(1), Dark/Shadow(2,3), Cloud(8,9), Cirrus(10).
function maskS2clouds(image) {
  var scl = image.select('SCL');
  var mask = scl.neq(0).and(scl.neq(1)).and(scl.neq(2)).and(scl.neq(3))
      .and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10));
  return image.updateMask(mask)
      .select('B.*')
      .divide(10000)
      .copyProperties(image, image.propertyNames());
}


// ─── 3. MAIN PROCESSING PIPELINE ───────────────────────────────────────────
// Processes one event: S1 load → compositing → Otsu → post-processing →
// label construction → S2 validation. Returns an object with all exportable
// layers, or null if the event should be skipped (empty collection, no
// shared orbit, etc.).
//
// getInfo() budget: 3 blocking calls per event:
//   2 × aggregate_array().zip().getInfo()  (pass direction + orbit selection)
//   1 × s2Count.getInfo()                  (S2 validation guard)

function processEvent(config) {
  var aoi = ee.Geometry.Rectangle(config.bbox);
  var id  = config.id;

  print('');
  print('═══════════════════════════════════════════════════════════════');
  print('PROCESSING: ' + id + ' — ' + config.description);
  print('═══════════════════════════════════════════════════════════════');

  // ── Load Sentinel-1 GRD (both pass directions) ──
  var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
      .filterBounds(aoi)
      .filter(ee.Filter.eq('instrumentMode', SHARED_PARAMS.instrumentMode))
      .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
      .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
      .select(['VV', 'VH']);

  // filterDate end is EXCLUSIVE — advance by 1 day to include the end date
  var preColl  = s1.filterDate(config.preDateStart,
      ee.Date(config.preDateEnd).advance(1, 'day'));
  var postColl = s1.filterDate(config.postDateStart,
      ee.Date(config.postDateEnd).advance(1, 'day'));

  // ── Auto-detect pass direction + orbit (2 getInfo() calls) ──
  // Retrieve [direction, orbit] pairs for all scenes in both periods,
  // then select the direction × orbit combination with best coverage.
  var _testObj = preColl.size();
  if (typeof _testObj.getInfo !== 'function') {
    print('⚠ SKIPPING ' + id + ' — batch mode, cannot auto-select orbit');
    return null;
  }

  var preProps = preColl
      .aggregate_array('orbitProperties_pass')
      .zip(preColl.aggregate_array('relativeOrbitNumber_start'))
      .getInfo();
  var postProps = postColl
      .aggregate_array('orbitProperties_pass')
      .zip(postColl.aggregate_array('relativeOrbitNumber_start'))
      .getInfo();

  // Tally scenes per direction and orbit
  var dirStats = {};
  function tallyProps(props, period) {
    for (var i = 0; i < props.length; i++) {
      var dir = props[i][0];
      var orb = props[i][1];
      if (!dirStats[dir]) {
        dirStats[dir] = {pre: 0, post: 0, orbits_pre: {}, orbits_post: {}};
      }
      dirStats[dir][period]++;
      var orbKey = 'orbits_' + period;
      dirStats[dir][orbKey][orb] = (dirStats[dir][orbKey][orb] || 0) + 1;
    }
  }
  tallyProps(preProps, 'pre');
  tallyProps(postProps, 'post');

  // ── Collect ALL valid (direction, orbit) pairs ──
  // Previous approach picked only the single best orbit, discarding scenes from
  // other tracks. For wide bboxes this left most of the area as nodata.
  // Now we process every valid orbit independently and mosaic the results.
  var validPairs = [];
  for (var dir in dirStats) {
    var ds = dirStats[dir];
    for (var orb in ds.orbits_pre) {
      if (ds.orbits_post[orb]) {
        validPairs.push({
          dir: dir, orbit: parseInt(orb, 10),
          preN: ds.orbits_pre[orb], postN: ds.orbits_post[orb]
        });
      }
    }
  }

  if (validPairs.length === 0) {
    print('⚠ SKIPPING ' + id + ' — no (direction, orbit) pair has scenes in both periods');
    print('  Pre scenes: ' + preProps.length + ', Post scenes: ' + postProps.length);
    return null;
  }

  print('Valid orbit pairs: ' + validPairs.length);

  // ── Ancillary layers (needed for flood-plausible mask before Otsu) ──
  var worldCover = ee.ImageCollection('ESA/WorldCover/v200').first()
      .clip(aoi).rename('landcover');

  var gsw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater');
  var occurrence = gsw.select('occurrence');
  var gswWater = occurrence.unmask(0).gte(SHARED_PARAMS.gswOccThreshold);
  var wcWater  = worldCover.eq(80);
  var permanentWater = gswWater.or(wcWater.unmask(0))
      .clip(aoi)
      .rename('permanent_water');

  var dem       = ee.Image('USGS/SRTMGL1_003');
  var slope     = ee.Terrain.slope(dem);
  var slopeMask = slope.lt(SHARED_PARAMS.maxSlopeAngle);

  var hand = ee.ImageCollection('users/gena/global-hand/hand-100')
      .mosaic()
      .unmask(0)
      .clip(aoi);
  var handMask = hand.lt(SHARED_PARAMS.maxHandHeight);

  // Flood-plausible mask: flat, low-elevation, non-water pixels only.
  // Restricts Otsu histogram so flood mode isn't drowned by mountains/ocean.
  var floodPlausibleMask = slopeMask.and(handMask).and(permanentWater.not());

  // ── Per-orbit composites and flood detection ──
  // Each orbit has consistent incidence angle, so compositing within one orbit
  // is geometrically clean. Otsu runs per-orbit to avoid angle-mixing artifacts
  // in the change histogram. Results are mosaicked afterwards.
  var perOrbitInputStacks = [];

  for (var p = 0; p < validPairs.length; p++) {
    var pair = validPairs[p];
    var orbPre = preColl
        .filter(ee.Filter.eq('orbitProperties_pass', pair.dir))
        .filter(ee.Filter.eq('relativeOrbitNumber_start', pair.orbit));
    var orbPost = postColl
        .filter(ee.Filter.eq('orbitProperties_pass', pair.dir))
        .filter(ee.Filter.eq('relativeOrbitNumber_start', pair.orbit));

    print('[Orbit ' + pair.orbit + ' ' + pair.dir + '] pre=' + pair.preN +
        ' post=' + pair.postN);
    print('  Pre dates:', orbPre.aggregate_array('system:time_start')
        .map(function(t) { return ee.Date(t).format('YYYY-MM-dd'); }));
    print('  Post dates:', orbPost.aggregate_array('system:time_start')
        .map(function(t) { return ee.Date(t).format('YYYY-MM-dd'); }));

    var orbPreComp = orbPre.map(applySpeckleFilter).median();
    // 10th percentile for post-event: captures near-max flood extent while
    // rejecting single-date outliers that .min() would propagate.
    var orbPostComp = orbPost.map(applySpeckleFilter)
        .reduce(ee.Reducer.percentile([10]))
        .rename(['VV', 'VH']);

    // Per-orbit VH change detection + Otsu threshold
    var orbDiffVH = orbPostComp.select('VH')
        .subtract(orbPreComp.select('VH'))
        .rename('diff_VH');
    var orbVhResult = computeFloodThreshold(orbDiffVH, 'diff_VH', aoi, floodPlausibleMask);
    var orbThreshVH = ee.Number(orbVhResult.get('threshold'));

    print('  VH — raw:', orbVhResult.get('rawThreshold'),
        '| η:', orbVhResult.get('separability'), '| used:', orbThreshVH);

    perOrbitInputStacks.push(
      orbPreComp.select('VV').rename('VV_pre')
        .addBands(orbPreComp.select('VH').rename('VH_pre'))
        .addBands(orbPostComp.select('VV').rename('VV_post'))
        .addBands(orbPostComp.select('VH').rename('VH_post'))
        .addBands(orbDiffVH.lt(orbThreshVH).rename('seed_mask'))
    );
  }

  // ── Mosaic multi-orbit results ──
  // Seed mask is bundled with the SAR bands so that in overlap zones each
  // pixel's label and input features come from the same orbit.
  var mosaicked = ee.ImageCollection(perOrbitInputStacks).mosaic().clip(aoi);
  var inputStack = mosaicked.select(['VV_pre', 'VH_pre', 'VV_post', 'VH_post']);
  var seedMask = mosaicked.select('seed_mask');

  // Derive composites and change maps from the mosaicked input stack
  var preComposite = inputStack.select(['VV_pre', 'VH_pre'])
      .rename(['VV', 'VH']);
  var postComposite = inputStack.select(['VV_post', 'VH_post'])
      .rename(['VV', 'VH']);

  // Δ_dB = post_dB − pre_dB. Negative → decreased backscatter → flood candidate.
  var diffVV = postComposite.select('VV')
      .subtract(preComposite.select('VV'))
      .rename('diff_VV');
  var diffVH = postComposite.select('VH')
      .subtract(preComposite.select('VH'))
      .rename('diff_VH');

  // ── Permanent water exclusion from seed mask ──
  var floodOnly = seedMask.and(permanentWater.not()).rename('flood_seed');


  // ── Post-processing filters ──
  // 7a. Slope mask (reuses slopeMask computed above for Otsu histogram)
  var floodFlat = floodOnly.updateMask(slopeMask).unmask(0);

  // Terrain diagnostic: fraction of AOI surviving slope filter (lazy print)
  print('Terrain pass rate (slope <' + SHARED_PARAMS.maxSlopeAngle + '°):',
      slopeMask.clip(aoi).reduceRegion({
        reducer: ee.Reducer.mean(), geometry: aoi,
        scale: 100, maxPixels: 1e9, bestEffort: true
      }));

  // 7b. HAND mask (reuses handMask computed above for Otsu histogram)
  var floodHand = floodFlat.updateMask(handMask).unmask(0);

  // 7c. Connected-component filter (per-event threshold)
  var minPx = config.connectivityMinPx;
  var connected = floodHand.selfMask()
      .connectedPixelCount(minPx + 1, true);
  var floodClean = floodHand
      .updateMask(connected.gte(minPx))
      .unmask(0)
      .rename('flood_clean');


  // ── Final 3-class label ──
  // Class 0: Background | Class 1: Flood | Class 2: Permanent water
  // Training note: class 2 should have loss weight = 0 in Python.

  // SAR validity mask: only label pixels where all 4 input bands have data
  var validSarMask = inputStack.mask().reduce(ee.Reducer.min()).gt(0);

  var finalLabel = ee.Image(0)
      .where(floodClean, 1)
      .where(permanentWater, 2)
      .updateMask(validSarMask)
      .clip(aoi)
      .rename('label')
      .toUint8();

  // Pixel-count diagnostics (lazy)
  print('Pixel counts (0=BG, 1=Flood, 2=PermWater):', finalLabel.reduceRegion({
    reducer:    ee.Reducer.frequencyHistogram(),
    geometry:   aoi,
    scale:      SHARED_PARAMS.resolution,
    maxPixels:  1e10,
    bestEffort: true
  }));


  // ── Sentinel-2 visual validation (MNDWI) ──
  var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
      .filterBounds(aoi)
      .filterDate(config.postDateStart,
          ee.Date(config.postDateEnd).advance(1, 'day'))
      .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', SHARED_PARAMS.s2CloudPct))
      .map(maskS2clouds);

  var s2FloodMask = null;
  var s2Composite = null;
  var mndwi       = null;
  var s2Count     = s2.size();

  if (typeof s2Count.getInfo === 'function') {
    var _s2n = s2Count.getInfo();
    print('S2 scenes (cloud <' + SHARED_PARAMS.s2CloudPct + '%):', _s2n);
    if (_s2n === 0) {
      print('⚠ No cloud-free S2 scenes for ' + id + '. S2 validation skipped.');
    } else {
      s2Composite = s2.median().clip(aoi);
      mndwi = s2Composite.normalizedDifference(['B3', 'B11']).rename('MNDWI');
      var s2Water = mndwi.gt(SHARED_PARAMS.mndwiThreshold);
      s2FloodMask = s2Water.and(permanentWater.not())
          .updateMask(validSarMask)
          .rename('s2_flood');
    }
  }

  return {
    id:             id,
    aoi:            aoi,
    crs:            config.crs,
    folder:         config.folder,
    vizEnabled:     config.vizEnabled,
    inputStack:     inputStack,
    seedMask:       seedMask,
    permanentWater: permanentWater,
    floodClean:     floodClean,
    finalLabel:     finalLabel,
    worldCover:     worldCover,
    s2FloodMask:    s2FloodMask,
    s2Composite:    s2Composite,
    mndwi:          mndwi,
    validSarMask:   validSarMask,
    preComposite:   preComposite,
    postComposite:  postComposite,
    diffVH:         diffVH,
    diffVV:         diffVV,
    slope:          slope,
    hand:           hand,
  };
}


// ─── 4. MAIN LOOP: PROCESS ALL EVENTS & QUEUE EXPORTS ──────────────────────
var NODATA_FLOAT = -9999;
var NODATA_UINT8 = 255;

EVENTS.forEach(function(config) {
  var result = processEvent(config);
  if (result === null) return;

  var id = result.id;
  var exportDefaults = {
    region:     result.aoi,
    scale:      SHARED_PARAMS.resolution,
    crs:        result.crs,
    maxPixels:  1e10,
    fileFormat: 'GeoTIFF',
    folder:     result.folder,
    // For large AOIs that timeout, add: fileDimensions: 16384
  };

  // ── Queue export tasks ──
  Export.image.toDrive({
    image:       result.inputStack.unmask(NODATA_FLOAT),
    description: id + '_input_stack',
    folder:      exportDefaults.folder,
    region:      exportDefaults.region,
    scale:       exportDefaults.scale,
    crs:         exportDefaults.crs,
    maxPixels:   exportDefaults.maxPixels,
    fileFormat:  exportDefaults.fileFormat,
    formatOptions: { noData: NODATA_FLOAT },
  });

  // ── Diagnostic exports (uncomment when needed for debugging) ──
  // Export.image.toDrive({
  //   image:       result.seedMask.updateMask(result.validSarMask)
  //                    .unmask(NODATA_UINT8).toUint8(),
  //   description: id + '_seed_mask',
  //   folder:      exportDefaults.folder,
  //   region:      exportDefaults.region,
  //   scale:       exportDefaults.scale,
  //   crs:         exportDefaults.crs,
  //   maxPixels:   exportDefaults.maxPixels,
  //   fileFormat:  exportDefaults.fileFormat,
  //   formatOptions: { noData: NODATA_UINT8 },
  // });

  // Export.image.toDrive({
  //   image:       result.permanentWater.updateMask(result.validSarMask)
  //                    .unmask(NODATA_UINT8).toUint8(),
  //   description: id + '_permanent_water',
  //   folder:      exportDefaults.folder,
  //   region:      exportDefaults.region,
  //   scale:       exportDefaults.scale,
  //   crs:         exportDefaults.crs,
  //   maxPixels:   exportDefaults.maxPixels,
  //   fileFormat:  exportDefaults.fileFormat,
  //   formatOptions: { noData: NODATA_UINT8 },
  // });

  // Export.image.toDrive({
  //   image:       result.floodClean.updateMask(result.validSarMask)
  //                    .unmask(NODATA_UINT8).toUint8(),
  //   description: id + '_flood_clean',
  //   folder:      exportDefaults.folder,
  //   region:      exportDefaults.region,
  //   scale:       exportDefaults.scale,
  //   crs:         exportDefaults.crs,
  //   maxPixels:   exportDefaults.maxPixels,
  //   fileFormat:  exportDefaults.fileFormat,
  //   formatOptions: { noData: NODATA_UINT8 },
  // });

  Export.image.toDrive({
    image:       result.finalLabel.unmask(NODATA_UINT8),
    description: id + '_final_label',
    folder:      exportDefaults.folder,
    region:      exportDefaults.region,
    scale:       exportDefaults.scale,
    crs:         exportDefaults.crs,
    maxPixels:   exportDefaults.maxPixels,
    fileFormat:  exportDefaults.fileFormat,
    formatOptions: { noData: NODATA_UINT8 },
  });

  // ── Intermediate product exports (pipeline visualization figure) ──
  // Only for jakarta_metro_2020 — used by visualize_gee_pipeline.py
  if (id === 'jakarta_metro_2020') {
    // Raw Otsu seed mask (before slope/HAND/connectivity filtering)
    Export.image.toDrive({
      image:       result.seedMask.updateMask(result.validSarMask)
                       .unmask(NODATA_UINT8).toUint8(),
      description: id + '_seed_mask',
      folder:      exportDefaults.folder,
      region:      exportDefaults.region,
      scale:       exportDefaults.scale,
      crs:         exportDefaults.crs,
      maxPixels:   exportDefaults.maxPixels,
      fileFormat:  exportDefaults.fileFormat,
      formatOptions: { noData: NODATA_UINT8 },
    });

    // Slope (continuous, degrees) — for visualizing 5° exclusion zone
    Export.image.toDrive({
      image:       result.slope.clip(result.aoi).unmask(NODATA_FLOAT),
      description: id + '_slope',
      folder:      exportDefaults.folder,
      region:      exportDefaults.region,
      scale:       exportDefaults.scale,
      crs:         exportDefaults.crs,
      maxPixels:   exportDefaults.maxPixels,
      fileFormat:  exportDefaults.fileFormat,
      formatOptions: { noData: NODATA_FLOAT },
    });

    // HAND (continuous, metres) — for visualizing 15 m exclusion zone
    Export.image.toDrive({
      image:       result.hand.unmask(NODATA_FLOAT),
      description: id + '_hand',
      folder:      exportDefaults.folder,
      region:      exportDefaults.region,
      scale:       exportDefaults.scale,
      crs:         exportDefaults.crs,
      maxPixels:   exportDefaults.maxPixels,
      fileFormat:  exportDefaults.fileFormat,
      formatOptions: { noData: NODATA_FLOAT },
    });

    // Permanent water mask
    Export.image.toDrive({
      image:       result.permanentWater.updateMask(result.validSarMask)
                       .unmask(NODATA_UINT8).toUint8(),
      description: id + '_permanent_water',
      folder:      exportDefaults.folder,
      region:      exportDefaults.region,
      scale:       exportDefaults.scale,
      crs:         exportDefaults.crs,
      maxPixels:   exportDefaults.maxPixels,
      fileFormat:  exportDefaults.fileFormat,
      formatOptions: { noData: NODATA_UINT8 },
    });

    print(id + ': 4 intermediate exports queued for pipeline figure');
  }

  Export.image.toDrive({
    image:       result.worldCover.toUint8(),
    description: id + '_landcover',
    folder:      exportDefaults.folder,
    region:      exportDefaults.region,
    scale:       exportDefaults.scale,
    crs:         exportDefaults.crs,
    maxPixels:   exportDefaults.maxPixels,
    fileFormat:  exportDefaults.fileFormat,
    formatOptions: { noData: NODATA_UINT8 },
  });

  var exportCount = 3;
  if (result.s2FloodMask !== null) {
    Export.image.toDrive({
      image:       result.s2FloodMask.unmask(NODATA_UINT8).toUint8(),
      description: id + '_s2_flood_mask',
      folder:      exportDefaults.folder,
      region:      exportDefaults.region,
      scale:       exportDefaults.scale,
      crs:         exportDefaults.crs,
      maxPixels:   exportDefaults.maxPixels,
      fileFormat:  exportDefaults.fileFormat,
      formatOptions: { noData: NODATA_UINT8 },
    });
    exportCount = 4;
  }

  print(id + ': ' + exportCount + ' export tasks queued → ' + result.folder);

  // ── Visualization layers (only for vizEnabled events) ──
  if (result.vizEnabled) {
    Map.centerObject(result.aoi, 10);

    // SAR composites
    Map.addLayer(result.preComposite,
        {min: -25, max: 0, bands: ['VV']},
        id + ' Pre VV', false);
    Map.addLayer(result.postComposite,
        {min: -25, max: 0, bands: ['VV']},
        id + ' Post VV', false);
    Map.addLayer(result.preComposite,
        {min: -30, max: -5, bands: ['VH']},
        id + ' Pre VH', false);
    Map.addLayer(result.postComposite,
        {min: -30, max: -5, bands: ['VH']},
        id + ' Post VH', false);

    // Change images
    Map.addLayer(result.diffVH,
        {min: -5, max: 5, palette: ['blue', 'white', 'red']},
        id + ' VH Δ_dB', false);
    Map.addLayer(result.diffVV,
        {min: -5, max: 5, palette: ['blue', 'white', 'red']},
        id + ' VV Δ_dB', false);

    // Masks and labels
    Map.addLayer(result.seedMask.selfMask(),
        {min: 0, max: 1, palette: ['black', 'cyan']},
        id + ' Seed Mask', false);
    Map.addLayer(result.permanentWater.selfMask(),
        {min: 0, max: 1, palette: ['black', 'blue']},
        id + ' Perm Water', false);
    Map.addLayer(result.floodClean.selfMask(),
        {min: 0, max: 1, palette: ['black', 'red']},
        id + ' Flood', true);
    Map.addLayer(result.finalLabel,
        {min: 0, max: 2, palette: ['gray', 'red', 'blue']},
        id + ' Label', false);

    // Land cover
    Map.addLayer(result.worldCover,
        {min: 10, max: 100, palette: [
          '006400', 'ffbb22', 'ffff4c', 'f096ff', 'fa0000',
          'b4b4b4', 'f0f0f0', '0064c8', '0096a0', '00cf75', 'fae6a0']},
        id + ' WorldCover', false);

    // S2 validation layers
    if (result.s2Composite !== null) {
      Map.addLayer(result.s2Composite,
          {min: 0, max: 0.3, bands: ['B4', 'B3', 'B2']},
          id + ' S2 True Color', false);
      Map.addLayer(result.mndwi,
          {min: -0.5, max: 0.5, palette: ['brown', 'white', 'blue']},
          id + ' S2 MNDWI', false);
      Map.addLayer(result.s2FloodMask.selfMask(),
          {min: 0, max: 1, palette: ['black', 'cyan']},
          id + ' S2 Flood', false);
    }
  }
});
print('');
print('═══════════════════════════════════════════════════════════════');
print('All events processed. Check the Tasks tab to run exports.');
print('═══════════════════════════════════════════════════════════════');
