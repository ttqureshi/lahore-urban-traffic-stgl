# E8c: do busier areas have worse air on average? (between-sensor check)

Script: `phase1/models/fm_adapter/pm25_between_areas.py` (CPU, seconds). Data: `output2/external/pm25_zones/zone_hourly.parquet`,
`segment_to_sensor.parquet` (1.5 km zones), `graph/segments.parquet`, `external/openaq/locations.csv`.

## What was computed
- For each of the 7 usable sensors: mean and median PM2.5 over all hours with PM2.5, and over the "paired" hours, i.e.
  hours when PM2.5 and zone traffic are both present (2,028–2,469 hours per sensor).
- Over the paired hours, the zone's mean `congestion_score` and mean `congested_length_share`. The second is the
  length-weighted red/dark-red share of the seen road length. Both use valid cells only (frac_observed ≥ 0.5,
  non-masked segments); hours without traffic are left out, never filled.
- An hour-anomaly version: PM2.5 minus the city-wide mean of the sensors reporting that hour (at least 3 sensors),
  averaged per sensor. This compares the sensors on the same hours, so their different data gaps don't bias the
  comparison.
- Pearson and Spearman correlations across the 7 sensors, with exact two-sided permutation p-values over all
  7! = 5,040 orderings.

## Result
Mean congestion vs mean PM2.5:

| Version | Pearson r (p) | Spearman ρ (p) |
|---|---|---|
| Raw | −0.18 (0.71) | −0.18 (0.71) |
| Hour-anomaly | −0.20 (0.69) | −0.07 (0.91) |

Using the length-weighted red share instead, the correlations are weakly positive, but none is significant:
Spearman +0.32 (p = 0.50) raw and +0.43 (p = 0.35) anomaly.

The sensors differ by only about ±5 µg/m³ in mean PM2.5 (range 47.8–56.6 µg/m³). That gap is small next to the
city-wide level and next to the uncertainty of low-cost sensors.

## How to read it
- **n = 7.** With 7 points, even a true correlation of about 0.7 would often fail to reach p < 0.05; the test has very
  low power. "No significant association" therefore does **not** mean "no effect". It means these data cannot detect
  one between areas.
- **Association only.** Nothing here supports a causal claim.
- **The traffic measure is relative.** The congestion score is Google's relative colour state, not vehicle counts or
  emissions. A busy road at free flow scores 0, so the score may rank areas by delay rather than by emissions.

## Confounders and caveats
- **Sensor type:** all 7 are the same low-cost model (AirGradient O-1PST, operated by The Urban Unit), none a reference
  monitor. That removes between-type bias, but low-cost sensors overread in humid air and units can differ in
  calibration.
- **Distance to the road:** the nearest mapped main road ranges from 0.07 km (Gulberg III) to 0.72 km (DHA, Learning
  Alliance). Siting (kerbside vs inside a campus) can matter more than average congestion in the zone.
- **Other sources:** industry, brick kilns (mostly on the city's edges), construction dust, waste burning, and
  smaller roads not in our graph (only main roads are mapped).
- **Zone overlap:** Gulberg III and Forman Christian College share 35 segments; the two DHA sensors share 19. The 7
  points are not fully independent.
- **Season:** June–October. The monsoon washes out PM2.5 and raises humidity, and the winter smog season is not
  covered.
