# VayuPulse

An Indian metropolitan air-quality intelligence and six-hour severe smog early-warning platform tracking six urban areas to help municipal health officers, university campuses, and operations teams anticipate hazardous air events.

## Language

**Monitoring Station**:
One of six tracked Indian metropolitan coordinates (`Gurugram`, `Delhi`, `Mumbai`, `Bengaluru`, `Pune`, `Kolkata`) paired with its geographic region and climate zone.
_Avoid_: City, location, sensor, site

**Hourly Observation**:
A single timestamped environmental snapshot for one `Monitoring Station` pairing air-pollutant concentrations with concurrent meteorological conditions.
_Avoid_: Row, record, data point, sample

**Forecast Horizon**:
The fixed six-hour forward window (`t + 6h`) over which the platform projects upcoming air-quality risk.
_Avoid_: Lead time, offset, lookahead

**Severe Smog Alert**:
A binary early-warning condition triggered when a `Monitoring Station` reaches or exceeds a US AQI of 200 (Very Unhealthy or Hazardous) at the end of the `Forecast Horizon`.
_Avoid_: Pollution event, bad air, positive class, spike

**Quality Gate**:
A mandatory six-dimension set of data-integrity rules (accuracy, completeness, consistency, validity, uniqueness, timeliness) that every batch of `Hourly Observations` must pass before entering curated analysis or forecasting.
_Avoid_: Validator, sanity check, filter

**Quarantine Payload**:
A deliberately malformed or out-of-policy batch of records used strictly to test that each `Quality Gate` catches and isolates invalid inputs without touching curated records.
_Avoid_: Fake data, dirty test set

**Advisory Bulletin**:
A published Indian air-quality news headline collected to analyze public media attention and dominant pollution narratives across `Monitoring Stations`.
_Avoid_: Article, text row, news item

**Champion Pipeline**:
The highest-scoring end-to-end preprocessing and forecasting workflow promoted from controlled experiments for reusable deployment.
_Avoid_: Final model, best script
