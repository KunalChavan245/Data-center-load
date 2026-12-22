"""Settings shared by every part: zones, dates, rates and data sources."""

TZ = "America/New_York"

START = "2018-07-01"  # zone data begins here

SMOKE_END = "2026-11-30"

BASE_YEAR = 2019  # first full year of zone data

FC_START = "2021-03-01"  # archived GFS temperature forecasts begin

TREATED = "DOM"

CONTROLS = ["AE", "DPL", "JC", "PS", "RECO", "ME", "PN", "DUQ", "EKPC", "DEOK", "PE"]

FORECAST_ZONES = ["DOM", "AEP", "CE", "PS", "PE", "ATSI", "PL", "BC", "PEP", "AP"]

RATES = [0.0025, 0.005, 0.01, 0.05]

QUANTILES = [0.1, 0.5, 0.9]

N_BOOT = 500

REFRESH_DAYS = 30  # re-download PUDL files older than this

PUDL_BASES = [
    "https://s3.us-west-2.amazonaws.com/pudl.catalyst.coop/nightly/",
    "https://s3.us-west-2.amazonaws.com/pudl.catalyst.coop/stable/",
]

EIA_CSV = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_{kind}_{year}_{half}.csv"

ZONE_POINTS = {
    "AE": [(39.45, -74.60)],
    "AEP": [(39.96, -83.00), (38.35, -81.63)],
    "AP": [(40.30, -79.54)],
    "ATSI": [(41.50, -81.69)],
    "BC": [(39.29, -76.61)],
    "CE": [(41.88, -87.63)],
    "DAY": [(39.76, -84.19)],
    "DEOK": [(39.10, -84.51)],
    "DOM": [(39.04, -77.49), (37.54, -77.44)],
    "DPL": [(39.16, -75.52)],
    "DUQ": [(40.44, -79.99)],
    "EKPC": [(37.99, -84.18)],
    "JC": [(40.80, -74.48)],
    "ME": [(40.34, -75.93)],
    "PE": [(39.95, -75.17)],
    "PEP": [(38.91, -77.04)],
    "PL": [(40.60, -75.49)],
    "PN": [(40.33, -78.92)],
    "PS": [(40.74, -74.17)],
    "RECO": [(41.09, -74.14)],
}

ZONE_ALIASES = {
    "AECO": "AE", "APS": "AP", "BGE": "BC", "COMED": "CE", "DAYTON": "DAY", "DLCO": "DUQ",
    "JCPL": "JC", "METED": "ME", "PECO": "PE", "PEPCO": "PEP", "PPL": "PL", "PENELEC": "PN",
    "PSEG": "PS", "DUKE": "DEOK",
}
