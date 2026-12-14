"""Download the external data: ERA5 reanalysis at each station, through the Open-Meteo archive API.

One CSV file per station (hourly, UTC, 2015-01-01 to 2026-12-07), written to
<out>/openmeteo/<station_id>.csv. The exact URL of each file is listed in src/external_data.md.
The files contain no leaf wetness measurement and nothing measured at the stations.

Usage
-----
    python scripts/download_external.py --stations data/train/stations.csv data/test/stations.csv \
                                        --out data/external
"""
import argparse
import os
import time
import urllib.request

import pandas as pd

VARIABLES = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "cloud_cover", "cloud_cover_low",
             "cloud_cover_mid", "cloud_cover_high", "shortwave_radiation", "wind_speed_10m",
             "precipitation", "surface_pressure", "soil_moisture_0_to_7cm", "soil_temperature_0_to_7cm"]
START, END = "2015-01-01", "2026-12-07"


def url(lat, lon):
    return ("https://archive-api.open-meteo.com/v1/archive?latitude=%s&longitude=%s&start_date=%s&end_date=%s"
            "&hourly=%s&models=era5&timezone=GMT&format=csv" % (lat, lon, START, END, ",".join(VARIABLES)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", nargs="+", required=True)
    ap.add_argument("--out", default="data/external")
    ap.add_argument("--list", help="write the list of URLs (markdown table rows) to this file")
    a = ap.parse_args()
    st = pd.concat([pd.read_csv(f, dtype={"station_id": str}) for f in a.stations]).drop_duplicates("station_id")
    os.makedirs(os.path.join(a.out, "openmeteo"), exist_ok=True)
    rows = []
    for r in st.sort_values("station_id").itertuples():
        u = url(r.latitude, r.longitude)
        path = os.path.join(a.out, "openmeteo", f"{r.station_id}.csv")
        rows.append(f"| `openmeteo/{r.station_id}.csv` | {u} |")
        if os.path.exists(path) and os.path.getsize(path) > 10 ** 6:
            continue
        for attempt in range(6):
            try:
                with urllib.request.urlopen(u, timeout=300) as resp:
                    data = resp.read()
                if len(data) < 10 ** 6:
                    raise ValueError("short answer: " + data[:200].decode(errors="replace"))
                with open(path, "wb") as f:
                    f.write(data)
                print(r.station_id, len(data), flush=True)
                break
            except Exception as e:  # rate limit or network error: wait and retry
                print(r.station_id, "retry", attempt, str(e)[:150], flush=True)
                time.sleep(70)
        time.sleep(8)
    if a.list:
        with open(a.list, "w") as f:
            f.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
