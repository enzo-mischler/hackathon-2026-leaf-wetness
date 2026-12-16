"""Daily weather phenomena observed by Météo-France (fog, mist, storm, hail, frost, ice, snow).

Source: "Données climatologiques de base - quotidiennes", files Q_<dep>_*_autres-parametres.csv.gz
https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-quotidiennes/ (licence ouverte 2.0)
Only the columns of KEEP are read. The same files hold a leaf wetness column (DHUMEC) and dew
observations (ROSEE): they are never read. The test years (2024, 2026) are dropped here.
"""
import gzip, io, os, sys, urllib.request
import pandas as pd
URL = "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/QUOT/Q_{}_{}_autres-parametres.csv.gz"
KEEP = ["NUM_POSTE", "LAT", "LON", "ALTI", "AAAAMMJJ", "NEIG", "BROU", "ORAG", "ORAGE", "GRESIL", "GRELE", "VERGLAS", "GELEE", "BRUME", "ECLAIR"]
out = sys.argv[1]
for dep in sys.argv[2:]:
    for per in ("previous-1950-2024", "latest-2025-2026"):
        f = os.path.join(out, f"{dep}_{per}.parquet")
        if os.path.exists(f):
            continue
        raw = gzip.decompress(urllib.request.urlopen(URL.format(dep, per), timeout=120).read())
        parts = [c[(c.AAAAMMJJ >= 20150101) & ~c.AAAAMMJJ.floordiv(10000).isin([2024, 2026])]
                 for c in pd.read_csv(io.BytesIO(raw), sep=";", usecols=lambda c: c in KEEP, chunksize=200000)]
        x = pd.concat(parts); x.to_parquet(f); print(dep, per, len(x), x.NUM_POSTE.nunique(), flush=True)
