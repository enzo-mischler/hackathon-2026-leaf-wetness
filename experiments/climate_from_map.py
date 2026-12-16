"""Climate type (Joly et al. 2010) of the training stations, read on Figure 1 of the subject.

    pdfimages -f 2 -l 2 -png docs/Hackathon_sujet.pdf DIR/m ; python experiments/climate_from_map.py DIR

The 14 test markers (coordinates and climate type given in the subject) locate the map and check the
reading. The marker hides the colour under it: the type is the majority in a ring around the marker.
"""
import json, os, sys
import numpy as np, pandas as pd
from PIL import Image
im = np.asarray(Image.open(sys.argv[1] + "/m-000.png").convert("RGB")).astype(float)
LEG = {k: im[y, 267] for k, y in {1: 1300, 2: 1350, 3: 1400, 4: 1450, 5: 1500, 6: 1550, 7: 1600, 8: 1650}.items()}
PIX = {"80557001": (724, 213, 3), "29179002": (128, 358, 5), "61328003": (494, 352, 3), "35240002": (332, 420, 4),
       "88304005": (977, 400, 2), "68028003": (1078, 403, 2), "49215002": (462, 546, 4), "39130003": (967, 618, 1),
       "63189002": (704, 732, 1), "17353002": (382, 682, 5), "24340001": (502, 826, 7), "84007004": (893, 938, 8),
       "31035002": (595, 989, 7), "11170004": (740, 1036, 8)}
r = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
rd = lambda s: pd.read_csv(f"{r}/{s}/stations.csv", dtype={"station_id": str}).set_index("station_id")
te, tr = rd("test"), rd("train")
def B(s):
    x, y = s.longitude.values - 2.5, s.latitude.values - 46.5
    return np.c_[np.ones(len(x)), x, y, x * y, x * x, y * y]
ids = list(PIX); xy = np.array([PIX[i][:2] for i in ids], float)
co = np.linalg.lstsq(B(te.loc[ids]), xy, rcond=None)[0]
print("position error on the 14 markers (pixels), max:", np.abs(B(te.loc[ids]) @ co - xy).max().round(1))
C = np.array(list(LEG.values())); N = list(LEG)
yy, xx = np.mgrid[:1250, :im.shape[1]]
def votes(x, y, r0=16, r1=24):
    m = (np.hypot(xx - x, yy - y) >= r0) & (np.hypot(xx - x, yy - y) <= r1)
    D = np.abs(im[:1250][m][:, None] - C[None]).max(2)
    c = D.argmin(1)[D.min(1) < 12]
    v = pd.Series([N[j] for j in c]).value_counts(normalize=True)
    return v.round(2).head(3).to_dict(), len(c)
for i, (x, y) in zip(ids, xy):
    v, n = votes(x, y); print("test ", te.name[i][:22].ljust(22), "subject", PIX[i][2], "read", v, n)
m = tr[~tr.index.str.startswith("97") & (tr.index != "20303002")]; out = {}
for i, (x, y) in zip(m.index, B(m) @ co):
    v, n = votes(x, y); out[i] = int(next(iter(v))) if v else None
    print("train", i, tr.name[i][:22].ljust(22), v, n)
print(pd.Series(out).value_counts().sort_index().to_dict())
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "climate.json"), "w"), indent=0)
