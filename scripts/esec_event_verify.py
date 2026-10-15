"""Verify ESEC reference locations for the events used in the location test.

For every event with at least one location estimate, record what the catalog
says about the reference point (stated uncertainty, which point the lat/lon
refers to, runout length, data quality) and flag anything that makes the
reference itself questionable. Events are then grouped by how the three
method families (picks = a4, env-loc, AmpLoc) compare with the reference.

Output: data/esec_loc/event_verification.csv
"""
import numpy as np
import pandas as pd

D = "data/esec_loc/"
FAMILIES = {"a4": "pick", "enveloc": "env", "amploc": "amp"}
AGREE_KM, DISAGREE_KM = 3.0, 10.0


def km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


ev = pd.read_csv(D + "events.csv")
err = pd.read_csv(D + "errors_all_methods.csv")
wide = err.pivot_table(index="eventid", columns="method", values="err").add_prefix("err_")
ev = ev.merge(wide, left_on="eventid", right_index=True, how="inner")

ev["ref_to_top_km"] = km(ev.latitude, ev.longitude, ev.topLat, ev.topLon)
ev["ref_to_toe_km"] = km(ev.latitude, ev.longitude, ev.toeLat, ev.toeLon)
ev["top_to_toe_km"] = km(ev.topLat, ev.topLon, ev.toeLat, ev.toeLon)
ev["runout_km"] = ev.l / 1000


def ref_point(r):
    if np.isnan(r.ref_to_top_km) and np.isnan(r.ref_to_toe_km):
        return "no top/toe given"
    if r.ref_to_top_km < 0.1:
        return "top (source)"
    if r.ref_to_toe_km < 0.1:
        return "toe (deposit)"
    return "neither"


def flags(r):
    f = []
    if not r.locuncertKm > 0:
        f.append("uncertainty not stated")
    if r.ref_point in ("no top/toe given", "neither"):
        f.append("ref point type unknown")
    # straight-line top-toe should not exceed path length by much
    if r.runout_km > 0 and r.top_to_toe_km > 1.5 * r.runout_km:
        f.append(f"top-toe {r.top_to_toe_km:.1f} km > runout {r.runout_km:.1f} km")
    if r.top_to_toe_km > 2:
        f.append(f"long runout ({r.top_to_toe_km:.1f} km top-toe)")
    if r.otherdataquality1to5 <= 3:
        f.append(f"quality {r.otherdataquality1to5}/5")
    return "; ".join(f)


ev["ref_point"] = ev.apply(ref_point, axis=1)
ev["flags"] = ev.apply(flags, axis=1)

fam_cols = [f"err_{m}" for m in FAMILIES if f"err_{m}" in ev]
fam = ev[fam_cols]
ev["n_families"] = fam.notna().sum(axis=1)
ev["fam_min_km"], ev["fam_max_km"] = fam.min(axis=1), fam.max(axis=1)
ev["group"] = np.select(
    [(ev.n_families >= 2) & (ev.fam_max_km <= AGREE_KM), ev.fam_max_km >= DISAGREE_KM],
    ["agree", "disagree"], "mixed")

cols = ["eventid", "name", "start", "type", "otherdataquality1to5", "datlocation",
        "latitude", "longitude", "locuncertKm", "ref_point", "ref_to_top_km", "ref_to_toe_km",
        "top_to_toe_km", "runout_km", "n_families", "fam_min_km", "fam_max_km", "group", "flags"]
cols += [c for c in ["err_a4", "err_a3", "err_analyst", "err_enveloc", "err_amploc"] if c in ev]
out = ev[cols].sort_values(["group", "fam_max_km"])
out.to_csv(D + "event_verification.csv", index=False)

pd.set_option("display.width", 250, "display.max_colwidth", 60)
print(out.group.value_counts().to_string(), "\n")
print(pd.crosstab(out.group, out.ref_point), "\n")
print(out.groupby("group")[["locuncertKm", "top_to_toe_km"]].median().round(2), "\n")
for g in ["agree", "disagree", "mixed"]:
    print(f"--- {g}")
    print(out[out.group == g][["eventid", "name", "type", "locuncertKm", "ref_point",
                               "top_to_toe_km", "fam_min_km", "fam_max_km", "flags"]]
          .round(2).to_string(index=False))
