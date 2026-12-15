#!/usr/bin/env python3
"""
Cross-match all-sky camera transients against external alert lists.

Usage
    # any alert list exported as CSV (TNS search export, a Lasair/ALeRCE/Fink/ANTARES
    # query result, GCN notices you saved, IceCube, a nova list, ...):
    python crossmatch_alerts.py OUTDIR/objects.csv alerts.csv --out matches.csv

    # bright fireballs from NASA/JPL CNEOS for the same night (needs internet):
    python crossmatch_alerts.py OUTDIR/objects.csv --cneos --model OUTDIR/wcs_model.json

What counts as a match
    * position: the alert lies within --radius-arcmin of the object's sky track
      (distance to the great-circle path through all of its vertices), plus the
      alert's own position error if the file has one (--err-col);
    * time: the alert time falls inside the camera exposure(s) that saw the object,
      widened by --time-window-s.  Use --any-time for slowly evolving sources
      (supernovae, novae, variable stars) where the alert may come days later.

Alert CSV columns are recognised automatically (case-insensitive):
    RA   : ra, ra_deg, raj2000, ra (deg), ramean, ... (degrees or hh:mm:ss)
    Dec  : dec, dec_deg, dej2000, decl, dec (deg), decmean, ... (degrees or dd:mm:ss)
    time : mjd, jd, time, time_utc, date, discoverydate, discovery date (ut),
           trigger_time, t0, obs_time, midpointmjdtai, ...  (ISO string, JD or MJD)
    name : name, id, objectid, alert_id, diaobjectid, diasourceid, source_id, ...
Override with --ra-col/--dec-col/--time-col/--name-col if needed.
"""
import argparse, csv, json, math, re, sys
import numpy as np

import warnings; warnings.filterwarnings("ignore")
from astropy.utils import iers
iers.conf.auto_download = False
iers.conf.iers_degraded_accuracy = "ignore"
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, Angle

RA_KEYS = ["ra", "ra_deg", "raj2000", "ra (deg)", "ramean", "ra_j2000", "right_ascension", "radeg"]
DEC_KEYS = ["dec", "dec_deg", "dej2000", "decl", "dec (deg)", "decmean", "dec_j2000", "declination", "decdeg"]
TIME_KEYS = ["mjd", "jd", "time_utc", "time", "date", "discoverydate", "discovery date (ut)", "trigger_time",
             "t0", "obs_time", "midpointmjdtai", "eventtime", "event_time", "isot", "datetime", "utc"]
NAME_KEYS = ["name", "id", "objectid", "alert_id", "diaobjectid", "diasourceid", "source_id", "event", "trigger"]


def pick(cols, keys, override):
    if override:
        return override
    low = {c.lower().strip(): c for c in cols}
    for k in keys:
        if k in low:
            return low[k]
    return None


def parse_angle(v, is_ra):
    v = str(v).strip()
    if re.fullmatch(r"[-+]?\d+(\.\d*)?([eE][-+]?\d+)?", v):
        return float(v)
    return Angle(v, unit=u.hourangle if is_ra else u.deg).deg


def parse_time(v):
    v = str(v).strip()
    try:
        x = float(v)
        if x > 2_400_000:
            return Time(x, format="jd", scale="utc")
        if 10_000 < x < 100_000:
            return Time(x, format="mjd", scale="utc")
    except ValueError:
        pass
    return Time(v.replace("Z", "").replace("/", "-"), scale="utc")


def load_alerts(path, a):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8-sig")))
    if not rows:
        return []
    cols = rows[0].keys()
    rc, dc = pick(cols, RA_KEYS, a.ra_col), pick(cols, DEC_KEYS, a.dec_col)
    tc, nc = pick(cols, TIME_KEYS, a.time_col), pick(cols, NAME_KEYS, a.name_col)
    if not rc or not dc:
        sys.exit(f"{path}: could not find RA/Dec columns in {list(cols)}; use --ra-col/--dec-col")
    print(f"{path}: {len(rows)} alerts; RA={rc!r} Dec={dc!r} time={tc!r} name={nc!r}")
    out = []
    for i, r in enumerate(rows):
        try:
            al = dict(name=r.get(nc, f"row{i}") if nc else f"row{i}", ra=parse_angle(r[rc], True),
                      dec=parse_angle(r[dc], False), source=path,
                      t=parse_time(r[tc]) if tc and r.get(tc) else None,
                      err_arcmin=float(r[a.err_col]) * a.err_scale if a.err_col and r.get(a.err_col) else 0.0)
            out.append(al)
        except Exception as e:                         # noqa: BLE001
            print(f"   skipping row {i}: {e}")
    return out


def load_objects(path):
    objs = []
    for r in csv.DictReader(open(path)):
        if not r.get("track_radec"):
            sys.exit(f"{path} has no sky coordinates - rerun detect_transients.py with astropy installed")
        tr = [tuple(map(float, p.split(":"))) for p in r["track_radec"].split(";")]
        r["track"] = np.array(tr)
        r["t1"] = Time(r["t_first_utc"], scale="utc"); r["t2"] = Time(r["t_last_utc"], scale="utc")
        r["exp"] = float(r["exposure_s"] or 0)
        objs.append(r)
    return objs


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def dist_to_track(ra, dec, track):
    """Angular distance (deg) from a point to a polyline of great-circle arcs."""
    p = unit(ra, dec)
    V = unit(track[:, 0], track[:, 1])
    best = float(np.degrees(np.arccos(np.clip(V @ p, -1, 1))).min())
    for a, b in zip(V[:-1], V[1:]):
        n = np.cross(a, b); nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        q = p - (p @ n) * n; qn = np.linalg.norm(q)
        if qn < 1e-12:
            continue
        q /= qn
        # is the foot of the perpendicular between a and b?
        if np.cross(a, q) @ n >= 0 and np.cross(q, b) @ n >= 0:
            best = min(best, float(np.degrees(np.arcsin(min(1.0, abs(p @ n))))))
    return best


def crossmatch(objs, alerts, a):
    out = []
    for al in alerts:
        for o in objs:
            if not a.any_time and al["t"] is not None:
                lo = o["t1"] - (o["exp"] + a.time_window_s) * u.s
                hi = o["t2"] + (o["exp"] + a.time_window_s) * u.s
                if not (lo <= al["t"] <= hi):
                    continue
            elif not a.any_time and al["t"] is None:
                continue
            sep = dist_to_track(al["ra"], al["dec"], o["track"]) * 60
            r = math.hypot(a.radius_arcmin, al["err_arcmin"])
            if sep <= r:
                dt = (al["t"] - o["t1"]).to_value(u.s) if al["t"] is not None else ""
                out.append(dict(object=o["object"], obj_class=o["class"], obj_t_first_utc=o["t_first_utc"],
                                obj_ra=o["ra_deg"], obj_dec=o["dec_deg"], alert=al["name"], alert_source=al["source"],
                                alert_ra=round(al["ra"], 5), alert_dec=round(al["dec"], 5),
                                alert_time_utc=al["t"].isot if al["t"] is not None else "",
                                sep_arcmin=round(sep, 2), dt_s=round(dt, 1) if dt != "" else "",
                                match_radius_arcmin=round(r, 2)))
    return out


# --------------------------------------------------------------- NASA/JPL CNEOS fireballs
def cneos_fireballs(t1, t2, site):
    """Fireballs reported by US Government sensors (CNEOS) between t1 and t2, with
    the direction in which they would have appeared from `site` (RA/Dec, alt)."""
    import urllib.request
    url = (f"https://ssd-api.jpl.nasa.gov/fireball.api?date-min={t1.strftime('%Y-%m-%dT%H:%M:%S')}"
           f"&date-max={t2.strftime('%Y-%m-%dT%H:%M:%S')}&req-loc=true")
    data = json.load(urllib.request.urlopen(url, timeout=30))
    out = []
    for rec in data.get("data", []):
        r = dict(zip(data["fields"], rec))
        lat = float(r["lat"]) * (1 if r["lat-dir"] == "N" else -1)
        lon = float(r["lon"]) * (1 if r["lon-dir"] == "E" else -1)
        h_km = float(r["alt"]) if r.get("alt") else 40.0       # typical burst height if not given
        t = Time(r["date"], scale="utc")
        ra, dec, alt = sky_direction(lat, lon, h_km, t, site)
        out.append(dict(name=f"CNEOS {r['date']}", ra=ra, dec=dec, t=t, source="CNEOS", err_arcmin=60.0,
                        alt=alt, energy=r.get("energy")))
    return out, url


def sky_direction(lat, lon, h_km, t, site):
    """Direction (RA, Dec ICRS deg; altitude deg) of a point at lat/lon/height seen from site."""
    from astropy.coordinates import EarthLocation, AltAz
    obs = EarthLocation(lat=site[0] * u.deg, lon=site[1] * u.deg, height=site[2] * u.m)
    tgt = EarthLocation(lat=lat * u.deg, lon=lon * u.deg, height=h_km * u.km)
    d = np.array([(tgt.x - obs.x).to_value(u.m), (tgt.y - obs.y).to_value(u.m), (tgt.z - obs.z).to_value(u.m)])
    la, lo = math.radians(site[0]), math.radians(site[1])
    e = np.array([-math.sin(lo), math.cos(lo), 0.0])
    n = np.array([-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)])
    up = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    E, N, U = d @ e, d @ n, d @ up
    alt = math.degrees(math.atan2(U, math.hypot(E, N)))
    az = math.degrees(math.atan2(E, N)) % 360
    c = SkyCoord(alt=alt * u.deg, az=az * u.deg, frame=AltAz(obstime=t, location=obs)).icrs
    return float(c.ra.deg), float(c.dec.deg), alt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("objects", help="objects.csv written by detect_transients.py")
    ap.add_argument("alerts", nargs="*", help="alert list(s) as CSV")
    ap.add_argument("--out", default="matches.csv")
    ap.add_argument("--radius-arcmin", type=float, default=15.0,
                    help="match radius around the track (default 15 = ~4.5 x the camera's 3.4 arcmin rms)")
    ap.add_argument("--time-window-s", type=float, default=60.0, help="extra time tolerance either side")
    ap.add_argument("--any-time", action="store_true", help="ignore time (slow transients, known variables)")
    ap.add_argument("--ra-col"); ap.add_argument("--dec-col"); ap.add_argument("--time-col"); ap.add_argument("--name-col")
    ap.add_argument("--err-col", help="alert positional error column")
    ap.add_argument("--err-scale", type=float, default=1.0, help="multiply --err-col by this to get arcmin")
    ap.add_argument("--cneos", action="store_true", help="also fetch NASA/JPL CNEOS fireballs for the night")
    ap.add_argument("--model", help="wcs_model.json (site for --cneos)")
    a = ap.parse_args()

    objs = load_objects(a.objects)
    print(f"{a.objects}: {len(objs)} objects")
    alerts = []
    for p in a.alerts:
        alerts += load_alerts(p, a)
    if a.cneos:
        site = json.load(open(a.model))["site"] if a.model else (-43.9856, 170.4650, 1029.0)
        t1 = min(o["t1"] for o in objs) - 1 * u.hour; t2 = max(o["t2"] for o in objs) + 1 * u.hour
        try:
            fb, url = cneos_fireballs(t1.datetime, t2.datetime, site)
            print(f"CNEOS: {len(fb)} fireballs ({url})")
            for f_ in fb:
                print(f"   {f_['name']}: alt {f_['alt']:.1f} deg from site " + ("(below horizon)" if f_["alt"] < 0 else ""))
            alerts += [f_ for f_ in fb if f_["alt"] > 0]
        except Exception as e:                     # noqa: BLE001
            print(f"CNEOS query failed: {e}")
    m = crossmatch(objs, alerts, a)
    cols = ["object", "obj_class", "obj_t_first_utc", "obj_ra", "obj_dec", "alert", "alert_source", "alert_ra",
            "alert_dec", "alert_time_utc", "sep_arcmin", "dt_s", "match_radius_arcmin"]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(m)
    print(f"{len(m)} matches -> {a.out}")
    for r in m:
        print(f"   object {r['object']} ({r['obj_class']}) <-> {r['alert']}: {r['sep_arcmin']} arcmin, dt {r['dt_s']} s")


if __name__ == "__main__":
    main()
