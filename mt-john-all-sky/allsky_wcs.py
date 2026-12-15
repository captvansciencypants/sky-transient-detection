#!/usr/bin/env python3
"""
Astrometric calibration (a "WCS") for an all-sky fisheye camera.

The camera never moves, so the fixed part of the problem is

    pixel (x, y)  <->  horizon coordinates (altitude, azimuth)

and sky coordinates follow from the observation time and site:

    (alt, az, time, site)  <->  (RA, Dec)  [ICRS, J2000]

Camera model (all angles in radians)
    1. a star at (alt, az) is a unit vector v = (E, N, Up)
    2. small tilt of the optical axis away from the zenith: v' = R(tx, ty) v
    3. camera zenith angle z = arccos(v'_up), camera azimuth a = atan2(v'_E, v'_N)
    4. radial lens law  r = f1 z + f2 z^2 + f3 z^3  (equidistant fisheye + distortion)
    5. pixel x = x0 + r cos(theta0 + s a),  y = y0 + r sin(theta0 + s a)
       (s = +/-1: the image is mirrored when looking up at the sky)
Free parameters: x0, y0, theta0, f1, f2, f3, tx, ty   (s found by search)

The parameters are fitted by least squares to catalogue stars (Yale Bright
Star Catalogue, V <= 5) matched to stars detected in several frames spread
through the night.  Star positions are computed with astropy, including
precession/nutation/aberration and atmospheric refraction, so the fitted model
maps pixels to the true (unrefracted) sky.
"""
import csv, json, math, os, warnings
import numpy as np
import cv2

warnings.filterwarnings("ignore")
from astropy.utils import iers
iers.conf.auto_download = False          # work offline; arcsec-level UT1 error is irrelevant here
iers.conf.iers_degraded_accuracy = "ignore"
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import EarthLocation, AltAz, SkyCoord, ICRS, get_body
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))

SITES = {
    # name: (lat deg, lon deg east, height m)
    "mtjohn": (-43.9856, 170.4650, 1029.0),     # University of Canterbury Mt John Observatory
    "uc-ilam": (-43.5225, 172.5810, 20.0),      # University of Canterbury, Ilam campus, Christchurch
}


# ---------------------------------------------------------------- catalogue
def load_catalogue(path=None, vmax=5.0):
    path = path or os.path.join(HERE, "bright_stars.csv")
    ra, dec, v, name = [], [], [], []
    for r in csv.DictReader(open(path)):
        if float(r["vmag"]) <= vmax:
            ra.append(float(r["ra_deg"])); dec.append(float(r["dec_deg"]))
            v.append(float(r["vmag"])); name.append(r["name"])
    return np.array(ra), np.array(dec), np.array(v), np.array(name)


def location(site):
    lat, lon, h = site
    return EarthLocation(lat=lat * u.deg, lon=lon * u.deg, height=h * u.m)


def altaz_frame(t, loc, refraction=True):
    if not refraction:
        return AltAz(obstime=t, location=loc)
    p = 1013.25 * math.exp(-loc.height.to_value(u.m) / 8400.0)   # standard atmosphere
    return AltAz(obstime=t, location=loc, pressure=p * u.hPa, temperature=10 * u.deg_C,
                 relative_humidity=0.5, obswl=0.55 * u.um)


def catalogue_altaz(ra, dec, t, loc):
    c = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs").transform_to(altaz_frame(t, loc))
    return c.alt.rad, c.az.rad


# ------------------------------------------------------------------- model
PNAMES = ["x0", "y0", "theta0", "f1", "f2", "f3", "tx", "ty"]


def _rot(tx, ty):
    """Rotation matrix for a small tilt: rotation vector (tx about East, ty about North)."""
    th = math.hypot(tx, ty)
    if th < 1e-12:
        return np.eye(3)
    k = np.array([tx, ty, 0.0]) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def altaz_to_pixel(p, s, alt, az):
    x0, y0, th0, f1, f2, f3, tx, ty = p
    v = np.stack([np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)])
    v = _rot(tx, ty) @ v
    z = np.arccos(np.clip(v[2], -1, 1))
    a = np.arctan2(v[0], v[1])
    r = f1 * z + f2 * z ** 2 + f3 * z ** 3
    ang = th0 + s * a
    return x0 + r * np.cos(ang), y0 + r * np.sin(ang)


def pixel_to_altaz(p, s, x, y):
    x0, y0, th0, f1, f2, f3, tx, ty = p
    x = np.asarray(x, float); y = np.asarray(y, float)
    r = np.hypot(x - x0, y - y0)
    a = s * (np.arctan2(y - y0, x - x0) - th0)
    z = r / f1
    for _ in range(30):                          # Newton on r(z) = r
        g = f1 * z + f2 * z ** 2 + f3 * z ** 3 - r
        z = z - g / (f1 + 2 * f2 * z + 3 * f3 * z ** 2)
    v = np.stack([np.sin(z) * np.sin(a), np.sin(z) * np.cos(a), np.cos(z)])
    v = _rot(tx, ty).T @ v
    alt = np.arcsin(np.clip(v[2], -1, 1))
    az = np.mod(np.arctan2(v[0], v[1]), 2 * np.pi)
    return alt, az


# ------------------------------------------------------------ star finding
def detect_stars(gray, mask, nmax=400):
    """Point sources: local maxima of the background-subtracted frame."""
    bg = cv2.medianBlur(gray, 21)
    hp = cv2.subtract(gray, bg).astype(np.float32)
    sig = 1.4826 * np.median(np.abs(hp[mask > 0] - np.median(hp[mask > 0]))) + 0.5
    peak = (hp == cv2.dilate(hp, np.ones((7, 7), np.uint8))) & (hp >= max(6, 5 * sig)) & (mask > 0)
    ys, xs = np.nonzero(peak)
    out = []
    for x, y in zip(xs, ys):
        if x < 3 or y < 3 or x > gray.shape[1] - 4 or y > gray.shape[0] - 4:
            continue
        w = hp[y - 2:y + 3, x - 2:x + 3]
        s = w.sum()
        gy, gx = np.mgrid[-2:3, -2:3]
        out.append((x + (w * gx).sum() / s, y + (w * gy).sum() / s, s))
    out.sort(key=lambda t: -t[2])
    out = np.array(out[:nmax])
    return out[:, 0], out[:, 1], out[:, 2]


# -------------------------------------------------------------- matching
def match(px, py, sx, sy, tol):
    """Nearest-neighbour match predicted catalogue pixels -> detected stars (unique)."""
    tree = cKDTree(np.c_[sx, sy])
    d, j = tree.query(np.c_[px, py], distance_upper_bound=tol)
    ok = np.isfinite(d)
    pairs = {}
    for i in np.nonzero(ok)[0]:
        if j[i] not in pairs or d[i] < pairs[j[i]][1]:
            pairs[j[i]] = (i, d[i])
    ci = np.array([v[0] for v in pairs.values()], int)
    di = np.array(list(pairs.keys()), int)
    return ci, di


def initial_search(stars, cat, centre, radius, mirror=None):
    """Brute-force image rotation, lens scale and mirror sense on one frame,
    using the brightest stars only.  `mirror` can be fixed (+1/-1)."""
    (sx, sy, _), (alt, az, v) = stars, cat
    sel = (alt > math.radians(35)) & (v <= 3.0)
    best = (0, None)
    for s in ((mirror,) if mirror else (1, -1)):
        for k in np.arange(0.80, 1.45, 0.025):
            for th in np.radians(np.arange(0, 360, 1.0)):
                p = [centre[0], centre[1], th, k * radius / (math.pi / 2), 0, 0, 0, 0]
                px, py = altaz_to_pixel(p, s, alt[sel], az[sel])
                ci, _ = match(px, py, sx[:100], sy[:100], 12)
                if len(ci) > best[0]:
                    best = (len(ci), (p, s))
    return best


def fit_model(frames, cat_radec, site, centre, radius, log=print, mirror=None):
    """frames: list of (Time, (sx, sy, flux)).  Returns params, s, stats."""
    loc = location(site)
    ra, dec, vmag = cat_radec
    cats = []
    for t, st in frames:
        alt, az = catalogue_altaz(ra, dec, t, loc)
        up = alt > math.radians(5)
        cats.append((alt[up], az[up], vmag[up]))
    n0, (p, s) = initial_search(frames[0][1], cats[0], centre, radius, mirror)
    log(f"   initial search: {n0} bright-star matches, mirror s={s}, rotation {math.degrees(p[2]):.0f} deg, "
        f"{p[3] * math.pi / 180:.2f} px/deg")
    p = np.array(p, float)
    # widen gradually: bright high stars first, then fainter and lower ones
    for tol, vmax, amin in ((10, 3.5, 35), (8, 4.0, 20), (6, 4.5, 10), (4, 5.0, 8), (3, 5.0, 8), (3, 5.0, 8)):
        A, Z, X, Y = [], [], [], []
        for (t, (sx, sy, _)), (alt, az, v) in zip(frames, cats):
            sel = (v <= vmax) & (alt > math.radians(amin))
            px, py = altaz_to_pixel(p, s, alt[sel], az[sel])
            ci, di = match(px, py, sx, sy, tol)
            A.append(alt[sel][ci]); Z.append(az[sel][ci]); X.append(sx[di]); Y.append(sy[di])
        A, Z, X, Y = map(np.concatenate, (A, Z, X, Y))

        def res(q):
            qx, qy = altaz_to_pixel(q, s, A, Z)
            return np.r_[qx - X, qy - Y]
        sol = least_squares(res, p, loss="soft_l1", f_scale=1.5)
        p = sol.x
        r = res(p).reshape(2, -1)
        d = np.hypot(r[0], r[1])
    rms = float(np.sqrt(np.mean(d[d < 3 * np.median(d) + 1] ** 2)))
    scale = p[3] * math.pi / 180      # px per degree at the zenith
    stats = dict(n_matches=int(len(A)), rms_px=rms, rms_arcmin=rms / scale * 60,
                 median_px=float(np.median(d)), px_per_deg_zenith=scale)
    return p, s, stats, (A, Z, X, Y, d)


def valid_pixels(model, x, y, min_alt=0.0):
    """True where the camera model is valid: inside the horizon radius (the lens
    polynomial is only fitted out to the horizon), above `min_alt` degrees, and
    the pixel -> alt/az -> pixel round trip closes to 0.05 px."""
    P = np.array(model["params"]); s = model["mirror"]
    x = np.asarray(x, float); y = np.asarray(y, float)
    f1, f2, f3 = P[3:6]
    zs = np.linspace(0, math.pi / 2, 200)
    rz = f1 * zs + f2 * zs ** 2 + f3 * zs ** 3
    mono = np.all(np.diff(rz) > 0)
    rmax = rz[-1] if mono else rz[:np.argmax(np.diff(rz) <= 0) + 1][-1]
    r = np.hypot(x - P[0], y - P[1])
    alt, az = pixel_to_altaz(P, s, x, y)
    bx, by = altaz_to_pixel(P, s, alt, az)
    return (r <= rmax) & (alt >= math.radians(min_alt)) & (np.hypot(bx - x, by - y) < 0.05)


# ---------------------------------------------------------- sky coordinates
def pixels_to_radec(model, x, y, times):
    """Pixel positions + observation times -> ICRS RA/Dec (deg), alt/az (deg).
    `times` is an astropy Time array (UTC) of the same length."""
    p, s, site = model["params"], model["mirror"], model["site"]
    loc = location(site)
    alt, az = pixel_to_altaz(np.array(p), s, x, y)
    # the fitted model gives *observed* (refracted) alt/az; undo refraction via astropy
    aa = SkyCoord(alt=alt * u.rad, az=az * u.rad, frame=altaz_frame(times, loc))
    icrs = aa.transform_to(ICRS())
    return icrs.ra.deg, icrs.dec.deg, np.degrees(alt), np.degrees(az)


def radec_to_pixels(model, ra, dec, times):
    p, s, site = model["params"], model["mirror"], model["site"]
    loc = location(site)
    c = SkyCoord(ra * u.deg, dec * u.deg).transform_to(altaz_frame(times, loc))
    return altaz_to_pixel(np.array(p), s, c.alt.rad, c.az.rad), c.alt.deg


def _poly_terms(dx, dy, deg, start=0):
    return [(p, q) for n in range(start, deg + 1) for p in range(n, -1, -1) for q in [n - p]]


def frame_fits_wcs(model, t, shape, step=20, sip_degree=5, min_alt=10.0):
    """A standard FITS WCS for one frame: ARC (zenithal equidistant, the natural
    FITS projection for a fisheye) + SIP distortion polynomials (forward A/B and
    inverse AP/BP), fitted by linear least squares to the camera model on a grid
    of pixels above `min_alt` degrees.  Readable by astropy, DS9, Aladin, etc.
    Returns (astropy WCS, rms error arcmin, max error arcmin) vs the camera model."""
    from astropy.wcs import WCS
    H, W_ = shape
    P = np.array(model["params"]); s = model["mirror"]
    gy, gx = np.mgrid[step // 2:H:step, step // 2:W_:step]
    gx, gy = gx.ravel().astype(float), gy.ravel().astype(float)
    ok = valid_pixels(model, gx, gy, min_alt)
    gx, gy = gx[ok], gy[ok]
    ra, dec, _, _ = pixels_to_radec(model, gx, gy, Time([t] * len(gx)))
    # reference point: the pixel of the true zenith (FITS pixels are 1-based)
    zx, zy = altaz_to_pixel(P, s, np.array([math.pi / 2]), np.array([0.0]))
    zra, zdec, _, _ = pixels_to_radec(model, zx, zy, Time([t]))
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---ARC-SIP", "DEC--ARC-SIP"]
    w.wcs.crval = [float(zra[0]), float(zdec[0])]
    w.wcs.crpix = [float(zx[0]) + 1, float(zy[0]) + 1]
    w.wcs.cd = np.eye(2)
    w.wcs.radesys = "ICRS"
    w.wcs.dateobs = t.isot
    w.wcs.set()
    # intermediate world coordinates (deg) of each grid point for this CRVAL
    tmp = WCS(naxis=2); tmp.wcs.ctype = ["RA---ARC", "DEC--ARC"]; tmp.wcs.crval = w.wcs.crval
    tmp.wcs.crpix = [1, 1]; tmp.wcs.cd = np.eye(2); tmp.wcs.set()   # 0-based output = intermediate coords
    U, V = tmp.wcs_world2pix(ra, dec, 0)
    dx, dy = gx + 1 - w.wcs.crpix[0], gy + 1 - w.wcs.crpix[1]
    terms = _poly_terms(dx, dy, sip_degree, start=1)
    S = 500.0                                   # scale pixels to ~1 for a well-conditioned fit
    M = np.stack([(dx / S) ** p * (dy / S) ** q for p, q in terms], 1)
    cu, *_ = np.linalg.lstsq(M, U, rcond=None)
    cv, *_ = np.linalg.lstsq(M, V, rcond=None)
    sc = np.array([S ** -(p + q) for p, q in terms])
    cu, cv = cu * sc, cv * sc
    CD = np.array([[cu[0], cu[1]], [cv[0], cv[1]]])          # terms[0]=(1,0), terms[1]=(0,1)
    CDi = np.linalg.inv(CD)
    A = np.zeros((sip_degree + 1, sip_degree + 1)); B = np.zeros_like(A)
    for k, (p, q) in enumerate(terms[2:], start=2):
        a, b = CDi @ np.array([cu[k], cv[k]])
        A[p, q], B[p, q] = a, b
    # inverse polynomials: from undistorted (u,v)=CD^-1 [U,V] back to (dx,dy)
    uu, vv = CDi @ np.vstack([U, V])
    iterms = _poly_terms(uu, vv, sip_degree, start=1)
    Mi = np.stack([(uu / S) ** p * (vv / S) ** q for p, q in iterms], 1)
    ia, *_ = np.linalg.lstsq(Mi, dx - uu, rcond=None)
    ib, *_ = np.linalg.lstsq(Mi, dy - vv, rcond=None)
    isc = np.array([S ** -(p + q) for p, q in iterms])
    ia, ib = ia * isc, ib * isc
    AP = np.zeros_like(A); BP = np.zeros_like(A)
    for k, (p, q) in enumerate(iterms):
        AP[p, q], BP[p, q] = ia[k], ib[k]
    from astropy.wcs import Sip
    w.wcs.cd = CD
    w.sip = Sip(A, B, AP, BP, w.wcs.crpix)
    w.wcs.set()
    r2, d2 = w.all_pix2world(gx, gy, 0)
    err = SkyCoord(ra * u.deg, dec * u.deg).separation(SkyCoord(r2 * u.deg, d2 * u.deg)).arcmin
    return w, float(np.sqrt(np.mean(err ** 2))), float(err.max())      # arcmin


def save_model(model, path):
    json.dump(model, open(path, "w"), indent=2)


def load_model(path):
    return json.load(open(path))


# ================================================================ pipeline glue
def parse_site(text):
    """'mtjohn', 'uc-ilam', or 'lat,lon,height_m' (degrees, east-positive lon)."""
    if text.lower() in SITES:
        return SITES[text.lower()]
    lat, lon, h = (float(v) for v in text.split(","))
    return (lat, lon, h)


def calibrate(gray_frames, local_times, mask, centre, radius, site, utc_offsets,
              catalogue_path=None, log=print, nframes=8):
    """Fit the camera model on `nframes` frames spread through the night.
    local_times are naive datetimes from the overlay; each candidate UTC offset
    (hours) is tried and the one that matches the stars best is kept (a wrong
    offset rotates the sky about the pole, which no camera rotation can fix)."""
    import datetime as dt
    n = len(gray_frames)
    pick = sorted({int(round(v)) for v in np.linspace(0.05 * (n - 1), 0.95 * (n - 1), nframes)})
    stars = [detect_stars(gray_frames[i], mask) for i in pick]
    ra, dec, vmag, _ = load_catalogue(catalogue_path, vmax=5.0)
    best = None
    for off in utc_offsets:
        frames = [(Time(local_times[i] - dt.timedelta(hours=off), scale="utc"), st) for i, st in zip(pick, stars)]
        try:
            p, s, st_, (A, Z, X, Y, d) = fit_model(frames, (ra, dec, vmag), site, centre, radius,
                                                   log=lambda m: None)
        except Exception as e:                    # noqa: BLE001
            log(f"   UTC{off:+g} h: fit failed ({e})")
            continue
        log(f"   UTC{off:+g} h: {st_['n_matches']} star matches, rms {st_['rms_px']:.2f} px "
            f"({st_['rms_arcmin']:.1f} arcmin)")
        score = st_["n_matches"] / max(st_["rms_px"], 0.1)
        if best is None or score > best[0]:
            r_used = float(np.max(np.hypot(X - p[0], Y - p[1])))
            best = (score, dict(params=list(map(float, p)), mirror=int(s), site=list(site), utc_offset_h=off,
                                stats={k: float(v) for k, v in st_.items()}, fit_max_radius_px=r_used,
                                calibration_frames=len(pick), catalogue="Yale Bright Star Catalogue (V<=5), J2000"))
    if best is None:
        return None
    m = best[1]
    if m["stats"]["rms_px"] > 1.0 or m["stats"]["n_matches"] < 100:
        log("   WARNING: astrometric fit is poor; sky coordinates not written")
        return None
    return m


def sky_of_points(model, x, y, local_times, exposure_s=None):
    """Pixel positions + overlay (local) times -> dict of arrays: ra, dec, alt, az, t_utc (Time)."""
    import datetime as dt
    t = Time([lt - dt.timedelta(hours=model["utc_offset_h"]) for lt in local_times], scale="utc")
    ra, dec, alt, az = pixels_to_radec(model, np.asarray(x, float), np.asarray(y, float), t)
    return dict(ra=ra, dec=dec, alt=alt, az=az, t=t)


def great_circle_length(ra, dec):
    if len(ra) < 2:
        return 0.0
    c = SkyCoord(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg)
    return float(np.sum(c[:-1].separation(c[1:]).deg))


def draw_wcs_check(model, frame_bgr, local_time, mask, out_path, catalogue_path=None):
    """Mid-night frame with the RA/Dec grid, catalogue stars and planets drawn
    from the model, so the calibration can be checked by eye."""
    import datetime as dt
    t = Time(local_time - dt.timedelta(hours=model["utc_offset_h"]), scale="utc")
    P, s = np.array(model["params"]), model["mirror"]
    img = frame_bgr.copy()
    H, W_ = img.shape[:2]
    rmax = model["fit_max_radius_px"]
    loc = location(model["site"])

    def to_px(ra, dec):
        c = SkyCoord(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg).transform_to(altaz_frame(t, loc))
        x, y = altaz_to_pixel(P, s, c.alt.rad, c.az.rad)
        ok = (c.alt.deg > 2) & (np.hypot(x - P[0], y - P[1]) <= rmax)
        return x, y, ok

    grid = (255, 190, 80)                       # light blue (BGR)
    for d in range(-80, 90, 20):                                # declination circles
        ra = np.linspace(0, 360, 721); x, y, ok = to_px(ra, np.full_like(ra, d))
        _polyline(img, x, y, ok, grid)
        k = np.nonzero(ok)[0]
        if len(k):
            i = k[len(k) // 2]; cv2.putText(img, f"{d:+d}", (int(x[i]) + 3, int(y[i]) - 3), 0, 0.38, grid, 1, cv2.LINE_AA)
    for h in range(0, 24, 2):                                   # hour circles
        dec = np.linspace(-89.5, 89.5, 360); x, y, ok = to_px(np.full_like(dec, 15 * h), dec)
        _polyline(img, x, y, ok, grid)
        k = np.nonzero(ok)[0]
        if len(k):
            i = k[np.argmin(np.abs(dec[k] - (-20)))]
            cv2.putText(img, f"{h}h", (int(x[i]) + 3, int(y[i]) + 12), 0, 0.38, grid, 1, cv2.LINE_AA)
    x, y, ok = to_px([0], [-90])
    if ok[0]:
        cv2.drawMarker(img, (int(x[0]), int(y[0])), grid, cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
        cv2.putText(img, "SCP", (int(x[0]) + 6, int(y[0]) - 6), 0, 0.4, grid, 1, cv2.LINE_AA)
    ra, dec, vmag, name = load_catalogue(catalogue_path, vmax=4.5)
    x, y, ok = to_px(ra, dec)
    for xi, yi, oi, v, nm in zip(x, y, ok, vmag, name):
        if not oi:
            continue
        cv2.circle(img, (int(round(xi)), int(round(yi))), 6, (0, 255, 0), 1, cv2.LINE_AA)
        if v < 1.3 and nm:
            cv2.putText(img, nm, (int(xi) + 8, int(yi) + 4), 0, 0.42, (0, 255, 0), 1, cv2.LINE_AA)
    for body in ("moon", "mercury", "venus", "mars", "jupiter", "saturn"):
        b = get_body(body, t, loc).transform_to(altaz_frame(t, loc))
        if b.alt.deg > 2:
            bx, by = altaz_to_pixel(P, s, np.array([b.alt.rad]), np.array([b.az.rad]))
            cv2.circle(img, (int(bx[0]), int(by[0])), 9, (0, 128, 255), 1, cv2.LINE_AA)
            cv2.putText(img, body.capitalize(), (int(bx[0]) + 10, int(by[0]) + 4), 0, 0.45, (0, 128, 255), 1, cv2.LINE_AA)
    st = model["stats"]
    lines = [f"WCS check  {t.isot[:19]} UTC (overlay {local_time} = UTC{model['utc_offset_h']:+g} h)",
             f"camera model: {int(st['n_matches'])} star matches, rms {st['rms_px']:.2f} px = {st['rms_arcmin']:.1f} arcmin",
             "green circles: catalogue stars predicted by the model (should sit on the stars)",
             "orange: planets/Moon   blue: RA (hours) / Dec (deg) grid"]
    ov = img.copy()
    cv2.rectangle(ov, (0, 0), (560, 22 + 17 * len(lines)), (0, 0, 0), -1)
    img[:] = cv2.addWeighted(ov, 0.65, img, 0.35, 0)
    for k, l in enumerate(lines):
        cv2.putText(img, l, (8, 18 + 17 * k), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, img)


def _polyline(img, x, y, ok, col):
    seg = []
    for xi, yi, oi in zip(x, y, ok):
        if oi:
            seg.append((int(round(xi)), int(round(yi))))
        elif seg:
            if len(seg) > 1:
                cv2.polylines(img, [np.array(seg)], False, col, 1, cv2.LINE_AA)
            seg = []
    if len(seg) > 1:
        cv2.polylines(img, [np.array(seg)], False, col, 1, cv2.LINE_AA)


def draw_sky_map(objects, out_path, title):
    """Equatorial (RA/Dec) map of all objects, Mollweide projection, RA increasing to the left."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"meteor candidate": "#d4a000", "satellite/aircraft": "#2f6fd6", "point flash": "#b8329e"}
    fig = plt.figure(figsize=(11, 6.2))
    ax = fig.add_subplot(111, projection="mollweide")
    ax.set_facecolor("#fbfbf8")

    def X(ra):
        r = np.remainder(np.asarray(ra) + 180, 360) - 180
        return -np.radians(r)
    # Galactic plane
    from astropy.coordinates import Galactic
    l = np.linspace(0, 360, 721)
    gp = SkyCoord(l * u.deg, np.zeros_like(l) * u.deg, frame=Galactic).icrs
    gx, gy = X(gp.ra.deg), np.radians(gp.dec.deg)
    brk = np.nonzero(np.abs(np.diff(gx)) > math.pi)[0] + 1
    for k, (a_, b_) in enumerate(zip(np.split(gx, brk), np.split(gy, brk))):
        ax.plot(a_, b_, color="#9a9a9a", lw=1, ls="--", zorder=1, label="Galactic plane" if k == 0 else None)
    ax.text(X(266.4)[()], math.radians(-29) + 0.08, "Galactic centre", color="#777", fontsize=8, ha="center")
    seen = set()
    for ob in objects:
        c = col.get(ob["class"])
        if c is None:
            continue
        lab = ob["class"] if ob["class"] not in seen else None
        seen.add(ob["class"])
        ra, dec = np.array(ob["track_ra"]), np.array(ob["track_dec"])
        if ob["class"] == "point flash":
            ax.scatter(X(ra[:1]), np.radians(dec[:1]), s=14, color=c, label=lab, zorder=3,
                       edgecolor="white", linewidth=0.6)
        else:
            xx = X(ra)
            # split where the track crosses the RA = 180 deg map edge
            brk = np.nonzero(np.abs(np.diff(xx)) > math.pi)[0] + 1
            for k, (xs_, ys_) in enumerate(zip(np.split(xx, brk), np.split(np.radians(dec), brk))):
                ax.plot(xs_, ys_, color=c, lw=2 if ob["class"] == "satellite/aircraft" else 1.6,
                        solid_capstyle="round", label=lab if k == 0 else None, zorder=2)
    ax.set_xticks(np.radians(np.arange(-150, 180, 30)))
    ax.set_xticklabels([f"{int(h)}h" for h in (np.remainder(-np.arange(-150, 180, 30), 360) / 15)], fontsize=8, color="#555")
    ax.tick_params(axis="y", labelsize=8, labelcolor="#555")
    ax.grid(color="#dddddd", lw=0.6)
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=11, x=0.02, ha="left", y=0.98)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.90, bottom=0.12)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
