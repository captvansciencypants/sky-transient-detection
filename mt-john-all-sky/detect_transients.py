#!/usr/bin/env python3
"""
All-sky camera transient detector.

Usage:
    python detect_transients.py VIDEO.webm --out OUTDIR [--site mtjohn | --site lat,lon,height_m]

Requires: opencv-python, numpy, pytesseract (+ Tesseract), astropy, scipy, matplotlib.
Keep allsky_wcs.py and bright_stars.csv in the same folder as this script.

What it does
1. Reads every frame of the time-lapse video and OCRs the overlay text in the
   top-left corner (Time and Exp [s]).  The camera prints a 12-hour clock with
   no AM/PM, so times are converted to 24-hour by keeping the sequence monotonic.
2. Drops duplicated frames (same timestamp) and keeps only "night" frames
   (exposure >= --min-exp seconds).
3. Builds a MAX stack of the raw night frames (star trails).
4. Transient detection by difference imaging:
       ref_i  = dilate( max(frames i-K..i-1, i+1..i+K) )
       diff_i = frame_i - ref_i      (saturating, so only *new* light survives)
   Stars drift ~1 px between 45 s frames, so the dilated neighbour max covers
   them; anything present in frame i but not its neighbours remains.
5. Bright pass: thresholds diff_i at 6 x local robust sigma, finds line
   segments (Hough) and compact blobs.
   Faint pass: streaks too faint to pass the per-pixel threshold are found by
   keeping pixels above 0.2 of it, fitting lines, and accepting a line only if
   its signal summed along its length stands out from the sky beside it
   (z >= 10) and it has at least one pixel >= max(5, 3 sigma) (this rejects the
   flat blocky plateaus left by video compression).
   Frames are rejected when too much of the sky changed
   (cloud / Moon / lighting changes).
   Masks: sky circle (inner 85%), lamps, silhouettes, and thin masts/poles,
   found as long straight lines in the median night frame and traced out to
   their tips.
6. Rejects "static artefacts": anything that re-triggers at the same detector
   pixel (within 10 px) on >= 3 unrelated frames (pole tops, hot pixels, lamps).
7. Groups streak pieces into objects (union-find).  Pieces join if they are
   <= 2 frames apart and either chain end-to-end (gap <= 45 px, bend <= 25 deg,
   gap aligned with both pieces -- this follows the CURVED paths satellites
   trace on a fisheye image) or continue a straight line across frames.
7b. Sky coordinates (WCS): the camera is calibrated against ~2000 catalogue
   star matches (Yale Bright Star Catalogue) in 8 frames; the fit also decides
   the overlay clock's UTC offset (NZDT = UTC+13 for these videos).  Every
   detection and object gets UTC time/MJD, RA/Dec (ICRS) and alt/az; every
   frame with a detection gets a standard FITS WCS header (ARC + SIP).
   RA/Dec do not depend on the assumed site; alt/az do (set --site).
8. Classifies objects:  spans >= 2 frames -> satellite / aircraft
                        one frame only    -> meteor candidate
                        compact point     -> point flash
9. Writes:  transients.png         classification image (max stack + coloured detections)
            max_stack.png          raw max stack (star trails), camera overlay included
            max_stack_clean.png    same, with everything outside the sky circle blacked
                                   out (no camera text, compass or logo)
            transients.png         max stack, dimmed, with every detection marked
            transients_composite.png  every accepted transient pasted onto the median
                                   night sky (actual pixel values)
            transients_only.png    every accepted transient on black (excess light x6)
            mask.png               sky region used
            max_snr.png            best SNR each pixel reached (diagnostic: faint
                                   streaks show here even if below threshold)
            residual_sum.png       sum of all difference images (diagnostic)
            frame_log.csv          noise level / threshold per frame
            timestamps.csv         OCR'd time/exposure for every video frame
            transients.csv         one row per detected piece (with its object id)
            objects.csv            one row per object (pieces merged), with UTC times,
                                   RA/Dec of start/middle/end, full sky track, alt/az
            objects.vot            the same as a VOTable (TOPCAT, Aladin, astropy)
            sky_map.png            all objects on an RA/Dec map
            wcs_check.png          calibration check: catalogue stars, planets, RA/Dec grid
            wcs_model.json         fitted camera model (reusable)
            wcs/frame_NNNN.hdr     FITS WCS header per frame with detections
                                   (--fits-frames also writes FITS images)
            skipped_frames.csv     frames rejected for clouds/Moon
            cutouts/               a zoomed cutout of each detection
"""
import argparse, csv, math, os, re, datetime as dt
import cv2
import numpy as np

import sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import allsky_wcs as WCSM          # astrometric calibration (needs astropy + scipy)
except ImportError as _e:
    WCSM = None
    _WCS_IMPORT_ERROR = str(_e)

try:
    import pytesseract
except ImportError:
    pytesseract = None


def log(msg):
    print(msg, flush=True)


class Progress:
    """Prints 'label: 120/924 (13%)  elapsed 0:21  ETA 2:15' about every 5%."""
    def __init__(self, total, label):
        self.total, self.label, self.t0 = total, label, time.time()
        self.step = max(1, (total or 1000) // 20)
    def __call__(self, i, extra=""):
        if i % self.step and i != self.total:
            return
        el = time.time() - self.t0
        f = lambda s: f"{int(s // 60)}:{int(s % 60):02d}"
        if self.total:
            eta = el / max(i, 1) * (self.total - i)
            log(f"   {self.label}: {i}/{self.total} ({100 * i // self.total}%)  "
                f"elapsed {f(el)}  ETA {f(eta)}  {extra}")
        else:
            log(f"   {self.label}: {i}  elapsed {f(el)}  {extra}")


def check_ocr():
    """Return True if Tesseract OCR can be used; otherwise explain why not."""
    if pytesseract is None:
        log("   WARNING: python package 'pytesseract' is not installed -> no OCR.\n"
            "            Install with:  pip install pytesseract   (and the Tesseract program itself:\n"
            "            Ubuntu 'sudo apt install tesseract-ocr', macOS 'brew install tesseract',\n"
            "            Windows: https://github.com/UB-Mannheim/tesseract/wiki)")
        return False
    try:
        v = pytesseract.get_tesseract_version()
        log(f"   Tesseract {v} found")
        return True
    except Exception as e:
        log(f"   WARNING: pytesseract is installed but the Tesseract program was not found ({e}).\n"
            "            Install Tesseract, or set pytesseract.pytesseract.tesseract_cmd to its path.")
        return False


# --------------------------------------------------------------------------- OCR
def _ocr_line(gray, y0, y1, x0, x1, whitelist):
    k = gray.shape[1] / 1080.0          # crop boxes were measured on a 1080 px wide video
    y0, y1, x0, x1 = (int(round(v * k)) for v in (y0, y1, x0, x1))
    c = gray[y0:y1, x0:x1]
    c = cv2.resize(c, None, fx=4 / k, fy=4 / k, interpolation=cv2.INTER_CUBIC)
    _, b = cv2.threshold(c, 140, 255, cv2.THRESH_BINARY_INV)
    b = cv2.copyMakeBorder(b, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    return pytesseract.image_to_string(
        b, config=f"--psm 7 -c tessedit_char_whitelist={whitelist}").strip()


def read_overlay(gray):
    """Return (naive datetime with 12h hour, exposure float or None, raw strings)."""
    t_raw = _ocr_line(gray, 0, 14, 30, 150, "0123456789-:")
    e_raw = _ocr_line(gray, 12, 26, 40, 120, "0123456789.")
    d = re.sub(r"\D", "", t_raw)
    ts = None
    if len(d) == 14:
        try:
            ts = dt.datetime(int(d[4:8]), int(d[2:4]), int(d[0:2]),
                             int(d[8:10]) % 12, int(d[10:12]), int(d[12:14]))
        except ValueError:
            ts = None
    exp = None
    if e_raw:
        s = e_raw.strip(".")
        if "." not in s and s.startswith("0") and len(s) > 1:
            s = "0." + s[1:]          # OCR sometimes drops the decimal point
        try:
            exp = float(s)
        except ValueError:
            exp = None
    return ts, exp, t_raw, e_raw


def fix_12h(times):
    """Convert 12-hour clock readings (hour%12) to a monotonic 24-hour sequence."""
    out, last = [], None
    for t in times:
        if t is None:
            out.append(None)
            continue
        cands = [t, t + dt.timedelta(hours=12)]
        if last is None:
            # first reading: pick the candidate that keeps the next readings monotonic
            tt = cands[1]  # refined below
        else:
            ok = [c for c in cands if c >= last - dt.timedelta(minutes=5)]
            tt = min(ok or cands, key=lambda c: abs((c - last).total_seconds()))
        out.append(tt)
        last = tt
    # choose AM/PM of the very first frame so that the total span is smallest
    valid = [o for o in out if o is not None]
    if len(valid) > 1 and (valid[-1] - valid[0]) > dt.timedelta(hours=24):
        out = [o - dt.timedelta(hours=12) if o else None for o in out]
    return out


# --------------------------------------------------------------------- geometry
def sky_mask(night_median, shrink=0.93):
    """Circular mask of the fisheye sky, found from the median night frame."""
    h, w = night_median.shape
    b = cv2.GaussianBlur(night_median, (0, 0), 5)
    sky_level = np.median(b[h // 4: 3 * h // 4, w // 4: 3 * w // 4])
    th = (b > 0.7 * sky_level).astype(np.uint8) * 255
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(th)
    big = (lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    cnts, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(cnts[0])
    M = cv2.moments(hull)
    cx, cy, r = M["m10"] / M["m00"], M["m01"] / M["m00"], math.sqrt(M["m00"] / math.pi)
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, (int(cx), int(cy)), int(r * shrink), 255, -1)
    return m, (cx, cy, r)


def static_mask(med, sky, circle, max_zenith_frac):
    """Remove the low horizon zone, plus dark structures (masts, buildings) and
    bright static lights that sit inside the sky circle."""
    cx, cy, R = circle
    m = np.zeros_like(sky)
    cv2.circle(m, (int(cx), int(cy)), int(R * max_zenith_frac), 255, -1)
    bg = cv2.medianBlur(med, 51).astype(np.int16)
    bg = cv2.medianBlur(med, 31).astype(np.int16)
    dark = (med.astype(np.int16) < bg - 8).astype(np.uint8) * 255       # silhouettes (masts)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 40   # ignore specks
    dark = keep[lab].astype(np.uint8) * 255
    lights = (med.astype(np.int16) > bg + 60).astype(np.uint8) * 255    # lamps
    lights = cv2.morphologyEx(lights, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    bad = cv2.dilate(cv2.bitwise_or(dark, lights),
                     np.ones((21, 21), np.uint8))
    # thin masts/poles: long straight lines that stay put all night, so they show
    # in the median frame (where the moving stars average away).  They can be
    # lighter OR darker than the sky, so look at |med - local median|.
    hp = cv2.absdiff(med, cv2.medianBlur(med, 21))
    lines = cv2.HoughLinesP((hp >= 6).astype(np.uint8) * 255, 1, np.pi / 360, 40,
                            minLineLength=60, maxLineGap=6)
    masts = np.zeros_like(sky)
    n_masts = 0
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4).astype(float):
            L = math.hypot(x2 - x1, y2 - y1)
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            # follow the pole outwards while the faint line continues in the median
            # frame (thin tops are too faint for Hough), bridging gaps <= 6 px
            ends = []
            for (px, py, sx, sy) in ((x1, y1, -ux, -uy), (x2, y2, ux, uy)):
                t, last, gapn = 0, 0, 0
                while t < 200 and gapn <= 6:
                    t += 1
                    qx, qy = px + t * sx, py + t * sy
                    ok_ = False
                    for o in (-1, 0, 1):
                        xi, yi = int(round(qx - o * sy)), int(round(qy + o * sx))
                        if 0 <= xi < hp.shape[1] and 0 <= yi < hp.shape[0] and hp[yi, xi] >= 3:
                            ok_ = True
                    if ok_:
                        last, gapn = t, 0
                    else:
                        gapn += 1
                ends.append((px + (last + 25) * sx, py + (last + 25) * sy))
            cv2.line(masts, (int(ends[0][0]), int(ends[0][1])), (int(ends[1][0]), int(ends[1][1])), 255, 21)
            n_masts += 1
    bad = cv2.bitwise_or(bad, masts)
    static_mask.n_masts = n_masts
    return cv2.bitwise_and(cv2.bitwise_and(sky, m), cv2.bitwise_not(bad))


# -------------------------------------------------------------------- detection
def frame_products(gray, j, k, ker, mask, nsigma, min_thr):
    """Reference, difference image, local noise and SNR map for frame j."""
    nb = [gray[i] for i in range(max(0, j - k), min(len(gray), j + k + 1)) if i != j]
    ref = cv2.dilate(np.maximum.reduce(nb), ker)
    diff = cv2.subtract(gray[j], ref)
    # local noise map: robust sigma of |frame - neighbour median| in 32 px cells
    nmed = np.median(np.stack(nb), axis=0).astype(np.uint8)
    absres = cv2.absdiff(gray[j], nmed)
    H, W = absres.shape; c = 32
    blk = absres[:H // c * c, :W // c * c].reshape(H // c, c, W // c, c).transpose(0, 2, 1, 3).reshape(H // c, W // c, -1)
    small = (np.percentile(blk, 50, axis=2) * 1.4826).astype(np.float32)
    small = cv2.medianBlur(np.maximum(small, 1.0), 3)
    sig = np.maximum(cv2.resize(small, absres.shape[::-1], interpolation=cv2.INTER_LINEAR), 1.0)
    sigma = float(np.median(sig[mask > 0]))
    thr_map = np.maximum(min_thr, nsigma * sig)
    # light smoothing boosts faint linear features relative to pixel noise
    diff_s = cv2.GaussianBlur(diff.astype(np.float32), (0, 0), 1.0)
    snr = diff_s / thr_map            # >= 1 means detected
    return ref, diff, diff_s, sig, sigma, snr


def line_significance(ds, mask, x1, y1, x2, y2, w=3, off=6):
    """How strongly a line stands out from the sky right next to it.

    Compares the mean of the smoothed difference image along a 3 px band on the
    line with two parallel bands 6 px either side:
        z = (mean_line - mean_side) / (sd_side / sqrt(L / 2))
    L/2 because the 1 px Gaussian smoothing makes neighbouring pixels correlated.
    Calibrated on random lines in real frames: 99.9% have z < 5.3, max 7.7.
    """
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 1:
        return 0.0
    nx, ny = -(y2 - y1) / L, (x2 - x1) / L
    def band(o):
        m = np.zeros(ds.shape, np.uint8)
        cv2.line(m, (int(round(x1 + o * nx)), int(round(y1 + o * ny))),
                 (int(round(x2 + o * nx)), int(round(y2 + o * ny))), 255, w)
        return (m > 0) & (mask > 0)
    c, sd_ = ds[band(0)], np.concatenate([ds[band(-off)], ds[band(off)]])
    if len(c) < 10 or len(sd_) < 10:
        return 0.0
    return float((c.mean() - sd_.mean()) / (max(sd_.std(), 0.3) / math.sqrt(L / 2)))


def faint_streaks(ds, snr, mask, used, lo, zmin, min_len, gap=10, diff=None, sig=None):
    """Second pass for faint streaks that never reach the per-pixel threshold:
    keep pixels with SNR >= lo, find straight lines, and accept a line only if
    its summed signal along the whole length is significant (z >= zmin).
    Video compression leaves flat, blocky plateaus 1-3 grey levels high that can
    line up; real streaks always have pixels well above the noise, so a line must
    also contain at least one raw-difference pixel >= max(5, 3 sigma_local)."""
    low = ((snr >= lo) & (mask > 0)).astype(np.uint8) * 255
    n, lab, st, _ = cv2.connectedComponentsWithStats(low, connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 3     # drop single specks
    low = keep[lab].astype(np.uint8) * 255
    lines = cv2.HoughLinesP(low, 1, np.pi / 360, threshold=20, minLineLength=min_len, maxLineGap=gap)
    out = []
    if lines is None:
        return out
    for x1, y1, x2, y2 in merge_segments([list(map(float, l)) for l in lines.reshape(-1, 4)]):
        L = math.hypot(x2 - x1, y2 - y1)
        lm = np.zeros_like(low)
        cv2.line(lm, (int(x1), int(y1)), (int(x2), int(y2)), 255, 3)
        if (cv2.bitwise_and(lm, used) > 0).sum() > 0.3 * (lm > 0).sum():
            continue                      # already found by the bright pass
        z = line_significance(ds, mask, x1, y1, x2, y2)
        if z < zmin:
            continue
        if diff is not None:
            l1 = np.zeros_like(low)
            cv2.line(l1, (int(x1), int(y1)), (int(x2), int(y2)), 255, 1)
            on = (l1 > 0) & (mask > 0)
            s_loc = float(np.median(sig[on])) if sig is not None else 1.5
            if not on.any() or diff[on].max() < max(5.0, 3.0 * s_loc):
                continue                  # compression plateau, not a streak
        vals = ds[lm > 0]
        out.append(dict(kind="streak", x1=x1, y1=y1, x2=x2, y2=y2, x=(x1 + x2) / 2, y=(y1 + y2) / 2,
                        length=L, peak=int(vals.max()), flux=int(vals[vals > 0].sum()), z=round(z, 1),
                        faint=True))
        cv2.line(used, (int(x1), int(y1)), (int(x2), int(y2)), 255, 9)
    return out


def detect_in_frame(diff, snr, mask, thr, min_len, min_area, ds=None, faint_snr=0.2, faint_z=10.0,
                    faint_min_len=40, faint_gap=20, sig=None):
    """Return list of detections (dicts) in one difference image."""
    binary = ((snr >= 1) & (mask > 0)).astype(np.uint8) * 255
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    dets = []
    # --- streaks via probabilistic Hough (bridges dashed aircraft / satellite trails)
    lines = cv2.HoughLinesP(binary, 1, np.pi / 180, threshold=15,
                            minLineLength=min_len, maxLineGap=12)
    used = np.zeros_like(binary)
    segs = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            segs.append([float(x1), float(y1), float(x2), float(y2)])
        segs = merge_segments(segs)
        for x1, y1, x2, y2 in segs:
            L = math.hypot(x2 - x1, y2 - y1)
            lm = np.zeros_like(binary)
            cv2.line(lm, (int(x1), int(y1)), (int(x2), int(y2)), 255, 5)
            hit = cv2.bitwise_and(lm, binary)
            fill = hit.sum() / 255 / max(L, 1)          # fraction of line that is lit
            if fill < 0.5:
                continue
            # narrowness: parallel bands 8 px either side must be mostly dark
            nx, ny = -(y2 - y1) / max(L, 1), (x2 - x1) / max(L, 1)
            side = 0.0
            for sgn in (-1, 1):
                sm = np.zeros_like(binary)
                o = 8 * sgn
                cv2.line(sm, (int(x1 + o * nx), int(y1 + o * ny)), (int(x2 + o * nx), int(y2 + o * ny)), 255, 5)
                side = max(side, cv2.bitwise_and(sm, binary).sum() / 255 / max(L, 1))
            if side > 0.35 * fill:
                continue
            vals = diff[lm > 0]
            dets.append(dict(kind="streak", x1=x1, y1=y1, x2=x2, y2=y2,
                             x=(x1 + x2) / 2, y=(y1 + y2) / 2, length=L,
                             peak=int(vals.max()), flux=int(vals[vals >= thr].sum()),
                             z=round(line_significance(ds, mask, x1, y1, x2, y2), 1) if ds is not None else "",
                             faint=False))
            cv2.line(used, (int(x1), int(y1)), (int(x2), int(y2)), 255, 9)
    # --- faint streaks below the per-pixel threshold
    if ds is not None and faint_z > 0:
        dets += faint_streaks(ds, snr, mask, used, faint_snr, faint_z, faint_min_len, faint_gap, diff, sig)
    # --- compact blobs not explained by a streak
    rest = cv2.bitwise_and(binary, cv2.bitwise_not(used))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(rest)
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a < min_area:
            continue
        x, y, w, h = stats[i, :4]
        roi = diff[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i]
        if a > 150 or a < 0.3 * w * h and max(w, h) > 12:   # big or ragged -> cloud/noise
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        cov = np.cov(np.vstack([xs, ys])) if a >= 3 else np.eye(2)
        ev, evec = np.linalg.eigh(cov)
        major, minor = 4 * math.sqrt(max(ev[1], 1e-6)), 4 * math.sqrt(max(ev[0], 0.25))
        if major / minor >= 2.0 and major >= 7:
            vx, vy = evec[:, 1]
            mx_, my_ = float(cent[i][0]), float(cent[i][1])
            dets.append(dict(kind="streak", x1=mx_ - vx * major / 2, y1=my_ - vy * major / 2,
                             x2=mx_ + vx * major / 2, y2=my_ + vy * major / 2, x=mx_, y=my_,
                             length=major, peak=int(roi.max()), flux=int(roi.sum())))
            continue
        dets.append(dict(kind="point", x=float(cent[i][0]), y=float(cent[i][1]),
                         x1=float(x), y1=float(y), x2=float(x + w), y2=float(y + h),
                         length=float(max(w, h)), peak=int(roi.max()), flux=int(roi.sum()),
                         area=int(a)))
    return dets, binary


def merge_segments(segs, ang_tol=6, dist_tol=6, gap_tol=25):
    """Merge Hough segments that are collinear and overlapping/close."""
    segs = [s[:] for s in segs]
    changed = True
    while changed:
        changed = False
        out = []
        while segs:
            a = segs.pop()
            i = 0
            while i < len(segs):
                b = segs[i]
                if collinear(a, b, ang_tol, dist_tol, gap_tol):
                    pts = np.array([a[:2], a[2:], b[:2], b[2:]])
                    d = np.array([a[2] - a[0], a[3] - a[1]]); d /= np.linalg.norm(d) + 1e-9
                    pr = pts @ d
                    p, q = pts[pr.argmin()], pts[pr.argmax()]
                    a = [p[0], p[1], q[0], q[1]]
                    segs.pop(i); changed = True
                else:
                    i += 1
            out.append(a)
        segs = out
    return segs


def seg_angle(s):
    return math.degrees(math.atan2(s[3] - s[1], s[2] - s[0])) % 180


def point_line_dist(px, py, s):
    x1, y1, x2, y2 = s
    L = math.hypot(x2 - x1, y2 - y1) + 1e-9
    return abs((x2 - x1) * (y1 - py) - (x1 - px) * (y2 - y1)) / L


def collinear(a, b, ang_tol, dist_tol, gap_tol):
    da = abs(seg_angle(a) - seg_angle(b)); da = min(da, 180 - da)
    if da > ang_tol:
        return False
    if max(point_line_dist(b[0], b[1], a), point_line_dist(b[2], b[3], a)) > dist_tol:
        return False
    ends = [math.hypot(p[0] - q[0], p[1] - q[1]) for p in (a[:2], a[2:]) for q in (b[:2], b[2:])]
    # overlapping or within gap_tol
    d = np.array([a[2] - a[0], a[3] - a[1]]); d /= np.linalg.norm(d) + 1e-9
    pa = sorted([np.dot(a[:2], d), np.dot(a[2:], d)]); pb = sorted([np.dot(b[:2], d), np.dot(b[2:], d)])
    gap = max(pa[0], pb[0]) - min(pa[1], pb[1])
    return gap <= gap_tol or min(ends) <= gap_tol


def flag_static(dets, radius=10, min_repeats=3, min_sep_frames=3):
    """A real sky transient never re-appears at the same *detector* pixel on
    unrelated frames (stars move, satellites move).  Anything that keeps
    re-triggering at one spot is a camera/site artefact: a glinting pole top,
    a hot pixel, a flickering lamp.  Mark those as 'static artefact'."""
    for d in dets:
        frames = {d["idx"]}
        for e in dets:
            if math.hypot(e["x"] - d["x"], e["y"] - d["y"]) <= radius:
                if all(abs(e["idx"] - f) >= min_sep_frames for f in frames):
                    frames.add(e["idx"])
        d["static"] = len(frames) >= min_repeats


def _axis(s):
    v = np.array([s["x2"] - s["x1"], s["y2"] - s["y1"]], float)
    return v / (np.linalg.norm(v) + 1e-9)


def _axis_angle(u, v):
    """Angle between two undirected axes, 0..90 deg."""
    return math.degrees(math.acos(min(1.0, abs(float(u @ v)))))


def chain_ok(s, t, max_gap, ang_tol, conn_tol):
    """True if t continues s end-to-end: nearest endpoints are close, the two
    segments bend by <= ang_tol, and the gap between them points along both
    (so pieces lying side by side are not joined).  A gentle bend per step lets
    a chain follow the curved path a satellite traces on a fisheye image."""
    ps = [np.array([s["x1"], s["y1"]]), np.array([s["x2"], s["y2"]])]
    pt = [np.array([t["x1"], t["y1"]]), np.array([t["x2"], t["y2"]])]
    d, p, q = min(((np.linalg.norm(a - b), a, b) for a in ps for b in pt), key=lambda z: z[0])
    if d > max_gap:
        return False
    us, ut = _axis(s), _axis(t)
    if _axis_angle(us, ut) > ang_tol:
        return False
    if d > 8:
        c = (q - p) / d
        if _axis_angle(c, us) > conn_tol or _axis_angle(c, ut) > conn_tol:
            return False
    # the joined ends must be outer ends: t must not overlap back over s
    far_s = ps[1] if np.allclose(p, ps[0]) else ps[0]
    far_t = pt[1] if np.allclose(q, pt[0]) else pt[0]
    return np.linalg.norm(far_t - far_s) > max(np.linalg.norm(ps[1] - ps[0]), np.linalg.norm(pt[1] - pt[0]))


def collinear_ok(s, t, ang_tol=10, dist_tol=15, max_gap_px=250):
    """Older rule: straight continuation with a larger gap (used across frames)."""
    s1 = [s["x1"], s["y1"], s["x2"], s["y2"]]; s2 = [t["x1"], t["y1"], t["x2"], t["y2"]]
    da = abs(seg_angle(s1) - seg_angle(s2)); da = min(da, 180 - da)
    if da > ang_tol:
        return False
    if max(point_line_dist(t["x1"], t["y1"], s1), point_line_dist(t["x2"], t["y2"], s1)) > dist_tol \
            and max(point_line_dist(s["x1"], s["y1"], s2), point_line_dist(s["x2"], s["y2"], s2)) > dist_tol:
        return False
    gap = min(math.hypot(p[0] - q[0], p[1] - q[1]) for p in (s1[:2], s1[2:]) for q in (s2[:2], s2[2:]))
    return gap <= max_gap_px


def link_objects(dets, max_dt_frames=2, max_gap=45, ang_tol=25, conn_tol=30):
    """Group streak pieces into objects with union-find.  Pieces are joined when
    they are in the same or nearby frames (<= max_dt_frames apart) and either
    chain end-to-end (curved paths) or line up straight across frames."""
    streaks = [d for d in dets if d["kind"] == "streak" and not d["static"]]
    parent = list(range(len(streaks)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for a in range(len(streaks)):
        for b in range(a + 1, len(streaks)):
            s, t = streaks[a], streaks[b]
            dt_ = abs(s["idx"] - t["idx"])
            if dt_ > max_dt_frames:
                continue
            if chain_ok(s, t, max_gap, ang_tol, conn_tol) or (dt_ > 0 and collinear_ok(s, t)):
                parent[find(a)] = find(b)
    groups = {}
    for k, d in enumerate(streaks):
        groups.setdefault(find(k), []).append(d)
    oid = 0
    for g in sorted(groups.values(), key=lambda g: min(d["idx"] for d in g)):
        nfr = len({d["idx"] for d in g})
        cls = "satellite/aircraft" if nfr >= 2 else "meteor candidate"
        for d in g:
            d.update(track=oid, track_len=nfr, n_pieces=len(g), **{"class": cls})
        oid += 1
    for d in dets:
        if d["static"]:
            d.update(track="", track_len=1, n_pieces=1, **{"class": "static artefact"})
        elif d["kind"] == "point":
            d.update(track=oid, track_len=1, n_pieces=1, **{"class": "point flash"})
            oid += 1


def build_composites(dets, frames_bgr, night, k, ker, background, gain=6):
    """Paste every accepted transient into one picture.

    For each frame that has detections, the colour reference (dilated max of the
    neighbour frames, as in detection) is rebuilt, and inside each detection's
    footprint (a 7 px band along a streak, a 6 px disk for a point) every pixel
    that is brighter than the reference is kept:
        composite     = background with the frame's actual pixels pasted in
        only          = black with the excess light (frame - reference) x gain (6)
    Static artefacts are left out."""
    composite = background.copy()
    only = np.zeros_like(background)
    by_frame = {}
    for d in dets:
        if d["class"] != "static artefact":
            by_frame.setdefault(d["idx"], []).append(d)
    for j, ds_ in by_frame.items():
        nb = [frames_bgr[night[i]] for i in range(max(0, j - k), min(len(night), j + k + 1)) if i != j]
        ref = cv2.dilate(np.maximum.reduce(nb), ker)
        f = frames_bgr[night[j]]
        exc = cv2.subtract(f, ref)
        excg = cv2.cvtColor(exc, cv2.COLOR_BGR2GRAY)
        foot = np.zeros(f.shape[:2], np.uint8)
        for d in ds_:
            if d["kind"] == "streak":
                cv2.line(foot, (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"])), 255, 7)
            else:
                cv2.circle(foot, (int(d["x"]), int(d["y"])), 6, 255, -1)
        sel = (foot > 0) & (excg >= 2)
        composite[sel] = np.maximum(composite[sel], f[sel])
        boosted = cv2.convertScaleAbs(exc, alpha=gain)
        only[sel] = np.maximum(only[sel], boosted[sel])
    return composite, only


def SkyCoordMean(ra, dec):
    """Mean direction of a set of sky positions (deg) -> (ra, dec)."""
    r, d = np.radians(ra), np.radians(dec)
    v = np.c_[np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)].mean(0)
    v /= np.linalg.norm(v)
    return float(np.degrees(np.arctan2(v[1], v[0])) % 360), float(np.degrees(np.arcsin(v[2])))


def order_chain_owned(g):
    """Like order_chain, but also returns the detection each vertex belongs to."""
    pts = np.array([[d["x1"], d["y1"]] for d in g] + [[d["x2"], d["y2"]] for d in g], float)
    c = pts.mean(0); _, _, vt = np.linalg.svd(pts - c); ax = vt[0]
    segs = []
    for d in g:
        p, q = np.array([d["x1"], d["y1"]]), np.array([d["x2"], d["y2"]])
        if (p - c) @ ax > (q - c) @ ax:
            p, q = q, p
        segs.append((float((p - c) @ ax), p, q, d))
    segs.sort(key=lambda z: z[0])
    return [(v, d) for _, p, q, d in segs for v in (p, q)]


def order_chain(g):
    """Order a group's pieces along the path and return the polyline vertices."""
    pts = np.array([[d["x1"], d["y1"]] for d in g] + [[d["x2"], d["y2"]] for d in g], float)
    c = pts.mean(0); _, _, vt = np.linalg.svd(pts - c); ax = vt[0]
    segs = []
    for d in g:
        p, q = np.array([d["x1"], d["y1"]]), np.array([d["x2"], d["y2"]])
        if (p - c) @ ax > (q - c) @ ax:
            p, q = q, p
        segs.append((float((p - c) @ ax), p, q))
    segs.sort(key=lambda z: z[0])
    return [v for _, p, q in segs for v in (p, q)]


# ------------------------------------------------------------------------- main
COLORS = {"meteor candidate": (0, 255, 255),       # yellow (BGR)
          "satellite/aircraft": (255, 160, 0),     # blue-ish
          "point flash": (255, 0, 255),            # magenta
          "static artefact": (150, 150, 150)}      # grey


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="out")
    ap.add_argument("--min-exp", type=float, default=40.0, help="night frames: exposure >= this [s]")
    ap.add_argument("--k", type=int, default=2, help="neighbour frames each side for reference")
    ap.add_argument("--dilate", type=int, default=5, help="dilation of reference (px) to absorb star drift")
    ap.add_argument("--nsigma", type=float, default=6.0, help="detection threshold in robust sigma")
    ap.add_argument("--min-thr", type=int, default=7, help="minimum absolute threshold (grey levels)")
    ap.add_argument("--min-len", type=int, default=20, help="minimum streak length (px)")
    ap.add_argument("--min-area", type=int, default=6, help="minimum point-source area (px)")
    ap.add_argument("--site", default="mtjohn",
                    help="observatory: 'mtjohn', 'uc-ilam' or 'lat,lon,height_m' (only affects alt/az; "
                         "RA/Dec are fixed by the stars themselves)")
    ap.add_argument("--utc-offset", default="auto",
                    help="hours to subtract from the overlay clock to get UTC, or 'auto' (tries 13 and 12, "
                         "keeps the one the stars agree with)")
    ap.add_argument("--no-wcs", action="store_true", help="skip astrometric calibration / sky coordinates")
    ap.add_argument("--fits-frames", action="store_true",
                    help="also write a FITS image (with WCS) of every frame that has a detection")
    ap.add_argument("--faint-snr", type=float, default=0.2,
                    help="faint-streak pass: per-pixel SNR to keep (fraction of the main threshold)")
    ap.add_argument("--faint-z", type=float, default=10.0,
                    help="faint-streak pass: minimum along-line significance z (0 disables the pass)")
    ap.add_argument("--faint-min-len", type=int, default=40, help="faint-streak pass: minimum length (px)")
    ap.add_argument("--faint-gap", type=int, default=20, help="faint-streak pass: largest gap bridged in a line (px)")
    ap.add_argument("--max-zenith", type=float, default=0.85,
                    help="use sky out to this fraction of the fisheye radius (cuts horizon)")
    ap.add_argument("--twilight-tol", type=float, default=20.0,
                    help="keep frames whose sky (blue-red) is within this of the darkest frame")
    ap.add_argument("--max-changed", type=float, default=0.004,
                    help="skip frame if this fraction of sky pixels changed (clouds/Moon)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "cutouts"), exist_ok=True)

    fmt = lambda t: t.isoformat(sep=" ") if t else ""
    T0 = time.time()

    # ---------- pass 1: read every frame once, OCR the overlay, measure sky colour
    log("[1/7] Pass 1: reading video, OCR of the timestamp overlay, sky colour per frame")
    use_ocr = check_ocr()
    import pickle
    st_ = os.stat(a.video)
    cache_f = os.path.join(a.out, "ocr_cache.pkl")
    cache_key = (os.path.basename(a.video), st_.st_size)
    ocr_cache = {}
    if os.path.exists(cache_f):
        try:
            key, ocr_cache = pickle.load(open(cache_f, "rb"))
            if key != cache_key:
                ocr_cache = {}
            else:
                log(f"   using cached OCR for {len(ocr_cache)} frames ({cache_f})")
        except Exception:
            ocr_cache = {}
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"ERROR: could not open video {a.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    prog = Progress(total if total > 0 else 0, "frames")
    rows, prev_small, n = [], None, 0
    inner = None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        n += 1
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if inner is None:
            h_, w_ = g.shape
            inner = np.zeros_like(g)
            cv2.circle(inner, (w_ // 2, h_ // 2), int(0.28 * min(h_, w_)), 255, -1)
        if n in ocr_cache:
            ts, exp, t_raw, e_raw = ocr_cache[n]
        elif use_ocr:
            ts, exp, t_raw, e_raw = read_overlay(g)
            ocr_cache[n] = (ts, exp, t_raw, e_raw)
        else:
            ts, exp, t_raw, e_raw = None, None, "", ""
        b, _, r_ = (cv2.mean(f[..., k], mask=inner)[0] for k in range(3))
        small = cv2.resize(g, (g.shape[1] // 4, g.shape[0] // 4), interpolation=cv2.INTER_AREA)
        # fallback duplicate test, used only when no timestamp could be read: compression
        # makes repeated frames differ slightly, and real 45 s frames can be very similar,
        # so this is strict and will miss some repeats
        same_pixels = prev_small is not None and cv2.absdiff(small, prev_small).mean() < 0.12
        prev_small = small
        rows.append(dict(video_frame=n, ts12=ts, exposure_s=exp, ocr_time=t_raw, ocr_exp=e_raw,
                         blue=b - r_, same_pixels=same_pixels))
        prog(n, f"last time read: {t_raw or '-'}")
    cap.release()
    if ocr_cache:
        pickle.dump((cache_key, ocr_cache), open(cache_f, "wb"))
    if n == 0:
        sys.exit("ERROR: no frames could be decoded from the video (is OpenCV built with VP9/webm support?)")
    log(f"   read {n} frames")

    fixed = fix_12h([r["ts12"] for r in rows])
    prev = None
    for r, t in zip(rows, fixed):
        r["timestamp"] = t
        r["duplicate"] = (t == prev) if t is not None else r["same_pixels"]
        if t is not None:
            prev = t
    with open(os.path.join(a.out, "timestamps.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video_frame", "timestamp", "exposure_s", "duplicate", "ocr_time_raw", "ocr_exp_raw"])
        for r in rows:
            w.writerow([r["video_frame"], fmt(r["timestamp"]),
                        r["exposure_s"] if r["exposure_s"] is not None else "", int(r["duplicate"]),
                        r["ocr_time"], r["ocr_exp"]])
    n_ts = sum(r["timestamp"] is not None for r in rows)
    n_ex = sum(r["exposure_s"] is not None for r in rows)
    log(f"   OCR: timestamp read on {n_ts}/{n} frames, exposure on {n_ex}/{n}; "
        f"{sum(r['duplicate'] for r in rows)} duplicate frames")

    # ---------- choose the dark-night frames
    log("[2/7] Selecting dark-night frames")
    uniq = [i for i, r in enumerate(rows) if not r["duplicate"]]
    if n_ex >= 0.5 * n:
        cand = [i for i in uniq if rows[i]["exposure_s"] is not None and rows[i]["exposure_s"] >= a.min_exp]
        log(f"   {len(cand)} unique frames with exposure >= {a.min_exp:g} s")
        if not cand:
            exps = sorted({r["exposure_s"] for r in rows if r["exposure_s"] is not None})
            log(f"   no frame reached --min-exp; exposures read were e.g. {exps[-8:]} -> falling back to sky colour")
            cand = uniq
    else:
        log("   exposure not available from OCR -> using sky colour only"
            + ("" if n_ts else "\n   (no timestamps either: repeated frames are only partly detected)"))
        cand = uniq
    # the auto-stretched sky turns blue in twilight and daylight: (blue - red) is a
    # brightness-independent darkness measure.  Keep frames near the darkest value,
    # and only the longest unbroken run of them (the night is one continuous block).
    blue = np.array([rows[i]["blue"] for i in cand])
    ok_ = blue - blue.min() <= a.twilight_tol
    best, cur = (0, 0), None
    for k, v in enumerate(ok_):
        if v and cur is None:
            cur = k
        if (not v or k == len(ok_) - 1) and cur is not None:
            end = k + 1 if v else k
            if end - cur > best[1] - best[0]:
                best = (cur, end)
            cur = None
    night = cand[best[0]:best[1]]
    if len(night) < 2 * a.k + 1:
        sys.exit(f"ERROR: only {len(night)} dark-night frames found (need at least {2 * a.k + 1}).\n"
                 f"       Check timestamps.csv; try --twilight-tol larger or --min-exp smaller.")
    log(f"   {len(night)} dark-night frames: video frames {rows[night[0]]['video_frame']}"
        f"-{rows[night[-1]]['video_frame']}  ({fmt(rows[night[0]]['timestamp']) or 'no time'}"
        f" -> {fmt(rows[night[-1]]['timestamp']) or 'no time'})")

    # ---------- pass 2: load only the night frames
    log("[3/7] Pass 2: loading the night frames")
    want = set(night)
    frames_bgr = [None] * n
    cap = cv2.VideoCapture(a.video)
    prog = Progress(n, "frames"); prog.step = max(1, n // 4)
    for i in range(n):
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            frames_bgr[i] = f
        prog(i + 1)
    cap.release()
    night = [i for i in night if frames_bgr[i] is not None]
    gray = [cv2.cvtColor(frames_bgr[i], cv2.COLOR_BGR2GRAY) for i in night]

    log("[4/7] Sky mask, max stack and median star field")
    stack = np.stack(gray[:: max(1, len(gray) // 60)])
    med = np.median(stack, axis=0).astype(np.uint8)
    sky, (cx, cy, R) = sky_mask(med)
    mask = static_mask(med, sky, (cx, cy, R), a.max_zenith)
    log(f"   masked {static_mask.n_masts} straight mast/pole segments")
    log(f"   sky circle centre=({cx:.0f},{cy:.0f}) R={R:.0f}px; "
        f"{100 * (mask > 0).sum() / mask.size:.0f}% of image used")
    cv2.imwrite(os.path.join(a.out, "mask.png"), mask)

    # ---------- astrometric calibration (pixel <-> alt/az <-> RA/Dec)
    model = None
    if a.no_wcs:
        log("[5/7] Astrometric calibration skipped (--no-wcs)")
    elif WCSM is None:
        log(f"[5/7] Astrometric calibration skipped: {_WCS_IMPORT_ERROR}\n"
            "      install with:  pip install astropy scipy")
    elif not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(WCSM.__file__)), "bright_stars.csv")):
        log("[5/7] Astrometric calibration skipped: bright_stars.csv not found next to allsky_wcs.py")
    elif any(rows[i]["timestamp"] is None for i in night[:: max(1, len(night) // 8)]):
        log("[5/7] Astrometric calibration skipped: no timestamps (OCR) for the night frames")
    else:
        log("[5/7] Astrometric calibration against the Yale Bright Star Catalogue")
        offs = [13.0, 12.0] if a.utc_offset == "auto" else [float(a.utc_offset)]
        wmask = static_mask(med, sky, (cx, cy, R), 0.97)          # use stars almost to the horizon
        model = WCSM.calibrate(gray, [rows[i]["timestamp"] for i in night], wmask, (cx, cy), R,
                               WCSM.parse_site(a.site), offs, log=log)
        if model:
            st_ = model["stats"]
            log(f"   camera model: UTC = overlay time - {model['utc_offset_h']:g} h; "
                f"{int(st_['n_matches'])} star matches; rms {st_['rms_arcmin']:.1f} arcmin; "
                f"{st_['px_per_deg_zenith']:.2f} px/deg at zenith")
            WCSM.save_model(model, os.path.join(a.out, "wcs_model.json"))
            WCSM.draw_wcs_check(model, frames_bgr[night[len(night) // 2]], rows[night[len(night) // 2]]["timestamp"],
                                mask, os.path.join(a.out, "wcs_check.png"))

    # ---------- max stack of raw night frames (colour)
    mx = frames_bgr[night[0]].copy()
    for i in night[1:]:
        np.maximum(mx, frames_bgr[i], out=mx)
    cv2.imwrite(os.path.join(a.out, "max_stack.png"), mx)

    # ---------- difference imaging
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (a.dilate, a.dilate))
    acc = np.zeros(gray[0].shape, np.uint16)       # sum of positive residuals
    max_snr = np.zeros(gray[0].shape, np.float32)  # diagnostic: best SNR each pixel reached
    frame_log = []
    all_dets, skipped = [], []
    sky_px = (mask > 0).sum()
    log(f"[6/7] Difference imaging on {len(gray)} frames")
    prog = Progress(len(gray), "frames")
    for j in range(len(gray)):
        prog(j + 1, f"detections so far: {len(all_dets)}")
        ref, diff, diff_s, sig, sigma, snr = frame_products(gray, j, a.k, ker, mask, a.nsigma, a.min_thr)
        thr = int(round(max(a.min_thr, a.nsigma * sigma)))
        changed = ((snr >= 1) & (mask > 0)).sum() / sky_px
        np.maximum(max_snr, np.where(mask > 0, snr, 0), out=max_snr)
        frame_log.append([rows[night[j]]["video_frame"], fmt(rows[night[j]]["timestamp"]),
                          round(sigma, 2), thr, round(changed * 100, 3)])
        if changed > a.max_changed:
            skipped.append((rows[night[j]]["video_frame"], rows[night[j]]["timestamp"], changed))
            continue
        dets, binary = detect_in_frame(diff, snr, mask, thr, a.min_len, a.min_area, ds=diff_s,
                                       faint_snr=a.faint_snr, faint_z=a.faint_z, faint_min_len=a.faint_min_len,
                                       faint_gap=a.faint_gap, sig=sig)
        acc += np.where(mask > 0, diff, 0).astype(np.uint16)
        f = frames_bgr[night[j]]
        for d in dets:
            fm = np.zeros_like(binary)
            if d["kind"] == "streak":
                cv2.line(fm, (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"])), 255, 3)
            else:
                cv2.circle(fm, (int(d["x"]), int(d["y"])), 3, 255, -1)
            px = f[fm > 0].astype(float)
            d["b"], d["g"], d["r"] = [round(v, 1) for v in px.mean(axis=0)]
            d.update(idx=j, video_frame=rows[night[j]]["video_frame"],
                     timestamp=rows[night[j]]["timestamp"], thr=thr)
        all_dets += dets
    log(f"[7/7] Grouping {len(all_dets)} detections into objects and writing outputs")
    flag_static(all_dets)
    link_objects(all_dets)

    # ---------- outputs
    base = cv2.addWeighted(mx, 0.6, np.zeros_like(mx), 0.4, 0)
    ann = base.copy()
    objs = {}
    for d in all_dets:
        if d["class"] != "static artefact":
            objs.setdefault(d["track"], []).append(d)
    for d in all_dets:
        if d["class"] == "static artefact":
            x, y = int(d["x"]), int(d["y"])
            cv2.drawMarker(ann, (x, y), COLORS["static artefact"], cv2.MARKER_TILTED_CROSS, 12, 1, cv2.LINE_AA)
    for oid, g in objs.items():
        c = COLORS[g[0]["class"]]
        if g[0]["kind"] == "point":
            cv2.circle(ann, (int(g[0]["x"]), int(g[0]["y"])), 8, c, 1, cv2.LINE_AA)
            continue
        poly = order_chain(g)
        for k in range(len(poly) - 1):
            p, q = tuple(map(int, poly[k])), tuple(map(int, poly[k + 1]))
            if k % 2 == 0:
                cv2.line(ann, p, q, c, 2, cv2.LINE_AA)          # detected piece
            else:
                cv2.line(ann, p, q, c, 1, cv2.LINE_AA)          # bridged gap
        if len(g) > 1:
            px, py = map(int, poly[0])
            cv2.putText(ann, f"#{oid}", (px + 6, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
    y = 1080 - 90
    for name, c in COLORS.items():
        if name == "static artefact":
            cnt = sum(1 for d in all_dets if d["class"] == name)
            label = f"{name} (rejected): {cnt}"
        else:
            cnt = len({d["track"] for d in all_dets if d["class"] == name})
            label = f"{name}: {cnt}"
        cv2.putText(ann, label, (760, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
        y += 20
    cv2.imwrite(os.path.join(a.out, "transients.png"), ann)

    sub = night[:: max(1, len(night) // 40)]
    background = np.median(np.stack([frames_bgr[i] for i in sub]), axis=0).astype(np.uint8)
    composite, only = build_composites(all_dets, frames_bgr, night, a.k, ker, background)
    outside = np.zeros(mx.shape[:2], np.uint8)
    cv2.circle(outside, (int(cx), int(cy)), int(R), 255, -1)
    outside = outside == 0
    cv2.imwrite(os.path.join(a.out, "transients_composite.png"), composite)
    only[outside] = 0
    cv2.imwrite(os.path.join(a.out, "transients_only.png"), only)
    clean = mx.copy(); clean[outside] = 0
    cv2.imwrite(os.path.join(a.out, "max_stack_clean.png"), clean)
    cv2.imwrite(os.path.join(a.out, "max_snr.png"),
                cv2.applyColorMap(np.clip(max_snr * 85, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO))
    np.save(os.path.join(a.out, "max_snr.npy"), max_snr)
    with open(os.path.join(a.out, "frame_log.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["video_frame", "timestamp", "median_sigma", "threshold", "pct_sky_over_threshold"])
        w.writerows(frame_log)
    res = np.clip(acc * 3, 0, 255).astype(np.uint8)
    res = cv2.applyColorMap(res, cv2.COLORMAP_INFERNO)
    cv2.imwrite(os.path.join(a.out, "residual_sum.png"), res)

    # ---------- sky coordinates for every detection
    sky_cols = ["time_utc", "mjd", "ra_deg", "dec_deg", "alt_deg", "az_deg",
                "ra1_deg", "dec1_deg", "ra2_deg", "dec2_deg"]
    if model:
        X, Y, LT, ref = [], [], [], []
        for k, d in enumerate(all_dets):
            lt = rows[night[d["idx"]]]["timestamp"]
            pts = [("c", d["x"], d["y"])]
            if d["kind"] == "streak":
                pts += [("1", d["x1"], d["y1"]), ("2", d["x2"], d["y2"])]
            for tag, x_, y_ in pts:
                X.append(x_); Y.append(y_); LT.append(lt); ref.append((k, tag))
        if X:
            sk = WCSM.sky_of_points(model, X, Y, LT)
            for i, (k, tag) in enumerate(ref):
                d = all_dets[k]
                if tag == "c":
                    d.update(time_utc=sk["t"][i].isot[:19], mjd=round(float(sk["t"][i].mjd), 6),
                             ra_deg=round(float(sk["ra"][i]), 4), dec_deg=round(float(sk["dec"][i]), 4),
                             alt_deg=round(float(sk["alt"][i]), 3), az_deg=round(float(sk["az"][i]), 3))
                else:
                    d[f"ra{tag}_deg"] = round(float(sk["ra"][i]), 4); d[f"dec{tag}_deg"] = round(float(sk["dec"][i]), 4)

    with open(os.path.join(a.out, "transients.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "class", "object", "frames_in_object", "video_frame", "timestamp",
                    "x", "y", "x1", "y1", "x2", "y2", "length_px", "peak", "flux", "threshold", "line_z", "found_by", "mean_R", "mean_G", "mean_B"]
                   + (sky_cols if model else []))
        for k, d in enumerate(all_dets):
            w.writerow([k, d["class"], d["track"], d["track_len"], d["video_frame"],
                        fmt(d["timestamp"]), round(d["x"], 1), round(d["y"], 1),
                        round(d["x1"], 1), round(d["y1"], 1), round(d["x2"], 1), round(d["y2"], 1),
                        round(d["length"], 1), d["peak"], d["flux"], d["thr"], d.get("z", ""),
                        "faint pass" if d.get("faint") else "bright pass", d["r"], d["g"], d["b"]]
                       + ([d.get(c_, "") for c_ in sky_cols] if model else []))
            # cutout
            f = frames_bgr[night[d["idx"]]]
            pad = 40
            x0 = int(max(0, min(d["x1"], d["x2"]) - pad)); x1 = int(min(f.shape[1], max(d["x1"], d["x2"]) + pad))
            y0 = int(max(0, min(d["y1"], d["y2"]) - pad)); y1 = int(min(f.shape[0], max(d["y1"], d["y2"]) + pad))
            cut = cv2.resize(f[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(a.out, "cutouts", f"{k:04d}_{d['class'].replace('/', '-').replace(' ', '_')}.png"), cut)

    with open(os.path.join(a.out, "skipped_frames.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["video_frame", "timestamp", "fraction_changed"])
        for v, t, c in skipped:
            w.writerow([v, fmt(t), round(c, 5)])

    obj_rows, sky_objs = [], []
    exp_s = rows[night[0]]["exposure_s"] or ""
    for oid, g in sorted(objs.items()):
        if g[0]["kind"] == "streak":
            owned = order_chain_owned(g)
        else:
            owned = [(np.array([g[0]["x"], g[0]["y"]]), g[0])] * 2
        poly = [v for v, _ in owned]
        L = sum(np.linalg.norm(poly[k + 1] - poly[k]) for k in range(len(poly) - 1))
        fr_ = sorted({d["video_frame"] for d in g}); tt = sorted(fmt(d["timestamp"]) for d in g)
        row = dict(object=oid, **{"class": g[0]["class"]}, n_pieces=len(g), n_frames=len(fr_),
                   first_frame=fr_[0], last_frame=fr_[-1], start_time_local=tt[0], end_time_local=tt[-1],
                   path_length_px=round(L, 1), start_x=round(poly[0][0], 1), start_y=round(poly[0][1], 1),
                   end_x=round(poly[-1][0], 1), end_y=round(poly[-1][1], 1))
        if model:
            sk = WCSM.sky_of_points(model, [v[0] for v in poly], [v[1] for v in poly],
                                    [rows[night[d["idx"]]]["timestamp"] for _, d in owned])
            ts_ = sorted(sk["t"].isot); mj = sorted(sk["t"].mjd)
            vec = SkyCoordMean(sk["ra"], sk["dec"])
            row.update(t_first_utc=ts_[0][:19], t_last_utc=ts_[-1][:19],
                       mjd_first=round(float(mj[0]), 6), mjd_last=round(float(mj[-1]), 6),
                       exposure_s=exp_s,
                       ra_deg=round(vec[0], 4), dec_deg=round(vec[1], 4),
                       ra_start_deg=round(float(sk["ra"][0]), 4), dec_start_deg=round(float(sk["dec"][0]), 4),
                       ra_end_deg=round(float(sk["ra"][-1]), 4), dec_end_deg=round(float(sk["dec"][-1]), 4),
                       alt_deg=round(float(np.mean(sk["alt"])), 2), az_deg=round(float(sk["az"][len(poly) // 2]), 2),
                       track_length_deg=round(WCSM.great_circle_length(sk["ra"], sk["dec"]), 3),
                       pos_err_arcmin=round(model["stats"]["rms_arcmin"], 2),
                       track_radec=";".join(f"{r_:.4f}:{d_:.4f}" for r_, d_ in zip(sk["ra"], sk["dec"])))
            sky_objs.append(dict(row, track_ra=list(sk["ra"]), track_dec=list(sk["dec"])))
        obj_rows.append(row)
    cols = list(obj_rows[0].keys()) if obj_rows else ["object"]
    with open(os.path.join(a.out, "objects.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(obj_rows)
    if model and obj_rows:
        from astropy.table import Table
        tab = Table(rows=[[r[c_] for c_ in cols] for r in obj_rows], names=cols)
        for c_ in ("ra_deg", "dec_deg", "ra_start_deg", "dec_start_deg", "ra_end_deg", "dec_end_deg", "track_length_deg"):
            tab[c_].unit = "deg"
        tab["pos_err_arcmin"].unit = "arcmin"
        tab["ra_deg"].meta = {"ucd": "pos.eq.ra;meta.main"}
        tab.meta["description"] = ("All-sky camera transients. RA/Dec ICRS (J2000) from a star-calibrated camera "
                                   "model; times UTC (overlay clock converted). Exposure-limited time resolution.")
        tab.write(os.path.join(a.out, "objects.vot"), format="votable", overwrite=True)
        n0, n1 = rows[night[0]]["timestamp"], rows[night[-1]]["timestamp"]
        WCSM.draw_sky_map(sky_objs, os.path.join(a.out, "sky_map.png"),
                          f"Transients in equatorial coordinates (ICRS), night of {n0:%Y-%m-%d} "
                          f"{n0:%H:%M}-{n1:%H:%M} local")
        # FITS WCS header for each frame with a detection
        os.makedirs(os.path.join(a.out, "wcs"), exist_ok=True)
        if a.fits_frames:
            os.makedirs(os.path.join(a.out, "fits"), exist_ok=True)
        fidx = sorted({d["idx"] for d in all_dets if d["class"] != "static artefact"})
        log(f"   writing FITS WCS headers for {len(fidx)} frames")
        import datetime as _dt
        from astropy.time import Time as _T
        worst = 0.0
        for j in fidx:
            lt = rows[night[j]]["timestamp"]
            t_ = _T(lt - _dt.timedelta(hours=model["utc_offset_h"]), scale="utc")
            w_, rms_, mx_ = WCSM.frame_fits_wcs(model, t_, gray[j].shape, sip_degree=7, min_alt=10)
            worst = max(worst, mx_)
            h_ = w_.to_header(relax=True)
            h_["MJD-OBS"] = (round(t_.mjd, 6), "overlay time converted to UTC")
            if exp_s != "":
                h_["EXPTIME"] = (float(exp_s), "s")
            lat_, lon_, hgt_ = model["site"]
            h_["OBSGEO-B"], h_["OBSGEO-L"], h_["OBSGEO-H"] = lat_, lon_, hgt_
            h_["WCSFITER"] = (round(rms_, 3), "arcmin rms of this SIP WCS vs camera model")
            h_["ASTRMS"] = (round(model["stats"]["rms_arcmin"], 2), "arcmin rms of camera model vs stars")
            h_["COMMENT"] = "Valid above 10 deg altitude. ARC projection + SIP order 7."
            vf = rows[night[j]]["video_frame"]
            h_.tofile(os.path.join(a.out, "wcs", f"frame_{vf:04d}.hdr"), sep="\n", endcard=True,
                      padding=False, overwrite=True)
            if a.fits_frames:
                from astropy.io import fits as _fits
                _fits.PrimaryHDU(gray[j], header=h_).writeto(os.path.join(a.out, "fits", f"frame_{vf:04d}.fits"),
                                                           overwrite=True)
        log(f"   per-frame WCS matches the camera model to <= {worst:.2f} arcmin")
    from collections import Counter
    cnt = Counter(g[0]["class"] for g in objs.values())
    log("Done in {:.0f} s.  Objects: {} meteor candidates, {} satellite/aircraft, {} point flashes; "
        "{} static artefacts rejected; {} frames skipped (cloud/Moon).".format(
            time.time() - T0, cnt["meteor candidate"], cnt["satellite/aircraft"], cnt["point flash"],
            sum(d["class"] == "static artefact" for d in all_dets), len(skipped)))
    log(f"Outputs in {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
