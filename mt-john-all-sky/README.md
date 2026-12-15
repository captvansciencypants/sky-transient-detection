# All-sky camera transient detector

Finds meteors, satellites/aircraft and short flashes in a night of all-sky
camera frames (a time-lapse video). It classifies each one and gives it a UTC
time and sky coordinates (RA/Dec), so you can compare detections with
astronomical alert systems.

## Files

| File | Purpose | Needed? |
|---|---|---|
| `detect_transients.py` | Main program: reads the video, finds and classifies transients, writes all images and tables | Always |
| `allsky_wcs.py` | Calibrates the camera against catalogue stars and gives RA/Dec, alt/az and FITS WCS (used by `detect_transients.py`; not run on its own) | For sky coordinates |
| `bright_stars.csv` | Star catalogue (Yale Bright Star Catalogue, V ≤ 6) used for the calibration | For sky coordinates |
| `crossmatch_alerts.py` | Separate tool: compares the results with alert lists (LSST brokers, TNS, GCN, CNEOS fireballs, ...) | Only for alert matching |
| `environment.yml` | Conda environment with every package needed | For installation |

Keep all files in the same folder. Without `allsky_wcs.py`, `bright_stars.csv`
or astropy, detection still runs, but it skips the sky coordinates and prints
which piece is missing.

## 1. Install

You need [Miniforge](https://github.com/conda-forge/miniforge), Miniconda or
Anaconda. In a terminal, inside this folder:

```bash
conda env create -f environment.yml
conda activate allsky-transients
```

This installs Python, NumPy, OpenCV (with FFmpeg, to read `.webm` video),
SciPy, astropy, matplotlib, and the Tesseract OCR program with its Python
interface `pytesseract`. Tesseract reads the time printed on each frame.

Check that it worked:

```bash
python -c "import cv2, astropy, pytesseract; print(pytesseract.get_tesseract_version())"
```

You only need to install once. In each new terminal session, just run
`conda activate allsky-transients`.

> Avoid installing `opencv-python` with pip into the same environment. It can
> conflict with the conda-forge OpenCV and lose `.webm` support.

## 2. Run the detector

```bash
python detect_transients.py PATH/TO/VIDEO.webm --out results_20261214
```

A run takes about 1–4 minutes. The first run on a video is the slowest because
it reads the timestamp on every frame; the readings are cached in the output
folder, so later runs on the same video are faster. The script prints progress
through 7 stages:

```
[1/7] Pass 1: reading video, OCR of the timestamp overlay, sky colour per frame
[2/7] Selecting dark-night frames
[3/7] Pass 2: loading the night frames
[4/7] Sky mask, max stack and median star field
[5/7] Astrometric calibration against the Yale Bright Star Catalogue
[6/7] Difference imaging on N frames
[7/7] Grouping detections into objects and writing outputs
Done in 53 s.  Objects: 33 meteor candidates, 12 satellite/aircraft, 52 point flashes; ...
```

### Camera site

RA/Dec come from the stars themselves and do **not** depend on the site.
The site only affects altitude/azimuth. The default is Mt John Observatory.
If the camera is elsewhere:

```bash
python detect_transients.py VIDEO.webm --out results --site uc-ilam
python detect_transients.py VIDEO.webm --out results --site -43.5225,172.5810,20    # lat,lon(east),height_m
```

### Time zone

The overlay clock shows local time. By default (`--utc-offset auto`), the
script tries UTC+13 (NZDT) and UTC+12 (NZST) and keeps whichever one the stars
agree with. For these videos that is UTC+13. To force an offset, use
`--utc-offset 13`.

## 3. Outputs (in the `--out` folder)

**Images**

| File | What it shows |
|---|---|
| `transients.png` | Classification image: max stack with each detection marked. Yellow = meteor candidate, blue = satellite/aircraft, magenta = point flash, grey × = rejected static artefact |
| `transients_composite.png` | Every transient pasted onto the median night sky |
| `transients_only.png` | Every transient on a black background (excess light ×6) |
| `max_stack.png` | Maximum of all night frames (star trails), camera overlay included |
| `max_stack_clean.png` | Same, with everything outside the sky circle blacked out |
| `sky_map.png` | All objects on an RA/Dec map |
| `wcs_check.png` | Calibration check: catalogue stars (green), planets (orange) and the RA/Dec grid drawn from the camera model. They should sit on the real stars |
| `max_snr.png` | Diagnostic: the best signal-to-noise each pixel reached; faint streaks show here even if they were not detected |
| `mask.png` | Sky region searched (masts, lamps and horizon removed) |
| `cutouts/` | Zoomed cutout of each detection |

**Tables**

| File | Contents |
|---|---|
| `objects.csv` | **One row per object** (streak pieces merged): class, frames, local and UTC times, MJD, RA/Dec of start/middle/end, full sky track (`track_radec`), alt/az, track length, position error |
| `objects.vot` | The same as a VOTable, for TOPCAT, Aladin or astropy |
| `transients.csv` | One row per detected piece, with its object number, pixel and sky positions, brightness and colour |
| `timestamps.csv` | OCR'd time, exposure and duplicate flag for every video frame |
| `frame_log.csv` | Noise level and threshold per frame |
| `skipped_frames.csv` | Frames rejected because of cloud or moonlight |
| `wcs_model.json` | The fitted camera model |
| `wcs/frame_NNNN.hdr` | Standard FITS WCS header (ARC + SIP) for every frame with a detection |

Add `--fits-frames` to also write each of those frames as a FITS image with
its WCS (`fits/`).

### Classes

- **meteor candidate**: a streak in one frame only (a meteor lasts < 1 s; the exposure is 45 s).
- **satellite/aircraft**: a streak that continues across ≥ 2 consecutive frames. Aircraft often show red/green colour; see `mean_R/G/B` in `transients.csv`.
- **point flash**: a compact spot in one frame (satellite glint, flash, or noise; check the cutout).
- **static artefact**: repeated hits at the same pixel on unrelated frames (pole top, hot pixel); rejected.

### Accuracy

- Positions: about 3.5 arcmin RMS (half a pixel), checked against more than 1,000 stars in frames not used for calibration.
- Times: the camera does not say where in the 45 s exposure the timestamp falls, so treat each time as ±45 s.

## 4. Compare with alert systems

Export alerts for the same night as a CSV from any source, such as a Rubin/LSST
broker (ALeRCE, AMPEL, ANTARES, Babamul, Fink, Lasair, Pitt-Google), a TNS
search, saved GCN notices or a nova list. Then run:

```bash
python crossmatch_alerts.py results_20261214/objects.csv alerts.csv --out matches.csv
```

The column names for RA, Dec, time and name are found automatically. RA/Dec
can be in degrees or `hh:mm:ss / dd:mm:ss`, and time can be ISO, JD or MJD.
If the automatic detection picks the wrong columns, use
`--ra-col --dec-col --time-col --name-col`.

A **match** means the alert lies within `--radius-arcmin` (default 15) of the
object's sky track **and** its time falls inside the object's exposure(s),
widened by `--time-window-s` (default 60).

```bash
# slow transients (supernovae, novae): ignore the time
python crossmatch_alerts.py results/objects.csv tns_export.csv --any-time

# alert file with its own position error column, in arcsec
python crossmatch_alerts.py results/objects.csv grb.csv --err-col error_radius --err-scale 0.0167

# add fireballs detected by US government sensors (NASA/JPL CNEOS; needs internet)
python crossmatch_alerts.py results/objects.csv --cneos --model results/wcs_model.json
```

Note: the camera reaches only about magnitude 5, while LSST and most supernova
alerts are magnitude 16–24. Expect matches only for very bright events, such as
bright novae, fireballs or exceptional gamma-ray burst flashes.

## 5. Options (`detect_transients.py`)

| Option | Default | Meaning |
|---|---|---|
| `--out` | `out` | Output folder |
| `--site` | `mtjohn` | `mtjohn`, `uc-ilam`, or `lat,lon,height_m` |
| `--utc-offset` | `auto` | Hours to subtract from the overlay clock to get UTC |
| `--no-wcs` | off | Skip sky coordinates |
| `--fits-frames` | off | Also write FITS images of frames with detections |
| `--min-exp` | 40 | Night frames have exposure ≥ this (s) |
| `--twilight-tol` | 20 | How strictly twilight frames are removed (sky colour) |
| `--nsigma` | 6 | Main detection threshold (× local noise) |
| `--min-thr` | 7 | Minimum threshold (grey levels) |
| `--min-len` | 20 | Minimum streak length (px), bright pass |
| `--min-area` | 6 | Minimum point size (px) |
| `--faint-snr` | 0.2 | Faint-streak pass: per-pixel level kept |
| `--faint-z` | 10 | Faint-streak pass: required along-line significance (0 = off) |
| `--faint-min-len` | 40 | Faint-streak pass: minimum length (px) |
| `--faint-gap` | 20 | Faint-streak pass: largest gap bridged (px) |
| `--max-zenith` | 0.85 | Fraction of the fisheye radius searched (cuts the horizon) |
| `--max-changed` | 0.004 | Skip a frame if this fraction of sky changed (cloud/Moon) |
| `--k` | 2 | Neighbour frames each side used as reference |
| `--dilate` | 5 | Reference dilation (px) to absorb star motion |

Tuning tips:
- Missing faint streaks that are visible in `max_snr.png`: try `--faint-z 8`. Below about 8, expect some false lines.
- Too many false points: raise `--nsigma` or `--min-area`.
- Different cadence or lens: set `--dilate` to about 2 × (largest star drift over `--k` frames) + 1.

## 6. Troubleshooting

| Message / symptom | Fix |
|---|---|
| `pytesseract is not installed` or `Tesseract program was not found` | Activate the conda environment, or `conda install -c conda-forge tesseract pytesseract`. Without OCR, night frames are chosen by sky colour and there are no timestamps or sky coordinates |
| `only N dark-night frames found` | Check `timestamps.csv`; try a larger `--twilight-tol` or a smaller `--min-exp` |
| `no frames could be decoded` | OpenCV lacks `.webm` support; use the conda-forge `opencv` from `environment.yml` |
| `Astrometric calibration skipped` | Make sure `allsky_wcs.py` and `bright_stars.csv` are next to `detect_transients.py` and astropy is installed |
| `astrometric fit is poor` | Check `wcs_check.png`; often caused by cloud or a wrong clock. Try `--utc-offset 13` or `12` |
| Out of memory | The night frames are held in RAM (about 1.5 GB for 400 frames of 1080×1080) |
