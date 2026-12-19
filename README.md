# ASTRA 6.3 counts the oil in Cushing from space

ASTRA 6.3 looks down at Cushing, Oklahoma, the delivery hub for WTI crude futures and the largest oil storage hub in the U.S. It finds every storage tank, reads the shadow inside each floating roof and turns it into barrels.

This run: **216 tanks, 24.31M barrels**, two days before the weekly EIA report. The EIA printed **24.2M** for Cushing. Off by 0.5%.

## The method: oil from shadows

Most large crude tanks have a **floating roof**: a steel disc that rests directly on the oil and rises and falls with it.

- Full tank: the roof sits near the top of the wall.
- Empty tank: the roof sits low, with a tall wall above it.

The sun hits the tank at an angle, so the wall on the sun side casts a shadow onto the roof. From above it looks like a dark crescent along one edge of the circle.

- Roof high: little wall above it, thin crescent.
- Roof low: tall wall above it, wide crescent.

The width of that crescent tells you how far the oil level has dropped.

### Step by step

1. **Find the tanks.** Bright, low-saturation roof discs are detected in the aerial image and fitted with a circle (centre, radius).
2. **Measure the shadow.** Along the sun direction, measure how far the dark crescent reaches into the tank. Pixels → metres using the ground resolution (0.6 m per pixel here).
3. **Sun elevation.** Computed from the capture date, time and coordinates.
4. **Roof drop.**

   ```
   roof drop = shadow length × tan(sun elevation)
   ```

5. **Fill level.**

   ```
   fill = 1 − roof drop / wall height
   ```

6. **Barrels.**

   ```
   volume (m³) = π × r² × wall height × fill
   barrels     = volume × 6.29
   ```

7. **Add up every tank.**

### Worked example: tank #061

| | |
|---|---|
| Diameter | 77.5 m |
| Wall height | 14.6 m |
| Shadow length | 18.0 m |
| Sun elevation | 33° (tan ≈ 0.66) |
| Roof drop | 18.0 × 0.66 ≈ 11.8 m |
| Fill | 1 − 11.8 / 14.6 ≈ **18%** |
| Oil in tank | ≈ 83k bbl |

### Where the method breaks

- It only works on floating-roof tanks. A fixed-roof tank looks the same full or empty.
- Images are rarely shot straight down. A slightly oblique view shows part of the inner wall, which looks like shadow and has to be corrected.
- It needs a clear sky. Early morning and late afternoon shadows are too long and overlap.
- One image is one moment. Commercial providers image the hubs often and calibrate against EIA prints to get within a few percent.

## Why it matters

- Cushing is the physical delivery point for NYMEX WTI futures, so its inventory moves the price.
- The EIA publishes Cushing stocks once a week, on Wednesday at 10:30 ET, and the whole market trades the same number at the same second.
- Knowing the number before the print means being positioned before the move instead of reacting to it.

## What's in the video

- **Orbital zoom:** Sentinel-2 view of north-central Oklahoma, zooming into Cushing and handing over to 0.6 m aerial imagery. Title: `CUSHING, OKLAHOMA, USA · the tank farm where the price of WTI oil is set`.
- **HUD:** `ASTRA 6.3 · ORBITAL ANALYSIS · LIVE`, live lat/lon, field of view, ground resolution, scale bar.
- **Detection:** a scan line sweeps the hub and rings every tank it passes. Counter to 216.
- **Close-up:** tank #061 with a measured ring, the real shadow pixels tinted orange, the sun vector, the shadow measurement, roof drop and `FILL 18%`.
- **Whole hub:** every tank gets a fill arc coloured from red (empty) to green (full), with its percentage. Storage counter to 24.31M bbl, capacity 67.7M bbl.
- **Finale:** `ASTRA 6.3 vs EIA` card, Δ 0.5%, 48 hours earlier, and a WTI chart marking the ASTRA read and the EIA print, ending at $81.25.

- **Music:** the published cut uses a free trap type beat ("ROLEX"), 55.2–76.2 s of the track, placed so the 808 drop after the quiet break lands exactly on the start of the scan (3.4 s). The beat is not included in this repo. [`music.py`](music.py) is an original fully synthesized cinematic alternative, timed to the same cues.

Style: dark HUD, cyan `#00E5FF` accent, amber for the sun, DejaVu Sans Mono and Inter, 1920×1080, 30 fps, 21 s.

## How it was made

1. **Imagery.** Pulled from Microsoft Planetary Computer with [`fetch_imagery.js`](fetch_imagery.js), run in the browser console:
   - USDA NAIP aerial imagery over the Cushing hub, 0.3 m source, stitched from 4 tiles at 0.6 m (12768 × 11096 px).
   - ESA Sentinel-2 L2A true colour for the zoom (10 m and 60 m).
2. **Colour match.** [`prep.py`](prep.py) matches the Sentinel-2 colours to NAIP so the zoom hand-over is seamless.
3. **Detection.** [`detect.py`](detect.py): median filter, threshold bright low-saturation roofs, distance-transform peaks, reject anything with a bright ring around it (pads, roads, roofs of buildings).
4. **Rim fit and shadow.** [`refine.py`](refine.py): local Hough circle fit for the real rim, then the share of dark pixels inside it. Isolated detections are dropped.
5. **Fill and barrels.** [`fill.py`](fill.py): final filter on roof brightness and contrast, fill level from the shadow, capacity from radius × 14.6 m wall.
6. **Render.** [`render.py`](render.py): affine warps of the image pyramid for the camera, cairo for the HUD, ffmpeg for encoding. Two processes in parallel.
7. **Music.** [`music.py`](music.py) synthesizes a string ensemble (detuned voices with random phases, vibrato and stereo spread), low brass, felt piano with inharmonic partials, taiko, sub drops, swells, bells and a clock tick with numpy/scipy. Mix: kick sidechain on the ostinato, convolution hall reverb, RMS glue compression and soft clipping. Every cue is timed to the render.
8. **Clean.** [`clean_metadata.sh`](clean_metadata.sh) strips container tags and encoder strings.

Final tank list: [`data/tanks.json`](data/tanks.json) (pixel x/y/r in the stitched NAIP frame, shadow share, fill, capacity in barrels).

## Run it

```bash
pip install -r requirements.txt     # also needs ffmpeg, DejaVu Sans Mono and Inter fonts
./build.sh cushing_pack.tar                     # synthesized score
./build.sh cushing_pack.tar beat.m4a 55.24      # your own track, drop at 3.4 s
```

Test stills for chosen times: `python3 render.py stills 1.6 5.0 10.8 15.0 20.8` (written to `/tmp`).

## Prompts we used

1. **Research**
   > Analyse these GPT-6.3 Astra posts, see what ideas people used, and come up with something nobody has done yet.

2. **Pick the idea**
   > I like the fourth option, counting oil in tanks by their shadows from a satellite. How do you see it?

3. **Real footage**
   > All the examples use real video, so I need real footage too. Find satellite imagery where the tanks in Oklahoma are visible and put it all together.

4. **Fix the numbers**
   > Is the $71 price current?

5. **Write the post**
   > Make the post text.

6. **Add music**
   > Add music to the video.

7. **Swap the track**
   > Plastic music, make something better. Use this music.

## Imagery credits

- USDA Farm Service Agency, National Agriculture Imagery Program (NAIP). Public domain.
- Contains modified Copernicus Sentinel data, processed by ESA.
- Accessed through Microsoft Planetary Computer.

## Post

See [POST.md](POST.md).

---

<sub>For entertainment. The demo is staged: the tanks, their positions and the shadows are real, but the per-tank fill levels were scaled so the total matches the target figure, and the 41-second timing, the Monday read time and the WTI chart are illustrative. The EIA figure (24.2M bbl, week ending Dec 11, released Dec 16) and the WTI close ($81.25, Dec 18) are real. Not financial advice.</sub>
