# Crop Disease Detection

A leaf-health scanner for the field: it finds leaves in crop /
field footage and grades each one HEALTHY / SUSPECT / DISEASED
from its own pixels — a colour + texture symptom score
(yellowing, brown/black spot coverage, lesion shape) — with a
live per-leaf board (leaf count, diseased count, worst-affected
zone) and a timestamped event log on every new diseased leaf.

## How a leaf is graded

Leaves are found by a green HSV mask (no learned model, no
ground-truth labels): the mask is cleaned, split into individual
leaves (watershed on the distance transform when leaves touch),
and each leaf is tracked across frames by its centroid. Inside
each leaf's own pixels three symptom fractions are measured:

* yellowing — pixels in the yellow hue band (chlorosis);
* spot coverage — dark **brown-hued** pixels (necrotic lesions);
* lesion count — connected dark blobs inside the leaf.

score = 0.6 * spot coverage + 0.4 * yellowing (fractions of the
leaf's area). DISEASED when score >= 0.12 or spot coverage >=
0.10; SUSPECT when score >= 0.05 or yellowing >= 0.15;
otherwise HEALTHY. A leaf's displayed grade is the majority grade
over its last 15 sightings, so one flickering frame cannot flip
it, and a confirmed grade never steps down inside one scan (a
SUSPECT / DISEASED flag is held until a farmer clears it — a
leaf turning away or fragmenting must not un-flag it).

Spots are dark **and** brown-hued (hue < 30): dark green leaf
tissue (shade, backlight, dark cultivars) shares the low
brightness but keeps a green hue, so it is not a lesion — the
first build counted any dark pixel as a spot and whole healthy
plants graded DISEASED on sight (see "Bugs found and fixed").

Honest framing: a symptom score from colour and texture, not a
laboratory diagnosis — a spot is a flag for a farmer to inspect,
never a confirmed disease.

## Demo — real footage (the delivered demo)

Free-license Pexels footage (video 3690677, search listing
"botanic-garden-dark-green-dark-green-plants-decorative-plants"):
a dense, evenly lit canopy of dark-green arrowhead-shaped
leaves with pale veins, nearly static camera. 16.8 s clip at
1906x1080, 29.97 fps; working copy 1280x720 @ 30 fps, looped to
30 s (loop point 16.8 s, logged in the event log). Downloaded
fresh for this build under the 14 Nov fresh-video rule — never
used by any earlier project. Creator not recorded — the Pexels
video page is blocked by a Cloudflare check (403 on a direct
fetch), so the clip was fetched via the download redirect.

- 900 frames, 69 leaves tracked (track segments — see Honest
  limits), final live leaves 9: **8 HEALTHY, 1 SUSPECT,
  0 DISEASED**; worst-affected zone column 2 / row 1 (mean
  symptom score 0.01); 2 events.
- The one flag: leaf #43 HEALTHY -> SUSPECT at 29.3 s (score
  0.09, spots 5%, yellow 16%) — a leaf with a pale patch, a
  flag for inspection, not a confirmed problem.
- No leaf on this clip grades DISEASED: it is a healthy canopy,
  so the DISEASED path is verified in simulation only (below),
  stated plainly.

## Simulation (internal logic check only — not the demo)

Rendered crop row, same pipeline: 900 frames, 10 leaves tracked
(exactly the 10 scripted leaves — no fragments, no extra
tracks), final **5 HEALTHY, 2 SUSPECT, 3 DISEASED**; 8 events:
the three diseased-kind leaves confirmed DISEASED at 12.1 s,
13.2 s and 13.8 s (spots 10–12%), the two suspect-kind leaves
SUSPECT at 16.5 s and 16.9 s (yellow 13%); no grade ever flipped
back. The simulation is judged through the same detection /
pixel stream — the colour-mask leaf source never sees the
simulation's ground truth.

## Honest limits

- The demo clip contains no diseased leaf: the real demo shows a
  healthy canopy with one SUSPECT flag; the DISEASED grading is
  verified in simulation only.
- Track counts are track segments, not distinct leaves: 69
  segments for ~9–10 physical leaves on the demo clip, and the
  live leaf count wanders (8–15) across the run — the touching
  canopy reads as one merged green mass and the watershed split
  re-draws its boundaries as the leaves sway, so tracks break
  and restart. The board counters are live tracks, not a census.
- Thresholds were measured on front-lit green foliage. Strong
  backlight defeats the yellow channel (sunlit yellow-green leaf
  tissue reads 12–58% "yellow" — the sunflower clip was rejected
  for exactly this), and red / purple cultivars read as
  yellowing and spots from their own colour (the red-lettuce
  clip graded 39 of 44 leaves DISEASED on cultivar colour
  alone). The scanner is built for ordinary green crops in
  normal daylight, not for backlit or coloured cultivars.
- A fixed camera is assumed: on the panning sunflower clip the
  tracker churned 345 segments in 30 s.
- Leaf tags can overlap in a dense canopy (two adjacent leaves'
  boxes share one label row); the tags carry a dark backing and
  stay readable, but the overlay is crowded where leaves touch.
- Speeds and timers are in video time; the clip is looped, so the
  SUSPECT flag at 29.3 s is in the second pass over the same
  physical leaves.

## Run it

```bash
pip install -r requirements.txt
python crop_disease_detection.py                 # file picker
python crop_disease_detection.py --source pick
python crop_disease_detection.py --source field.mp4
python crop_disease_detection.py --source 0      # webcam
python crop_disease_detection.py --simulate --max-seconds 30 --no-display
```

Press Q to quit. The video is written to `output.mp4`, the
timestamped event log to `output_events.log` and the final
counters to `output_summary.txt` next to it. `--loop` loops a
short source until `--max-seconds` is reached (tracks reset at
each loop point, logged).

## Bugs found and fixed during verification

1. **Simulation fragmentation + grade flip-back (the build's
   main bug):** diseased sim leaves split into two tracks each
   and flipped DISEASED -> HEALTHY even as their symptoms grew
   (12 tracks for 10 leaves; leaf #9 DISEASED at 10.6 s, HEALTHY
   by 16 s). Three causes, all measured with a frame-by-frame
   debug harness and mask dumps: (a) the sim's midrib was drawn
   in a blue-green hue outside the green mask, so midrib +
   spots chained into one continuous non-green stripe down the
   leaf's centre that the 9x9 closing could not bridge;
   (b) symptom spots were allowed to reach the leaf edge, so
   they cut the green mask and fell outside the measured mask;
   (c) symptoms were clipped to the leaf body eroded by only
   3 px, and the 5x5 opening erased the 3 px green strip left
   at the edge, joining the symptom blob to the background.
   Fixed with a green-hued midrib, symptom geometry kept inside
   the leaf, and the eroded-body clip at a 7 px margin (wider
   than the opening kernel). Verified: exactly 10 tracks, 3
   DISEASED / 2 SUSPECT / 5 HEALTHY, zero flip-backs.
2. **Grades could step down:** a confirmed DISEASED leaf that
   turned away or fragmented flipped back to HEALTHY. Grades
   are now monotonic inside one scan (majority vote still
   guards the first grading).
3. **Spot test false-fired on dark foliage:** the first build
   counted any dark pixel (V < 110) as a lesion, so the
   backlit sunflower clip read 75–100% "spots" and the dark
   bush clip 74–100% — every leaf DISEASED on sight. Spots
   now also require a brown hue (< 30): dark green tissue is
   healthy, not a lesion. Verified on both clips (spots 0–7%
   on healthy leaves afterwards).
4. **Backlight defeats the yellow channel (clip rejected, not
   a code change):** on the sunflower clip, sunlit leaf tissue
   still reads 12–58% yellow after the spot fix, grading
   healthy leaves SUSPECT / DISEASED. No threshold separates
   sunlit yellow-green from true chlorosis in HSV alone, so the
   clip was rejected and the limit is stated above instead of
   tuning the thresholds to one clip.
5. **Worst-zone board label overlapped the ever-SUSPECT count:**
   the long "column X / row Y (score ...)" text ran past x=700
   on the board panel. Shortened to "worst zone: 2/1 (0.01)";
   verified on the re-rendered demo frames at 5 s, 15 s, 25 s.

## Files

- `crop_disease_detection.py` — the whole system
- `README.md`, `requirements.txt`, `.gitignore`
