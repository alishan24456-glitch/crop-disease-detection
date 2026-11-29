#!/usr/bin/env python3
"""
Crop Disease Detection -- leaf-health scanner for the field
============================================================

A leaf-health scanner that finds leaves in crop / field footage and
grades each one HEALTHY / SUSPECT / DISEASED from its own pixels --
a colour + texture symptom score (yellowing, brown/black spot
coverage, lesion shape), with a live per-leaf board (leaf count,
diseased count, worst-affected zone) and a timestamped event log on
every new diseased leaf.

How a leaf is graded
---------------------
Leaves are found by a green HSV mask (no learned model, no
ground-truth labels): the mask is cleaned, split into individual
leaves (watershed on the distance transform when leaves touch), and
each leaf is tracked across frames by its centroid. Inside each
leaf's own pixels three symptom fractions are measured:

* yellowing -- pixels in the yellow hue band (chlorosis);
* spot coverage -- dark brown/black pixels (necrotic lesions);
* lesion count -- connected dark blobs inside the leaf.

score = 0.6 * spot coverage + 0.4 * yellowing (fractions of the
leaf's area). DISEASED when score >= 0.12 or spot coverage >= 0.10;
SUSPECT when score >= 0.05 or yellowing >= 0.15; otherwise HEALTHY.
A leaf's displayed grade is the majority grade over its last 15
sightings, so one flickering frame cannot flip it, and a confirmed
grade never steps down inside one scan (a SUSPECT / DISEASED flag
is held until a farmer clears it -- a leaf turning away or
fragmenting must not un-flag it). Thresholds were
measured on the demo clip and the simulation (see README).

Honest framing: a symptom score from colour and texture, not a
laboratory diagnosis -- a spot is a flag for a farmer to inspect,
never a confirmed disease.

Simulation mode (``--simulate``) renders a crop row with leaves
that develop yellow patches and brown spots over time. The leaves
are solid-colour shapes and the simulation's leaf source is the
same green-mask finder -- the grading, tracking, board and event
log are the exact same code as real mode, and the detector never
sees the simulation's ground truth. Simulation is an internal
logic check; the delivered demo is real footage (see README).

Examples
--------
    python crop_disease_detection.py                 (opens a file picker)
    python crop_disease_detection.py --source pick   (same picker, explicit)
    python crop_disease_detection.py --source field.mp4
    python crop_disease_detection.py --source 0      (webcam)
    python crop_disease_detection.py --simulate --max-seconds 30 --no-display

Press Q to quit. The video is written to ``output.mp4``, the
timestamped event log to ``output_events.log`` and the final counters
to ``output_summary.txt`` next to it.

Author: Abdul Hanan -- Computer Vision & AI Developer
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Layout (the output video is always 1280x720)
# ---------------------------------------------------------------------------
W, H = 1280, 720
TITLE_H = 46
PANEL_H = 168                     # board panel at the bottom
VIDEO_W, VIDEO_H = W, H - TITLE_H - PANEL_H
BG = (24, 26, 32)
PANEL_BG = (32, 35, 46)
WHITE = (255, 255, 255)
GREY = (160, 166, 178)
GREEN = (90, 200, 90)
YELLOW = (60, 200, 240)
ORANGE = (60, 140, 255)
RED = (60, 60, 235)
CYAN = (230, 200, 60)

# ---------------------------------------------------------------------------
# Tuning (thresholds measured on the demo clip + simulation, see README)
# ---------------------------------------------------------------------------
DET_W, DET_H = 1280, 720          # leaf finding runs on this frame size
FIND_EVERY = 3                    # re-find leaves every 3rd frame (10 fps)
MIN_LEAF_AREA = 600               # px in the 1280x720 frame
GREEN_LO = np.array([30, 55, 40])
GREEN_HI = np.array([90, 255, 255])
YELLOW_LO = np.array([18, 70, 60])
YELLOW_HI = np.array([34, 255, 255])
SPOT_V_MAX = 110                  # dark pixels: V below this, S above 40
SPOT_S_MIN = 40
SPOT_H_MAX = 30                   # ... and a brown hue: dark GREEN leaf
                                  # tissue (hue ~50-70) is healthy, not a
                                  # lesion -- the first build counted any
                                  # dark pixel as a spot, so backlit and
                                  # dark-green real leaves read 75-100%
                                  # "spots" and graded DISEASED on sight
DISEASED_SCORE = 0.12
DISEASED_SPOTS = 0.10
SUSPECT_SCORE = 0.05
SUSPECT_YELLOW = 0.15
GRADE_VOTES = 15                  # majority vote window (sightings)
MATCH_GATE = 50                   # px: centroid match gate for the tracker
TRACK_HOLD = 1.0                  # s: keep a leaf through missed rounds
GRID_X, GRID_Y = 3, 2


def grade_from(score, spot_frac, yellow_frac):
    """Return 'DISEASED' / 'SUSPECT' / 'HEALTHY' for one sighting."""
    if score >= DISEASED_SCORE or spot_frac >= DISEASED_SPOTS:
        return "DISEASED"
    if score >= SUSPECT_SCORE or yellow_frac >= SUSPECT_YELLOW:
        return "SUSPECT"
    return "HEALTHY"


def find_leaves(frame):
    """Green-mask leaf finder. Returns [(x, y, w, h, mask, cx, cy)].

    mask is a bool array the size of the frame, True on this leaf's
    pixels. Leaves that touch are split by watershed on the distance
    transform; a lone leaf keeps its contour mask as-is.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, GREEN_LO, GREEN_HI)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, kernel)
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(
                                  cv2.MORPH_ELLIPSE, (9, 9)))
    contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    leaves = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_LEAF_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        # A contour much bigger than one leaf is a clump of touching
        # leaves: split it on distance-transform peaks.
        if area > 12000:
            piece = np.zeros(frame.shape[:2], dtype=np.uint8)
            cv2.drawContours(piece, [c], -1, 255, -1)
            dist = cv2.distanceTransform(piece, cv2.DIST_L2, 5)
            _, peaks = cv2.threshold(dist, 0.5 * dist.max(), 255,
                                     cv2.THRESH_BINARY)
            peaks = peaks.astype(np.uint8)
            n, markers = cv2.connectedComponents(peaks)
            if n > 2:  # more than background + one peak
                markers = markers + 1
                markers[piece == 0] = 0
                # watershed needs a 3-channel image.
                ws = cv2.watershed(frame, markers)
                for label in range(2, n + 1):
                    m = (ws == label)
                    if int(m.sum()) < MIN_LEAF_AREA:
                        continue
                    ys, xs = np.nonzero(m)
                    leaves.append((int(xs.min()), int(ys.min()),
                                   int(xs.max() - xs.min()),
                                   int(ys.max() - ys.min()), m,
                                   float(xs.mean()), float(ys.mean())))
                continue
        m8 = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.drawContours(m8, [c], -1, 1, -1)
        m = m8.astype(bool)
        ys, xs = np.nonzero(m)
        leaves.append((x, y, w, h, m, float(xs.mean()), float(ys.mean())))
    return leaves


def leaf_symptoms(frame_hsv, mask):
    """Symptom fractions inside one leaf mask.

    Returns (score, spot_frac, yellow_frac, lesion_count).
    """
    px = int(mask.sum())
    if px == 0:
        return 0.0, 0.0, 0.0, 0
    h = frame_hsv[:, :, 0]
    s = frame_hsv[:, :, 1]
    v = frame_hsv[:, :, 2]
    yellow = mask & (h >= YELLOW_LO[0]) & (h <= YELLOW_HI[0]) & \
        (s >= YELLOW_LO[1]) & (v >= YELLOW_LO[2])
    # Spots are necrotic lesions: dark AND brown-hued. Dark green
    # leaf tissue (shade, backlight, dark cultivars) shares the
    # low V but keeps a green hue, so it is not a spot.
    spots = mask & (v < SPOT_V_MAX) & (s > SPOT_S_MIN) & \
        (h < SPOT_H_MAX)
    yellow_frac = float(yellow.sum()) / px
    spot_frac = float(spots.sum()) / px
    n, _ = cv2.connectedComponents(spots.astype(np.uint8))
    lesion_count = max(0, n - 1)
    score = 0.6 * spot_frac + 0.4 * yellow_frac
    return score, spot_frac, yellow_frac, lesion_count


# ---------------------------------------------------------------------------
# Simulation renderer -- a crop row; leaves develop symptoms over time.
# ---------------------------------------------------------------------------
class CropRowSim:
    """Renders a crop row; some leaves yellow and spot over time."""

    def __init__(self, w, h, fps=30):
        self.w, self.h = w, h
        self.fps = fps
        self.rng = random.Random(20261129)
        self.frame_idx = 0
        # (x, y, angle, length, width, script)
        # script: (kind, start_t) -- healthy | suspect | diseased
        # Leaves are spaced so none touch: a symptom patch that
        # reaches a leaf's edge would split its green mask and the
        # leaf would be measured as fragments (the first build had
        # two leaves 170 px apart and they merged, then flipped
        # grades as their spots grew).
        self.leaves = []
        xs = [110, 330, 550, 770, 990, 1170, 200, 660, 1080, 440]
        ys = [150, 130, 160, 135, 155, 150, 340, 350, 330, 345]
        kinds = ["healthy", "diseased", "healthy", "suspect", "healthy",
                 "diseased", "healthy", "suspect", "healthy", "diseased"]
        for x, y, kind in zip(xs, ys, kinds):
            ln = self.rng.uniform(120, 170)
            wd = self.rng.uniform(55, 80)
            # Fixed symptom geometry per leaf (precomputed so the
            # patches and spots sit still while they grow -- random
            # positions per frame made the score flicker). Spot
            # centres are spread along the leaf and kept inside it
            # (the eroded-body clip in _leaf is the guard -- no
            # symptom pixel can touch the leaf edge), and the
            # midrib is drawn in a green hue: the first build let
            # spots sit at opposite edges at the same length AND
            # drew the midrib in a non-green hue, so midrib +
            # spots chained into one continuous non-green stripe
            # down the leaf's centre that the 9x9 closing could
            # not bridge -- the green mask split into two fragments
            # (extra tracks) and symptom pixels fell outside the
            # measured mask, so the grade flipped back even as the
            # rendered symptoms grew.
            self.leaves.append({
                "x": x, "y": y,
                "angle": self.rng.uniform(-25, 25),
                "length": ln,
                "width": wd,
                "kind": kind,
                "start": {"suspect": 8.0, "diseased": 5.0}.get(kind, 99.0),
                "patch_dx": self.rng.uniform(-8, 8),
                "patch_dy": self.rng.uniform(-5, 5),
                "spot_offsets": [
                    (self.rng.uniform(-ln / 4, ln / 4),
                     self.rng.uniform(-wd / 4, wd / 4))
                    for _ in range(12)],
            })

    def _soil(self, img):
        # Brown soil -- deliberately OUTSIDE the green leaf mask (its
        # hue is ~13, the mask starts at 30). The first build used a
        # greenish soil (hue ~71) and the whole frame read as one leaf.
        img[:] = (40, 70, 110)                      # soil brown
        for _ in range(40):                          # soil speckles
            x = self.rng.randint(0, self.w)
            y = self.rng.randint(0, self.h)
            cv2.circle(img, (x, y), 2, (30, 55, 90), -1)
        for x in (0, 430, 860):                     # crop rows
            cv2.rectangle(img, (x, 0), (x + 8, self.h), (35, 60, 95), -1)

    def _leaf(self, img, leaf, t):
        cx, cy = leaf["x"], leaf["y"]
        ln, wd = leaf["length"], leaf["width"]
        ang = math.radians(leaf["angle"])
        # Leaf body: rotated ellipse + pointed tip, mid green.
        body = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.ellipse(body, (cx, cy), (int(ln / 2), int(wd / 2)), -leaf["angle"],
                    0, 360, 255, -1)
        tip_x = int(cx + math.cos(ang) * ln / 2)
        tip_y = int(cy + math.sin(ang) * ln / 2)
        base_x = int(cx + math.cos(ang) * ln / 2 * 0.75)
        base_y = int(cy + math.sin(ang) * ln / 2 * 0.75)
        perp = ang + math.pi / 2
        p1 = (int(base_x + math.cos(perp) * wd * 0.45),
              int(base_y + math.sin(perp) * wd * 0.45))
        p2 = (int(base_x - math.cos(perp) * wd * 0.45),
              int(base_y - math.sin(perp) * wd * 0.45))
        cv2.fillPoly(body, [np.array([(tip_x, tip_y), p1, p2])], 255)
        green = (60, 170, 70)
        img[body > 0] = green
        # Midrib. Colour is a darker GREEN (hue ~54, inside the
        # leaf mask): the first build used a blue-green (hue ~176)
        # that fell outside the green mask, so the 2 px midrib plus
        # the symptom spots chained into one continuous non-green
        # stripe down the leaf's centre and the 9x9 closing could
        # not bridge it -- the leaf split into two tracks.
        cv2.line(img, (int(cx - math.cos(ang) * ln / 2),
                       int(cy - math.sin(ang) * ln / 2)),
                 (tip_x, tip_y), (50, 150, 70), 2)
        # Symptoms grow after the leaf's start time.
        if t >= leaf["start"]:
            prog = min(1.0, (t - leaf["start"]) / 12.0)
            # Interior-safe region: the leaf body eroded by 7 px,
            # so no symptom pixel can come closer than 7 px to the
            # leaf's edge -- the green strip left at the edge must
            # stay wider than the 5x5 opening kernel, or the opening
            # erases it and the symptom blob joins the background,
            # cutting the leaf in two (the first build eroded by
            # only 3 px and the leaf split exactly this way).
            inner = cv2.erode(
                body,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            if leaf["kind"] == "suspect":
                # Yellowing: a yellow patch over part of the leaf.
                # Capped at ~20% of the leaf so a suspect leaf stays
                # SUSPECT (score 0.4 * 0.20 = 0.08 < 0.12); the first
                # build grew it to 32% and the leaf crossed into
                # DISEASED on yellowing alone.
                patch = np.zeros((self.h, self.w), dtype=np.uint8)
                px = int(cx + leaf["patch_dx"])
                py = int(cy + leaf["patch_dy"])
                cv2.ellipse(patch, (px, py),
                            (int(ln * 0.18 * prog + 4),
                             int(wd * 0.22 * prog + 4)),
                            -leaf["angle"], 0, 360, 255, -1)
                patch &= inner
                img[patch > 0] = (30, 210, 220)
            else:
                # Diseased: brown/black spots, growing in number/size,
                # plus a small interior yellow patch (both symptoms
                # measured, both inside the leaf's filled contour --
                # the first build's yellow RIM sat outside the green
                # mask and was never measured at all). Spot radius is
                # capped so a spot cannot reach the leaf edge.
                n_spots = int(3 + 9 * prog)
                for (ox, oy) in leaf["spot_offsets"][:n_spots]:
                    sx = int(cx + ox * math.cos(ang) - oy * math.sin(ang))
                    sy = int(cy + ox * math.sin(ang) + oy * math.cos(ang))
                    if 0 <= sx < self.w and 0 <= sy < self.h \
                            and body[sy, sx]:
                        r = int(3 + 7 * prog)
                        spot = np.zeros((self.h, self.w), dtype=np.uint8)
                        cv2.circle(spot, (sx, sy), r, 255, -1)
                        spot &= inner
                        img[spot > 0] = (30, 60, 90)
                patch = np.zeros((self.h, self.w), dtype=np.uint8)
                px = int(cx + leaf["patch_dx"])
                py = int(cy + leaf["patch_dy"])
                cv2.ellipse(patch, (px, py),
                            (int(ln * 0.10 * prog + 3),
                             int(wd * 0.12 * prog + 3)),
                            -leaf["angle"], 0, 360, 255, -1)
                patch &= inner
                img[patch > 0] = (30, 210, 220)

    def frame(self):
        idx = self.frame_idx
        self.frame_idx += 1
        t = idx / self.fps
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self._soil(img)
        for leaf in self.leaves:
            self._leaf(img, leaf, t)
        cv2.putText(img, "CROP ROW  --  leaf health scan",
                    (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (235, 235, 235), 2)
        return img


# ---------------------------------------------------------------------------
# Leaf analyser -- shared by both modes (works on rendered pixels only)
# ---------------------------------------------------------------------------
class LeafAnalyser:
    """Centroid leaf tracker + symptom grading + zone board + events."""

    def __init__(self, h, w):
        self.h, self.w = h, w
        self.frames = 0
        self.next_id = 1
        self.tracks = {}          # id -> track dict
        self.leaves_seen = 0
        self.diseased_ever = 0
        self.suspect_ever = 0
        self.events = []
        self.last = None

    def _log(self, t, text):
        self.events.append((t, text))

    def _zone(self, cx, cy):
        zx = min(GRID_X - 1, int(cx / (self.w / GRID_X)))
        zy = min(GRID_Y - 1, int(cy / (self.h / GRID_Y)))
        return zx, zy

    def _match(self, leaves, t):
        """Greedy nearest-centroid matching of found leaves to tracks."""
        used = set()
        for tr in self.tracks.values():
            best, best_d = None, MATCH_GATE
            for i, (_x, _y, _w, _h, _m, cx, cy) in enumerate(leaves):
                if i in used:
                    continue
                d = math.hypot(cx - tr["cx"], cy - tr["cy"])
                if d < best_d:
                    best, best_d = i, d
            if best is not None:
                used.add(best)
                _x, _y, _w, _h, _m, cx, cy = leaves[best]
                tr.update(cx=cx, cy=cy, box=(_x, _y, _w, _h),
                          mask=_m, last_seen=t)
        for i, (x, y, w, h, m, cx, cy) in enumerate(leaves):
            if i in used:
                continue
            tid = self.next_id
            self.next_id += 1
            self.leaves_seen += 1
            self.tracks[tid] = {
                "id": tid, "cx": cx, "cy": cy, "box": (x, y, w, h),
                "mask": m, "last_seen": t, "votes": [],
                "grade": "MEASURING", "score": 0.0, "spot_frac": 0.0,
                "yellow_frac": 0.0, "lesions": 0,
                "sightings": 0,
            }

    def analyse(self, work_frame, leaves, t, dt=1.0 / 30.0):
        """work_frame: fitted BGR frame (h, w); leaves from find_leaves."""
        self.frames += 1
        self._match(leaves, t)
        hsv = cv2.cvtColor(work_frame, cv2.COLOR_BGR2HSV)
        dead = []
        for tid, tr in self.tracks.items():
            if t - tr["last_seen"] > TRACK_HOLD:
                dead.append(tid)
                continue
            if tr["mask"] is None:
                continue
            score, spot_frac, yellow_frac, lesions = leaf_symptoms(
                hsv, tr["mask"])
            tr["sightings"] += 1
            tr["score"] = score
            tr["spot_frac"] = spot_frac
            tr["yellow_frac"] = yellow_frac
            tr["lesions"] = lesions
            tr["votes"].append(grade_from(score, spot_frac, yellow_frac))
            tr["votes"] = tr["votes"][-GRADE_VOTES:]
            # Majority grade over the vote window.
            counts = {"HEALTHY": 0, "SUSPECT": 0, "DISEASED": 0}
            for v in tr["votes"]:
                counts[v] += 1
            new_grade = max(counts, key=counts.get)
            # Grades never step down inside one scan: a leaf that
            # has been confirmed SUSPECT / DISEASED keeps that flag
            # even if a later sighting measures weaker (a leaf
            # fragmenting or turning away must not un-flag it -- the
            # first build flipped DISEASED leaves back to HEALTHY
            # when their spots breached the leaf edge and fell
            # outside the measured mask). A flag is for a farmer to
            # inspect, never a diagnosis, so holding it is the safe
            # side; a new track starts ungraded and earns its grade
            # from its own votes.
            rank = {"MEASURING": 0, "HEALTHY": 1, "SUSPECT": 2,
                    "DISEASED": 3}
            if rank[new_grade] < rank[tr["grade"]]:
                new_grade = tr["grade"]
            if new_grade != tr["grade"]:
                prev = tr["grade"]
                tr["grade"] = new_grade
                if new_grade in ("SUSPECT", "DISEASED"):
                    how = (f"first grading {new_grade}"
                           if prev == "MEASURING" else
                           f"{prev} -> {new_grade}")
                    self._log(t, f"leaf #{tid} {how} "
                                 f"(score {score:.2f}, spots "
                                 f"{spot_frac * 100:.0f}%, yellow "
                                 f"{yellow_frac * 100:.0f}%)")
                if new_grade == "DISEASED":
                    self.diseased_ever += 1
                elif new_grade == "SUSPECT":
                    self.suspect_ever += 1
        for tid in dead:
            self.tracks.pop(tid)
        # Board counters from live tracks.
        healthy = sum(1 for tr in self.tracks.values()
                      if tr["grade"] == "HEALTHY")
        suspect = sum(1 for tr in self.tracks.values()
                      if tr["grade"] == "SUSPECT")
        diseased = sum(1 for tr in self.tracks.values()
                       if tr["grade"] == "DISEASED")
        measuring = sum(1 for tr in self.tracks.values()
                        if tr["grade"] == "MEASURING")
        # Worst zone: highest mean symptom score among zones with leaves.
        zone_scores = {}
        zone_counts = {}
        for tr in self.tracks.values():
            z = self._zone(tr["cx"], tr["cy"])
            zone_scores[z] = zone_scores.get(z, 0.0) + tr["score"]
            zone_counts[z] = zone_counts.get(z, 0) + 1
        worst_zone, worst_score = None, 0.0
        for z, total in zone_scores.items():
            mean = total / zone_counts[z]
            if mean > worst_score:
                worst_zone, worst_score = z, mean
        self.last = {"tracks": dict(self.tracks),
                     "healthy": healthy, "suspect": suspect,
                     "diseased": diseased, "measuring": measuring,
                     "worst_zone": worst_zone,
                     "worst_score": worst_score,
                     "zone_counts": zone_counts,
                     "zone_scores": {z: zone_scores[z] / zone_counts[z]
                                     for z in zone_scores},
                     "t": t}
        return self.last

    def summary(self):
        lines = [
            "CROP DISEASE DETECTION -- RUN SUMMARY",
            f"frames processed: {self.frames}",
            f"leaves tracked (ever): {self.leaves_seen}",
            f"leaves ever graded DISEASED: {self.diseased_ever}",
            f"leaves ever graded SUSPECT: {self.suspect_ever}",
            f"final live leaves: {len(self.tracks)}",
        ]
        for grade in ("HEALTHY", "SUSPECT", "DISEASED", "MEASURING"):
            n = sum(1 for tr in self.tracks.values()
                    if tr["grade"] == grade)
            lines.append(f"  {grade}: {n}")
        if self.last and self.last["worst_zone"] is not None:
            zx, zy = self.last["worst_zone"]
            lines.append(f"worst-affected zone: column {zx + 1} / row "
                         f"{zy + 1} (mean symptom score "
                         f"{self.last['worst_score']:.2f})")
        lines.append(f"events logged: {len(self.events)}")
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Rendering + sources + main
# ---------------------------------------------------------------------------
GRADE_COL = {"HEALTHY": GREEN, "SUSPECT": YELLOW, "DISEASED": RED,
             "MEASURING": GREY}


def draw_canvas(video_frame, res, analyser, elapsed, mode_label):
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:] = BG
    cv2.rectangle(canvas, (0, 0), (W, TITLE_H), PANEL_BG, -1)
    cv2.putText(canvas, "CROP DISEASE DETECTION  --  leaf-health scan",
                (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)
    cv2.putText(canvas, mode_label, (W - 260, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREY, 2)

    vh, vw = video_frame.shape[:2]
    scale = min(VIDEO_W / vw, VIDEO_H / vh)
    nw, nh = int(vw * scale), int(vh * scale)
    resized = cv2.resize(video_frame, (nw, nh))
    ox = (VIDEO_W - nw) // 2
    oy = TITLE_H + (VIDEO_H - nh) // 2
    view = resized.copy()

    # Zone grid (3x2) with per-zone mean symptom score.
    zw, zh = nw / GRID_X, nh / GRID_Y
    for zy in range(GRID_Y):
        for zx in range(GRID_X):
            x0 = int(zx * zw)
            y0 = int(zy * zh)
            x1 = int((zx + 1) * zw)
            y1 = int((zy + 1) * zh)
            cv2.rectangle(view, (x0, y0), (x1, y1), GREY, 1)
            z = (zx, zy)
            if z in res["zone_scores"]:
                s = res["zone_scores"][z]
                col = RED if s >= DISEASED_SCORE else (
                    YELLOW if s >= SUSPECT_SCORE else GREEN)
                cv2.putText(view, f"{s:.2f}", (x0 + 8, y0 + 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
                cv2.putText(view, f"{res['zone_counts'][z]} leaves",
                            (x0 + 8, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREY, 1)

    # Leaf boxes + grade tags (largest 14, to keep the overlay readable).
    sx, sy = nw / vw, nh / vh
    tracks = sorted(res["tracks"].values(),
                    key=lambda tr: tr["box"][2] * tr["box"][3],
                    reverse=True)[:14]
    for tr in tracks:
        x, y, w, h = tr["box"]
        col = GRADE_COL[tr["grade"]]
        cv2.rectangle(view, (int(x * sx), int(y * sy)),
                      (int((x + w) * sx), int((y + h) * sy)), col, 2)
        tag = (f"#{tr['id']} {tr['grade']} {tr['score']:.2f}"
               if tr["grade"] != "MEASURING" else f"#{tr['id']} ...")
        lx = max(0, min(int(x * sx), nw - 260))
        ly = max(24, int(y * sy) - 8)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.6, 2)
        cv2.rectangle(view, (lx - 3, ly - th - 3), (lx + tw + 3, ly + 4),
                      (10, 10, 14), -1)
        cv2.putText(view, tag, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    canvas[oy:oy + nh, ox:ox + nw] = view

    # Board panel.
    py = TITLE_H + VIDEO_H
    cv2.rectangle(canvas, (0, py), (W, H), PANEL_BG, -1)
    alert_col = RED if res["diseased"] > 0 else (
        YELLOW if res["suspect"] > 0 else GREEN)
    cv2.rectangle(canvas, (0, py), (W, py + 6), alert_col, -1)
    cv2.putText(canvas,
                f"leaves: {len(res['tracks'])}",
                (16, py + 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2)
    cv2.putText(canvas, f"HEALTHY {res['healthy']}",
                (16, py + 96), cv2.FONT_HERSHEY_SIMPLEX, 0.75, GREEN, 2)
    cv2.putText(canvas, f"SUSPECT {res['suspect']}",
                (16, py + 132), cv2.FONT_HERSHEY_SIMPLEX, 0.75, YELLOW, 2)
    cv2.putText(canvas, f"DISEASED {res['diseased']}",
                (330, py + 96), cv2.FONT_HERSHEY_SIMPLEX, 0.75, RED, 2)
    wz = res["worst_zone"]
    # Short form: the long "column X / row Y (score ...)" ran past
    # x=700 and printed over the ever-SUSPECT count (seen on the
    # first real demo frames).
    wz_text = (f"worst zone: {wz[0] + 1}/{wz[1] + 1} "
               f"({res['worst_score']:.2f})" if wz is not None
               else "worst zone: --")
    cv2.putText(canvas, wz_text, (330, py + 132),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)
    cv2.putText(canvas, f"ever DISEASED: {analyser.diseased_ever}",
                (700, py + 96), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)
    cv2.putText(canvas, f"ever SUSPECT: {analyser.suspect_ever}",
                (700, py + 132), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)
    cv2.putText(canvas, f"t = {elapsed:.1f} s",
                (1050, py + 96), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)
    cv2.putText(canvas,
                "a spot is a flag for a farmer to inspect, never a diagnosis",
                (16, py + 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREY, 1)
    return canvas


def pick_file():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Choose a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"),
                       ("All files", "*.*")])
        root.destroy()
        return path
    except Exception:
        return ""


def open_source(source):
    if source == "pick":
        path = pick_file()
        if not path:
            print("No file chosen.")
            sys.exit(0)
        source = path
    cap = cv2.VideoCapture(source if not source.isdigit() else int(source))
    if not cap.isOpened():
        print(f"Could not open source: {source}")
        sys.exit(1)
    return cap


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--source", default="pick",
                    help="video file, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true",
                    help="rendered crop row instead of a camera/video")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true",
                    help="loop a short source until --max-seconds is reached")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    args = ap.parse_args()

    fps = 30
    sim = CropRowSim(VIDEO_W, VIDEO_H, fps) if args.simulate else None
    cap = None if args.simulate else open_source(args.source)
    src_fps = cap.get(cv2.CAP_PROP_FPS) if cap is not None else fps
    if not src_fps or src_fps <= 0:
        src_fps = fps
    step = max(1, round(src_fps / fps))  # sample the source at ~30 fps
    analyser = None  # created once the fitted frame size is known

    out_path = os.path.abspath(args.out)
    base, _ = os.path.splitext(out_path)
    events_path = base + "_events.log"
    summary_path = base + "_summary.txt"
    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    mode_label = "SIMULATION (logic check)" if args.simulate else "REAL MODE"

    n_out = 0
    max_frames = int(args.max_seconds * fps)
    src_idx = 0
    last_leaves = []
    while n_out < max_frames:
        if args.simulate:
            raw = sim.frame()
            t = n_out / fps
            leaves = find_leaves(raw)
        else:
            ok, frame = cap.read()
            src_idx += 1
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                    src_idx = 1
                    if analyser is not None:
                        analyser.tracks.clear()
                        analyser._log(n_out / fps,
                                      "source looped -- tracks reset")
                if not ok:
                    break
            if (src_idx - 1) % step != 0:
                continue
            t = n_out / fps
            det_frame = cv2.resize(frame, (DET_W, DET_H))
            if n_out % FIND_EVERY == 0:
                last_leaves = find_leaves(det_frame)
            leaves = last_leaves
            raw = frame
        vh, vw = raw.shape[:2]
        scale = min(VIDEO_W / vw, VIDEO_H / vh)
        work = cv2.resize(raw, (int(vw * scale), int(vh * scale)))
        if analyser is None:
            analyser = LeafAnalyser(*work.shape[:2])
        if not args.simulate:
            wh, ww = work.shape[:2]
            sx, sy = ww / DET_W, wh / DET_H
            leaves = [(x * sx, y * sy, w * sx, h * sy,
                       cv2.resize(m.astype(np.uint8), (ww, wh),
                                  interpolation=cv2.INTER_NEAREST
                                  ).astype(bool), cx * sx, cy * sy)
                      for (x, y, w, h, m, cx, cy) in leaves]
        res = analyser.analyse(work, leaves, t)
        canvas = draw_canvas(work, res, analyser, t, mode_label)
        writer.write(canvas)
        n_out += 1
        if not args.no_display:
            try:
                cv2.imshow("Crop Disease Detection", canvas)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
            except cv2.error:
                pass

    writer.release()
    if cap is not None:
        cap.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass

    with open(events_path, "w") as f:
        for t, text in analyser.events:
            f.write(f"{t:6.1f}s  {text}\n")
    with open(summary_path, "w") as f:
        f.write(analyser.summary())
    print(analyser.summary())
    print(f"video:   {out_path}")
    print(f"events:  {events_path}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
