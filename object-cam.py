"""
Object Cam
----------
Hold an object up to your webcam (the whole screen is the scan area):
  * if it recognises it -> shows the name + a short description
  * if it doesn't       -> a name bar pops up so you can teach it
                           (the bar is hidden the rest of the time)

Keys (normal):  q quit | r recalibrate (do it with no object in view) | n name / correct the object
Keys (typing):  Enter confirm | Esc skip | Backspace delete

Install:  pip install opencv-python torch torchvision requests numpy
"""

import pickle
import textwrap
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import requests
import torch
from torchvision import models

# ----------------------------- settings -----------------------------
CAMERA_INDEX = 0
KNOWN_CONF = 0.30         # min confidence to trust a built-in (ImageNet) label. Lower = guesses more
TAUGHT_SIM = 0.85         # min cosine similarity to match something you taught
PRESENCE_FRACTION = 0.04  # how much of the screen must change to count as "an object is here"
UNKNOWN_SECONDS = 1.5     # how long it must stay unsure before the name bar shows
CLASSIFY_EVERY = 0.25     # seconds between classifications
SAVE_FILE = Path("taught_objects.pkl")
MODEL_TAG = "mnv3-v1-2view"   # taught objects are only valid for the model that made them

# ------------------------------- model -------------------------------
# V1 weights give much better-calibrated confidences than the newer V2 weights
# (V2 was trained with label smoothing, so its top score rarely gets high).
weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
net = models.mobilenet_v3_large(weights=weights).eval()
CATEGORIES = weights.meta["categories"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _prep(view):
    rgb = cv2.cvtColor(cv2.resize(view, (224, 224)), cv2.COLOR_BGR2RGB)
    return ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


@torch.no_grad()
def analyse(frame):
    """Look at the whole screen AND its centre square; return (probabilities, embedding)."""
    h, w = frame.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    views = [frame, frame[y0:y0 + s, x0:x0 + s]]
    x = torch.from_numpy(np.stack([_prep(v) for v in views]))
    feats = net.avgpool(net.features(x)).flatten(1)
    probs = torch.softmax(net.classifier(feats), dim=1).numpy()
    best = probs[probs.max(axis=1).argmax()]        # use whichever view is more confident
    embs = feats.numpy()
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)
    emb = embs.mean(axis=0)
    return best, emb / (np.linalg.norm(emb) + 1e-9)


# --------------------------- things you taught ---------------------------
def load_taught():
    if SAVE_FILE.exists():
        data = pickle.loads(SAVE_FILE.read_bytes())
        if isinstance(data, dict) and data.get("tag") == MODEL_TAG:
            return data["objects"]
        SAVE_FILE.replace(SAVE_FILE.with_suffix(".old"))   # made by an older version; can't be reused
    return []


taught = load_taught()


def teach(name, desc, embs):
    for t in taught:
        if t["name"].lower() == name.lower():
            t["embs"] = np.vstack([t["embs"], embs])[-60:]
            if desc:
                t["desc"] = desc
            break
    else:
        taught.append({"name": name, "desc": desc, "embs": embs})
    SAVE_FILE.write_bytes(pickle.dumps({"tag": MODEL_TAG, "objects": taught}))


def match_taught(emb):
    best, best_sim = None, 0.0
    for t in taught:
        sim = float((t["embs"] @ emb).max())
        if sim > best_sim:
            best, best_sim = t, sim
    return best, best_sim


# ------------------------ descriptions (Wikipedia) ------------------------
desc_cache = {}


def lookup_description(label):
    if label in desc_cache:
        return
    desc_cache[label] = "Looking up description..."

    def work():
        text = "No description found."
        try:
            term = label.split(",")[0].strip().replace(" ", "_")
            url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + requests.utils.quote(term)
            r = requests.get(url, headers={"User-Agent": "ObjectCam/1.0"}, timeout=6)
            if r.ok:
                j = r.json()
                if j.get("type") == "standard" and j.get("extract"):
                    text = ". ".join(j["extract"].split(". ")[:2]).strip()
                    if not text.endswith("."):
                        text += "."
        except requests.RequestException:
            text = "Offline - couldn't look up a description."
        desc_cache[label] = text

    threading.Thread(target=work, daemon=True).start()


# ------------------------------ decision ------------------------------
def decide(probs, emb):
    t, sim = match_taught(emb)
    if t is not None and sim >= TAUGHT_SIM:
        return {"kind": "taught", "name": t["name"], "desc": t["desc"], "score": sim}
    idx = int(probs.argmax())
    if probs[idx] >= KNOWN_CONF:
        label = CATEGORIES[idx]
        lookup_description(label)
        return {"kind": "builtin", "name": label, "desc": None, "score": float(probs[idx])}
    return {"kind": "unknown"}


# ------------------------- "is something there?" -------------------------
def bg_view(frame):
    g = cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (9, 9), 0).astype(np.float32)
    return g - g.mean()  # mean-centred so auto-exposure changes matter less


def differs(frame, bg):
    return (np.abs(bg_view(frame) - bg) > 25).mean() > PRESENCE_FRACTION


# -------------------------------- drawing --------------------------------
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, YELLOW, ORANGE, GREY = (80, 220, 80), (0, 220, 255), (0, 165, 255), (170, 170, 170)


def panel(frame, title, body, color):
    h, w = frame.shape[:2]
    lines = textwrap.wrap(body, max(20, (w - 40) // 11))[:4] if body else []
    ph = 50 + 24 * len(lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - ph), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, title, (20, h - ph + 34), FONT, 0.9, color, 2, cv2.LINE_AA)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (20, h - ph + 62 + 24 * i), FONT, 0.6, (230, 230, 230), 1, cv2.LINE_AA)


def name_bar(frame, prompt, hint, text):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 125), (w, h), (20, 20, 20), -1)
    cv2.putText(frame, prompt, (20, h - 97), FONT, 0.7, ORANGE, 2, cv2.LINE_AA)
    cv2.putText(frame, hint, (20, h - 77), FONT, 0.5, GREY, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (20, h - 62), (w - 20, h - 18), (255, 255, 255), -1)
    cursor = "|" if int(time.time() * 2) % 2 == 0 else ""
    shown = text[-max(5, (w - 70) // 17):]
    cv2.putText(frame, shown + cursor, (30, h - 30), FONT, 0.8, (0, 0, 0), 2, cv2.LINE_AA)


# --------------------------------- main ---------------------------------
class Scan:
    """State for the object currently in view."""

    def __init__(self):
        self.probs = self.emb = None
        self.n = 0
        self.recent = deque(maxlen=6)
        self.result = None
        self.unknown_since = None


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera.")

    mode = "calibrating"          # calibrating / idle / scanning / naming / describing
    calib, bg = [], None
    present, present_votes, absent_votes = False, 0, 0
    scan = Scan()
    skipped = False               # user pressed Esc on the name bar for this object
    typed = pending_name = ""
    last_run = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        snap = frame.copy()       # clean copy (no overlays) for analysis
        now = time.time()
        typing = mode in ("naming", "describing")

        if mode == "calibrating":
            calib.append(bg_view(snap))
            if len(calib) >= 20:
                bg, mode = np.mean(calib, axis=0), "idle"

        elif not typing:
            changed = differs(snap, bg)
            present_votes = present_votes + 1 if changed else 0
            absent_votes = 0 if changed else absent_votes + 1

            if not present and present_votes >= 4:           # something arrived
                present, scan, skipped, mode = True, Scan(), False, "scanning"
            elif present and absent_votes >= 8:              # it left
                present, scan, skipped, mode = False, Scan(), False, "idle"

            if present and not skipped and now - last_run >= CLASSIFY_EVERY:
                last_run = now
                probs, emb = analyse(snap)
                a = 0.5  # smooth over time so the label doesn't flicker
                scan.probs = probs if scan.probs is None else a * probs + (1 - a) * scan.probs
                scan.emb = emb if scan.emb is None else a * emb + (1 - a) * scan.emb
                scan.recent.append(emb)
                scan.n += 1
                if scan.n >= 3:
                    e = scan.emb / (np.linalg.norm(scan.emb) + 1e-9)
                    scan.result = decide(scan.probs, e)
                    if scan.result["kind"] == "unknown":
                        scan.unknown_since = scan.unknown_since or now
                        if now - scan.unknown_since >= UNKNOWN_SECONDS:
                            mode, typed = "naming", ""       # <- name bar appears
                    else:
                        scan.unknown_since = None

        # ------------------------------ draw ------------------------------
        r = scan.result
        if mode == "calibrating":
            box = YELLOW
        elif present and r and r["kind"] != "unknown":
            box = GREEN
        elif present:
            box = ORANGE
        else:
            box = (255, 255, 255)
        cv2.rectangle(frame, (3, 3), (w - 4, h - 4), box, 3)

        if mode == "calibrating":
            panel(frame, "Calibrating...", "Keep objects out of view for a moment.", YELLOW)
        elif mode == "naming":
            name_bar(frame, "I don't know this one - what is it?", "Enter = confirm   Esc = skip", typed)
        elif mode == "describing":
            name_bar(frame, f'Describe "{pending_name}" (optional)', "Enter = confirm / skip   Esc = skip", typed)
        elif mode == "scanning":
            if skipped:
                panel(frame, "Not named", "Take the object away to reset, or press n to name it.", GREY)
            elif r is None:
                panel(frame, "Looking...", "", YELLOW)
            elif r["kind"] == "unknown":
                top = int(scan.probs.argmax())
                panel(frame, "Not sure...",
                      f"Best guess: {CATEGORIES[top]} ({scan.probs[top]:.0%}). Hold it still for a moment.", ORANGE)
            elif r["kind"] == "taught":
                panel(frame, f'{r["name"]}  (taught by you)', r["desc"] or "No description saved.", GREEN)
            else:
                panel(frame, f'{r["name"]}  {r["score"]:.0%}',
                      desc_cache.get(r["name"], "Looking up description..."), GREEN)
        else:
            cv2.putText(frame, "Hold an object up to the camera", (20, 60), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        if not typing:
            cv2.putText(frame, "q quit | r recalibrate | n name this", (10, 20), FONT, 0.45, GREY, 1, cv2.LINE_AA)
            if present and scan.probs is not None:           # live top-3 guesses (handy for tuning)
                for i, c in enumerate(np.argsort(scan.probs)[-3:][::-1]):
                    cv2.putText(frame, f"{CATEGORIES[c]} {scan.probs[c]:.0%}", (10, 45 + 20 * i),
                                FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("Object Cam", frame)
        key = cv2.waitKey(1) & 0xFF

        # ------------------------------ keys ------------------------------
        if typing:
            if key in (13, 10):                                  # Enter
                if mode == "naming":
                    if typed.strip():
                        pending_name, typed, mode = typed.strip(), "", "describing"
                else:
                    embs = np.array(scan.recent) if scan.recent else analyse(snap)[1][None]
                    teach(pending_name, typed.strip(), embs)
                    scan.result = {"kind": "taught", "name": pending_name,
                                   "desc": typed.strip(), "score": 1.0}
                    scan.unknown_since, typed = None, ""
                    mode = "scanning" if present else "idle"
            elif key == 27:                                      # Esc
                scan.unknown_since, typed, skipped = None, "", True
                mode = "scanning" if present else "idle"
            elif key in (8, 127):                                # Backspace
                typed = typed[:-1]
            elif 32 <= key < 127:
                typed += chr(key)
        elif key == ord("q"):
            break
        elif key == ord("r"):
            mode, calib, present, present_votes, absent_votes = "calibrating", [], False, 0, 0
            scan, skipped = Scan(), False
        elif key == ord("n") and present:
            scan.recent.append(analyse(snap)[1])
            mode, typed = "naming", ""

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
