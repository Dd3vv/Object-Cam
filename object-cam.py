"""
Object Cam (Autonomous Self-Thinking Edition)
------------------------------------------------
* Isolates held objects tightly (ignores your face, hand & body)
* Identifies high-confidence objects locally + Wikipedia summary
* If unsure, automatically thinks using Gemini Vision, names the object,
  writes a description, and remembers it permanently without asking you!

Keys:  q quit | r recalibrate background | f force re-think current object
"""

import json
import os
import pickle
import re
import textwrap
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import requests
import torch
from google import genai
from PIL import Image
from torchvision import models

CAMERA_INDEX = 0
LOCAL_CONF = 0.62
MEMORY_SIM = 0.85
MIN_OBJ_AREA = 0.025
MAX_OBJ_AREA = 0.72
THINK_AFTER_SEC = 1.0
CLASSIFY_EVERY = 0.45
SAVE_FILE = Path("auto_learned_objects.pkl")
MODEL_TAG = "effnet-v2s-auto-v3"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Loading Local Vision & Autonomous Thinking Engine on {DEVICE}...")
weights = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
net = models.efficientnet_v2_s(weights=weights).to(DEVICE).eval()
CATEGORIES = weights.meta["categories"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# Reads GEMINI_API_KEY safely from environment variables (never hardcode keys on GitHub!)
api_key = os.environ.get("GEMINI_API_KEY", "").strip()
ai_client = genai.Client(api_key=api_key) if api_key else None


def _prep(view):
    rgb = cv2.cvtColor(cv2.resize(view, (224, 224)), cv2.COLOR_BGR2RGB)
    return ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


@torch.no_grad()
def analyse_crop(crop_bgr):
    x = torch.from_numpy(_prep(crop_bgr))[None].to(DEVICE)
    feats = net.avgpool(net.features(x)).flatten(1)
    probs = torch.softmax(net.classifier(feats), dim=1).cpu().numpy()[0]
    emb = feats.cpu().numpy()[0]
    emb = emb / (np.linalg.norm(emb) + 1e-9)
    return probs, emb


def load_memory():
    if SAVE_FILE.exists():
        try:
            data = pickle.loads(SAVE_FILE.read_bytes())
            if isinstance(data, dict) and data.get("tag") == MODEL_TAG:
                return data.get("objects", [])
            backup = SAVE_FILE.with_suffix(".old")
            os.replace(SAVE_FILE, backup)
        except Exception as e:
            print(f"[MEMORY LOAD WARNING]: {e}")
    return []


memory = load_memory()
memory_lock = threading.Lock()


def save_to_memory(name, desc, embs):
    with memory_lock:
        for item in memory:
            if item["name"].lower() == name.lower():
                item["embs"] = np.vstack([item["embs"], embs])[-60:]
                if desc:
                    item["desc"] = desc
                break
        else:
            memory.append({"name": name, "desc": desc, "embs": embs})

        tmp_file = SAVE_FILE.with_name(f".{SAVE_FILE.stem}_{os.getpid()}.tmp")
        tmp_file.write_bytes(pickle.dumps({"tag": MODEL_TAG, "objects": memory}))
        os.replace(tmp_file, SAVE_FILE)


def match_memory(emb):
    with memory_lock:
        best, best_sim = None, 0.0
        for item in memory:
            if item["embs"].size == 0:
                continue
            sim = float((item["embs"] @ emb).max())
            if sim > best_sim:
                best, best_sim = item, sim
        return best, best_sim


def _parse_json_object(raw_text):
    text = (raw_text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return json.loads(fenced.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])
    return json.loads(text)


def think_about_object(crop_bgr, embs, scan_ref):
    """Automatically identifies unknown/ambiguous objects using Gemini Vision and saves them."""
    if not ai_client:
        with scan_ref.lock:
            scan_ref.result = {
                "kind": "fallback",
                "name": "API Key Missing",
                "desc": "Set GEMINI_API_KEY in terminal so Object Cam can think autonomously.",
                "score": 0.0,
            }
            scan_ref.thinking = False
        return

    try:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        prompt = (
            "Identify the main physical object being held or shown in this cropped image. "
            "Ignore fingers or background clutter. Distinguish carefully between similar electronics "
            "(such as a Bluetooth speaker vs smartphone vs power bank). "
            "Respond ONLY in valid JSON with two keys: "
            '{"name": "Short Specific Object Name", "desc": "Clear 1 to 2 sentence description of what it is and does."}'
        )
        resp = ai_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[pil_img, prompt],
        )
        parsed = _parse_json_object(resp.text)
        name = str(parsed.get("name", "Unidentified Object")).strip() or "Unidentified Object"
        desc = str(parsed.get("desc", "Identified via AI vision.")).strip() or "Identified via AI vision."

        save_to_memory(name, desc, embs)
        with scan_ref.lock:
            scan_ref.result = {"kind": "ai_thought", "name": name, "desc": desc, "score": 0.99}
    except Exception as e:
        print(f"[THINK ERROR]: {e}")
        with scan_ref.lock:
            scan_ref.result = {
                "kind": "fallback",
                "name": "Could not verify",
                "desc": "Hold the object steady in better light or press 'f' to re-think.",
                "score": 0.0,
            }
    finally:
        with scan_ref.lock:
            scan_ref.thinking = False


desc_cache = {}
desc_lock = threading.Lock()
desc_inflight = set()


def lookup_description(label):
    with desc_lock:
        if label in desc_cache or label in desc_inflight:
            return
        desc_inflight.add(label)
        desc_cache[label] = "Looking up description..."

    def work():
        text = "No description found."
        try:
            term = label.split(",")[0].strip().replace(" ", "_")
            url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(term)}"
            r = requests.get(
                url,
                headers={"User-Agent": "ObjectCam/3.0 (https://example.com; contact@example.com)"},
                timeout=6,
            )
            if r.ok:
                j = r.json()
                if j.get("type") == "standard" and j.get("extract"):
                    sentences = j["extract"].split(". ")
                    text = ". ".join(sentences[:2]).strip()
                    if text and not text.endswith("."):
                        text += "."
        except requests.RequestException:
            text = "Offline - couldn't look up a description."
        finally:
            with desc_lock:
                desc_cache[label] = text
                desc_inflight.discard(label)

    threading.Thread(target=work, daemon=True).start()


def get_cached_description(label):
    with desc_lock:
        return desc_cache.get(label, "Looking up description...")


IGNORED_LABELS = {"suit", "jersey", "t-shirt", "sweatshirt", "lab coat", "groom", "maillot"}


def decide_locally(probs, emb):
    m, sim = match_memory(emb)
    if m is not None and sim >= MEMORY_SIM:
        return {"kind": "learned", "name": m["name"], "desc": m["desc"], "score": sim}

    for idx in np.argsort(probs)[-3:][::-1]:
        label = CATEGORIES[int(idx)]
        score = float(probs[int(idx)])
        if label.lower() in IGNORED_LABELS:
            continue
        if score >= LOCAL_CONF:
            lookup_description(label)
            return {"kind": "builtin", "name": label, "desc": None, "score": score}
        break

    return None


def bg_view_from_small(small_bgr):
    g = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (11, 11), 0).astype(np.float32)
    return g - g.mean()


def bg_view(frame):
    return bg_view_from_small(cv2.resize(frame, (320, 240)))


def find_object_box(frame, bg):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (320, 240))
    diff = np.abs(bg_view_from_small(small) - bg)
    mask = (diff > 26).astype(np.uint8) * 255

    # Remove human skin (face, neck, hands) using YCrCb skin-tone range
    ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
    skin_mask = cv2.dilate(skin_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(skin_mask))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    area_ratio = cv2.contourArea(largest) / float(320 * 240)
    if area_ratio < MIN_OBJ_AREA or area_ratio > MAX_OBJ_AREA:
        return None

    x, y, bw, bh = cv2.boundingRect(largest)
    sx, sy = w / 320.0, h / 240.0
    pad = 18
    x1 = max(0, int(x * sx) - pad)
    y1 = max(0, int(y * sy) - pad)
    x2 = min(w, int((x + bw) * sx) + pad)
    y2 = min(h, int((y + bh) * sy) + pad)

    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    side = max(x2 - x1, y2 - y1)
    half = side // 2
    sq_x1 = max(0, cx - half)
    sq_y1 = max(0, cy - half)
    sq_x2 = min(w, sq_x1 + side)
    sq_y2 = min(h, sq_y1 + side)
    return (sq_x1, sq_y1, sq_x2, sq_y2)


FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, YELLOW, ORANGE, GREY, CYAN = (80, 220, 80), (0, 220, 255), (0, 165, 255), (170, 170, 170), (255, 240, 0)


def draw_reticle(frame, bbox, color):
    x1, y1, x2, y2 = bbox
    ln = max(16, min(x2 - x1, y2 - y1) // 5)
    t = 3
    cv2.line(frame, (x1, y1), (x1 + ln, y1), color, t)
    cv2.line(frame, (x1, y1), (x1, y1 + ln), color, t)
    cv2.line(frame, (x2, y1), (x2 - ln, y1), color, t)
    cv2.line(frame, (x2, y1), (x2, y1 + ln), color, t)
    cv2.line(frame, (x1, y2), (x1 + ln, y2), color, t)
    cv2.line(frame, (x1, y2), (x1, y2 - ln), color, t)
    cv2.line(frame, (x2, y2), (x2 - ln, y2), color, t)
    cv2.line(frame, (x2, y2), (x2, y2 - ln), color, t)


def panel(frame, title, body, color):
    h, w = frame.shape[:2]
    lines = textwrap.wrap(body, max(20, (w - 40) // 11))[:4] if body else []
    ph = 50 + 24 * len(lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - ph), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.putText(frame, title, (20, h - ph + 34), FONT, 0.85, color, 2, cv2.LINE_AA)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (20, h - ph + 62 + 24 * i), FONT, 0.58, (235, 235, 235), 1, cv2.LINE_AA)


class Scan:
    def __init__(self):
        self.lock = threading.Lock()
        self.probs = self.emb = None
        self.n = 0
        self.recent = deque(maxlen=6)
        self.result = None
        self.unsure_since = None
        self.thinking = False
        self.thought_done = False
        self.bbox = None


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera.")

    mode = "calibrating"
    calib, bg = [], None
    present, present_votes, absent_votes = False, 0, 0
    scan = Scan()
    last_run = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        snap = frame.copy()
        now = time.time()

        if mode == "calibrating":
            calib.append(bg_view(snap))
            if len(calib) >= 25:
                bg, mode = np.mean(calib, axis=0), "idle"
        else:
            obj_box = find_object_box(snap, bg)
            present_votes = present_votes + 1 if obj_box is not None else 0
            absent_votes = 0 if obj_box is not None else absent_votes + 1

            if not present and present_votes >= 4:
                present, scan, mode = True, Scan(), "scanning"
            elif present and absent_votes >= 8:
                present, scan, mode = False, Scan(), "idle"

            with scan.lock:
                is_thinking = scan.thinking

            if present and obj_box is not None:
                scan.bbox = obj_box
                if not is_thinking and now - last_run >= CLASSIFY_EVERY:
                    last_run = now
                    x1, y1, x2, y2 = obj_box
                    crop = snap[y1:y2, x1:x2]
                    if crop.size > 0:
                        probs, emb = analyse_crop(crop)
                        a = 0.55
                        scan.probs = probs if scan.probs is None else a * probs + (1 - a) * scan.probs
                        scan.emb = emb if scan.emb is None else a * emb + (1 - a) * scan.emb
                        scan.recent.append(emb)
                        scan.n += 1

                        if scan.n >= 3 and not scan.thought_done:
                            e = scan.emb / (np.linalg.norm(scan.emb) + 1e-9)
                            local_match = decide_locally(scan.probs, e)
                            if local_match is not None:
                                with scan.lock:
                                    scan.result = local_match
                                scan.unsure_since = None
                            else:
                                scan.unsure_since = scan.unsure_since or now
                                if now - scan.unsure_since >= THINK_AFTER_SEC:
                                    with scan.lock:
                                        scan.thinking = True
                                    scan.thought_done = True
                                    embs = np.array(scan.recent)
                                    threading.Thread(
                                        target=think_about_object,
                                        args=(crop.copy(), embs, scan),
                                        daemon=True,
                                    ).start()

        with scan.lock:
            r = dict(scan.result) if scan.result is not None else None
            is_thinking = scan.thinking

        if mode == "calibrating":
            box_color = YELLOW
        elif is_thinking:
            box_color = CYAN
        elif present and r and r["kind"] != "fallback":
            box_color = GREEN
        elif present:
            box_color = ORANGE
        else:
            box_color = (255, 255, 255)

        if present and scan.bbox is not None:
            draw_reticle(frame, scan.bbox, box_color)

        if mode == "calibrating":
            panel(frame, "Calibrating Background...", "Step back for 1 second so background is clean.", YELLOW)
        elif mode == "scanning":
            if is_thinking:
                dots = "." * (int(now * 3) % 4)
                panel(frame, f"Thinking{dots}", "Analyzing shape, texture & features autonomously...", CYAN)
            elif r is None:
                panel(frame, "Isolating Object...", "Hold steady while scanning.", YELLOW)
            elif r["kind"] == "ai_thought":
                panel(frame, f'{r["name"]}  (AI Identified & Saved)', r["desc"], GREEN)
            elif r["kind"] == "learned":
                panel(frame, f'{r["name"]}  (Remembered: {r["score"]:.0%})', r["desc"], GREEN)
            elif r["kind"] == "builtin":
                panel(frame, f'{r["name"]}  ({r["score"]:.0%})', get_cached_description(r["name"]), GREEN)
            else:
                panel(frame, r["name"], r["desc"], ORANGE)
        else:
            cv2.putText(
                frame,
                "Hold any object up - Object Cam identifies it automatically",
                (20, 55),
                FONT,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.putText(frame, "q quit | r recalibrate | f force re-think", (10, 22), FONT, 0.48, GREY, 1, cv2.LINE_AA)
        cv2.imshow("Object Cam v3 // Autonomous", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("r"):
            mode, calib, present, present_votes, absent_votes = "calibrating", [], False, 0, 0
            scan = Scan()
        elif key == ord("f") and present and scan.bbox is not None and not is_thinking:
            x1, y1, x2, y2 = scan.bbox
            crop = snap[y1:y2, x1:x2]
            if crop.size > 0:
                with scan.lock:
                    scan.thinking = True
                scan.thought_done = True
                embs = np.array(scan.recent) if scan.recent else analyse_crop(crop)[1][None]
                threading.Thread(
                    target=think_about_object,
                    args=(crop.copy(), embs, scan),
                    daemon=True,
                ).start()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
