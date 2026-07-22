import cv2
from ultralytics import YOLO
import datetime
import csv
import os
import winsound
import time
import numpy as np
import json
import threading
from fast_alpr import ALPR

# ─── Playback Controller ────────────────────────────────────────────────────
class PlaybackController:
    """Thread-safe bridge between GUI playback buttons and the detection loop."""
    def __init__(self):
        self.paused        = False
        self.speed         = 1.0   # 0.25 – 8.0
        self.seek_target   = -1    # absolute frame to jump to; -1 = none
        self.total_frames  = 0     # populated by main() after cap open
        self.current_frame = 0     # updated each loop iteration
        self.fps           = 30    # populated by main() after cap open
        self._lock         = threading.Lock()
        self._play_event   = threading.Event()
        self._play_event.set()     # start playing

    def pause(self):
        with self._lock:
            self.paused = True
            self._play_event.clear()

    def play(self):
        with self._lock:
            self.paused = False
            self._play_event.set()

    def toggle_pause(self):
        self.play() if self.paused else self.pause()

    def set_speed(self, speed: float):
        with self._lock:
            self.speed = max(0.25, min(32.0, float(speed)))

    def seek_to(self, frame_pos: int):
        with self._lock:
            self.seek_target = max(0, int(frame_pos))

    def seek_by(self, delta: int):
        with self._lock:
            base = self.seek_target if self.seek_target >= 0 else self.current_frame
            self.seek_target = max(0, base + delta)

    def wait_if_paused(self):
        self._play_event.wait()

    def consume_seek(self) -> int:
        """Return pending seek target and reset it. Returns -1 if none."""
        with self._lock:
            t = self.seek_target
            self.seek_target = -1
            return t

# ─── Configuration ─────────────────────────────────────────────────────────
MOVEMENT_THRESHOLD      = 50    # pixels (for non-vehicle object movement)
ALERT_COOLDOWN          = 3.0   # seconds
VEHICLE_CLASSES         = ["car", "truck", "bus", "motorcycle", "bicycle"]
PLATE_CAPTURE_MIN_W     = 0.15  # 15% of frame width — too far if below
PLATE_CAPTURE_MAX_W     = 0.70  # 70% of frame width — too close if above
DIRECTION_SMOOTH_FRAMES = 5
FUZZY_MATCH_THRESHOLD   = 0.80  # 80% character match = watchlist hit
WATCHLIST_PATH          = "watchlist.json"

# ─── Watchlist persistence ─────────────────────────────────────────────────
def load_watchlist():
    if os.path.exists(WATCHLIST_PATH):
        with open(WATCHLIST_PATH, "r") as f:
            return json.load(f)
    return []

def save_watchlist(plates: list):
    with open(WATCHLIST_PATH, "w") as f:
        json.dump(plates, f, indent=4)

# ─── Fuzzy plate matching ──────────────────────────────────────────────────
def fuzzy_plate_match(detected: str, watchlist: list) -> bool:
    """Return True if detected plate is ≥ FUZZY_MATCH_THRESHOLD similar to any watchlist entry."""
    detected = detected.upper().replace(" ", "")
    for entry in watchlist:
        entry = entry.upper().replace(" ", "")
        if not entry or not detected:
            continue
        max_len = max(len(detected), len(entry))
        matches = sum(a == b for a, b in zip(detected, entry))
        if matches / max_len >= FUZZY_MATCH_THRESHOLD:
            return True
    return False

# ─── Extract plate from a static image ────────────────────────────────────
def _parse_conf(confidence) -> float:
    """Handle confidence being either a float or a list of per-char floats."""
    if isinstance(confidence, (list, tuple)):
        return float(sum(confidence) / len(confidence)) if confidence else 0.0
    return float(confidence or 0)

def extract_plate_from_image(img_path: str, alpr: ALPR = None) -> str:
    """Run ALPR on a static image and return the best plate text, or '' if none found."""
    if alpr is None:
        alpr = ALPR(
            detector_model="yolo-v9-t-384-license-plate-end2end",
            ocr_model="global-plates-mobile-vit-v2-model",
        )
    img = cv2.imread(img_path)
    if img is None:
        print(f"[ALPR] Cannot read image: {img_path}")
        return ""
    try:
        results = alpr.predict(img)
        if results and results[0].ocr and results[0].ocr.text:
            return results[0].ocr.text.upper().replace(" ", "")
    except Exception as e:
        print(f"[ALPR] Error reading plate from image: {e}")
    return ""

# ─── Vehicle history persistence ───────────────────────────────────────────
def load_vehicle_history():
    path = "vehicle_history.json"
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}

def save_vehicle_history(history):
    with open("vehicle_history.json", "w") as f:
        json.dump(history, f, indent=4)

def load_counts():
    counts_file = "appearance_counts.json"
    if os.path.exists(counts_file):
        with open(counts_file, "r") as f:
            return json.load(f)
    return {}

def save_counts(counts):
    with open("appearance_counts.json", "w") as f:
        json.dump(counts, f, indent=4)

# ─── Face recogniser ────────────────────────────────────────────────────────
def train_face_recognizer():
    dataset_path = "dataset"
    if not os.path.exists(dataset_path):
        return None, {}
    print("Checking dataset for Face Recognizer...")
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
    except AttributeError:
        print("Please install opencv-contrib-python to use the face recognizer.")
        return None, {}

    current_id = 0
    label_ids  = {}
    id_labels  = {}
    faces      = []
    labels     = []

    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.endswith(("png", "jpg", "jpeg")):
                path     = os.path.join(root, file)
                rel_path = os.path.relpath(root, dataset_path)
                name     = rel_path.replace(os.sep, " ").replace("_", " ").lower()
                if name not in label_ids:
                    label_ids[name] = current_id
                    id_labels[current_id] = name
                    current_id += 1
                id_  = label_ids[name]
                img  = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    faces.append(img)
                    labels.append(id_)

    if len(faces) == 0:
        return None, {}

    print(f"Training Face Recognizer on {len(faces)} images for: {list(label_ids.keys())}...")
    recognizer.train(faces, np.array(labels))
    return recognizer, id_labels

# ─── Vehicle log helpers ────────────────────────────────────────────────────
def log_vehicle_event(csv_file, timestamp_str, plate, vtype, direction,
                      plate_conf, duration_sec=None, watchlist_hit=False):
    file_exists = os.path.isfile(csv_file)
    with open(csv_file, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Plate", "Vehicle_Type",
                             "Direction", "Plate_Confidence", "Duration_Seconds", "Watchlist_Hit"])
        writer.writerow([timestamp_str, plate, vtype, direction,
                         f"{plate_conf:.2f}",
                         duration_sec if duration_sec is not None else "-",
                         "YES" if watchlist_hit else "NO"])

def update_vehicle_history(history, plate, vtype, direction, timestamp_str):
    if plate not in history:
        history[plate] = {"type": vtype, "visits": [], "currently_inside": False}
    entry        = history[plate]
    entry["type"] = vtype
    duration_sec = None

    if direction == "ENTERING":
        entry["currently_inside"] = True
        entry["visits"].append({"entry": timestamp_str, "exit": None, "duration_sec": None})
    elif direction == "EXITING":
        entry["currently_inside"] = False
        for visit in reversed(entry["visits"]):
            if visit["exit"] is None:
                entry_dt     = datetime.datetime.strptime(visit["entry"], "%Y-%m-%d %H:%M:%S")
                exit_dt      = datetime.datetime.strptime(timestamp_str,  "%Y-%m-%d %H:%M:%S")
                duration_sec = int((exit_dt - entry_dt).total_seconds())
                visit["exit"]         = timestamp_str
                visit["duration_sec"] = duration_sec
                break
        else:
            entry["visits"].append({"entry": None, "exit": timestamp_str, "duration_sec": None})
    return duration_sec

# ─── Night preprocessing ────────────────────────────────────────────────────
def preprocess_for_night(frame):
    lab      = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b  = cv2.split(lab)
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l        = clahe.apply(l)
    lab      = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

# ─── Main ───────────────────────────────────────────────────────────────────
def main(restricted_input=None, choice=None, video_path=None,
         detection_mode="both", watchlist_plates=None, playback_ctrl=None):
    """
    detection_mode : "people" | "vehicles" | "both"
    watchlist_plates : list of plate strings to alert on, or None to use saved file
    """
    print("Loading YOLOv8 model with tracking...")
    model = YOLO("yolov8n.pt")

    print("Loading ALPR model (first run may download weights)...")
    alpr = ALPR(
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="global-plates-mobile-vit-v2-model",
    )

    # Load watchlist
    if watchlist_plates is None:
        watchlist_plates = load_watchlist()
    watchlist_plates = [p.upper().replace(" ", "") for p in watchlist_plates if p.strip()]
    print(f"[Watchlist] {len(watchlist_plates)} plate(s): {watchlist_plates or 'none'}")
    print(f"[Mode] Detection mode: {detection_mode.upper()}")

    # Face recognition (only if needed)
    recognizer = None
    id_labels  = {}
    if detection_mode in ("people", "both"):
        cascade_path = "haarcascade_frontalface_default.xml"
        if not os.path.exists(cascade_path):
            print("Downloading face detector...")
            import urllib.request, ssl
            ssl._create_default_https_context = ssl._create_unverified_context
            urllib.request.urlretrieve(
                'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml',
                cascade_path)
        face_cascade = cv2.CascadeClassifier(cascade_path)
        recognizer, id_labels = train_face_recognizer()

    # ── CSV files ────────────────────────────────────────────────────────────
    csv_file     = "movement_log.csv"
    det_csv_file = "detection.csv"
    veh_csv_file = "vehicle_log.csv"

    for path, header in [
        (csv_file,     ["Timestamp", "Person", "Entry Frame", "Action"]),
        (det_csv_file, ["Timestamp", "Person", "Frame", "Total Persons Currently"]),
    ]:
        if not os.path.isfile(path):
            with open(path, 'w', newline='') as f:
                csv.writer(f).writerow(header)

    vehicle_history = load_vehicle_history()

    # ── Runtime state ─────────────────────────────────────────────────────────
    last_alert_time          = 0
    baseline_positions       = {}
    moved_objects            = set()
    person_entry_frames      = {}
    person_last_seen         = {}
    active_restricted_people = set()
    frame_count              = 0
    vehicle_state            = {}

    # ── User inputs ───────────────────────────────────────────────────────────
    if restricted_input is None:
        restricted_input = input(
            "Enter restricted people (comma separated, leave blank for 'Unknown Person' only): "
        ).strip().lower()
    restricted_people = ([n.strip() for n in restricted_input.split(',')]
                         if restricted_input else ["unknown"])

    if choice is None:
        choice = input("Use (1) Webcam or (2) Upload Video? Enter 1 or 2: ").strip()

    out_video = None
    if choice == '1':
        print("Opening webcam...")
        cap = cv2.VideoCapture(0)
    elif choice == '2':
        if video_path is None:
            video_path = input("Enter the path to the video file: ").strip()
        video_path = video_path.strip('"').strip("'")
        print(f"Opening video: {video_path}...")
        cap    = cv2.VideoCapture(video_path)
        fps    = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out_video = cv2.VideoWriter('findings.avi', fourcc, fps, (w, h))
    else:
        print("Invalid choice. Exiting.")
        return

    if not cap.isOpened():
        print("Error: Could not open the webcam/video.")
        return

    fps      = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    total_fr = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    frame_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    if playback_ctrl is not None:
        playback_ctrl.fps          = fps
        playback_ctrl.total_frames = total_fr

    print("Stream successfully opened. Press 'q' to quit.")

    # ── Main loop ─────────────────────────────────────────────────────────────
    while True:
        # ── Playback controls (pause / seek) ──────────────────────────────────
        if playback_ctrl is not None:
            playback_ctrl.wait_if_paused()
            seek_to = playback_ctrl.consume_seek()
            if seek_to >= 0 and total_fr > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES,
                        min(seek_to, max(0, total_fr - 1)))
            playback_ctrl.current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        enhanced        = preprocess_for_night(frame)
        results         = model.track(enhanced, persist=True, verbose=False)
        annotated_frame = enhanced.copy()

        for r in results:
            annotated_frame = r.plot()

            if r.boxes.id is None:
                continue

            boxes     = r.boxes.xyxy.cpu().numpy()
            ids       = r.boxes.id.cpu().numpy().astype(int)
            class_ids = r.boxes.cls.cpu().numpy().astype(int)
            confs     = r.boxes.conf.cpu().numpy()

            identified_people = []

            # ── Pass 1: People (skipped in vehicles-only mode) ────────────────
            if detection_mode in ("people", "both"):
                for box, class_id, conf in zip(boxes, class_ids, confs):
                    if model.names[class_id] != "person" or conf <= 0.4:
                        continue

                    display_name = "Unknown Person"
                    if recognizer is not None:
                        px1, py1, px2, py2 = [int(v) for v in box]
                        px1, py1 = max(0, px1), max(0, py1)
                        px2, py2 = min(frame.shape[1], px2), min(frame.shape[0], py2)

                        roi_color = frame[py1:py2, px1:px2]
                        if roi_color.size != 0:
                            roi_gray   = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
                            faces_rect = face_cascade.detectMultiScale(
                                roi_gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
                            for (fx, fy, fw, fh) in faces_rect:
                                face_roi   = roi_gray[fy:fy+fh, fx:fx+fw]
                                fid, fconf = recognizer.predict(face_roi)
                                if fconf < 85:
                                    display_name = id_labels.get(fid, "Unknown").title()
                                    cv2.putText(annotated_frame, f"ID: {display_name}",
                                                (px1, py1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                                    break

                    is_restricted = any(r_ in display_name.lower() for r_ in restricted_people)
                    if is_restricted:
                        cv2.rectangle(annotated_frame,
                                      (int(box[0]), int(box[1])), (int(box[2]), int(box[3])),
                                      (0, 0, 255), 4)
                        cv2.putText(annotated_frame, "RESTRICTED",
                                    (int(box[0]), int(box[1])-30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

                    if display_name not in person_entry_frames:
                        person_entry_frames[display_name] = frame_count
                        if is_restricted:
                            active_restricted_people.add(display_name)
                            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            print(f"*** ALERT: Restricted Person '{display_name}' ENTERED frame {frame_count} ({ts}) ***")
                            winsound.PlaySound("SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC)

                    person_last_seen[display_name] = frame_count
                    identified_people.append(display_name)

                if identified_people:
                    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    with open(det_csv_file, 'a', newline='') as f:
                        writer = csv.writer(f)
                        for name in identified_people:
                            writer.writerow([ts, name, frame_count, len(identified_people)])

            # ── Pass 2: Vehicles (skipped in people-only mode) ────────────────
            if detection_mode in ("vehicles", "both"):
                for box, obj_id, class_id, conf in zip(boxes, ids, class_ids, confs):
                    class_name = model.names[class_id]
                    if class_name not in VEHICLE_CLASSES:
                        continue

                    x1, y1, x2, y2 = box
                    box_w           = x2 - x1
                    box_w_frac      = box_w / frame_w

                    if obj_id not in vehicle_state:
                        vehicle_state[obj_id] = {
                            "type":          class_name,
                            "plate":         "UNDETECTED",
                            "plate_conf":    0.0,
                            "direction":     None,
                            "width_history": [],
                            "logged_enter":  False,
                            "logged_exit":   False,
                            "watchlist_hit": False,
                        }

                    vs = vehicle_state[obj_id]
                    vs["type"] = class_name
                    vs["width_history"].append(box_w)
                    if len(vs["width_history"]) > DIRECTION_SMOOTH_FRAMES:
                        vs["width_history"].pop(0)

                    # Direction from box-width trend
                    if len(vs["width_history"]) >= DIRECTION_SMOOTH_FRAMES:
                        trend = vs["width_history"][-1] - vs["width_history"][0]
                        if trend > 5:
                            vs["direction"] = "ENTERING"
                        elif trend < -5:
                            vs["direction"] = "EXITING"

                    # Attempt plate read in sweet-spot zone
                    if (PLATE_CAPTURE_MIN_W <= box_w_frac <= PLATE_CAPTURE_MAX_W
                            and vs["plate"] == "UNDETECTED"):
                        ix1 = max(0, int(x1));  iy1 = max(0, int(y1))
                        ix2 = min(frame.shape[1], int(x2))
                        iy2 = min(frame.shape[0], int(y2))
                        vehicle_crop = enhanced[iy1:iy2, ix1:ix2]
                        if vehicle_crop.size > 0:
                            try:
                                alpr_results = alpr.predict(vehicle_crop)
                                if alpr_results:
                                    best = alpr_results[0]
                                    if best.ocr and best.ocr.text:
                                        vs["plate"]      = best.ocr.text.upper().replace(" ", "")
                                        vs["plate_conf"] = _parse_conf(best.ocr.confidence)
                                        # Check against watchlist immediately after reading
                                        vs["watchlist_hit"] = fuzzy_plate_match(
                                            vs["plate"], watchlist_plates)
                            except Exception as e:
                                print(f"[ALPR] Live predict error: {e}")

                    ts            = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    plate         = vs["plate"]
                    vtype         = vs["type"]
                    is_watchlisted = vs["watchlist_hit"]

                    # Log entry
                    if vs["direction"] == "ENTERING" and not vs["logged_enter"]:
                        vs["logged_enter"] = True
                        vs["logged_exit"]  = False
                        duration = update_vehicle_history(vehicle_history, plate, vtype, "ENTERING", ts)
                        save_vehicle_history(vehicle_history)
                        log_vehicle_event(veh_csv_file, ts, plate, vtype, "ENTERING",
                                          vs["plate_conf"], duration, is_watchlisted)
                        print(f"[VEHICLE] {vtype.upper()} ID:{obj_id} plate={plate} ENTERING "
                              f"{'*** WATCHLIST HIT ***' if is_watchlisted else ''} at {ts}")
                        if is_watchlisted:
                            winsound.PlaySound("SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC)

                    # Log exit
                    elif vs["direction"] == "EXITING" and not vs["logged_exit"] and vs["logged_enter"]:
                        vs["logged_exit"] = True
                        duration = update_vehicle_history(vehicle_history, plate, vtype, "EXITING", ts)
                        save_vehicle_history(vehicle_history)
                        log_vehicle_event(veh_csv_file, ts, plate, vtype, "EXITING",
                                          vs["plate_conf"], duration, is_watchlisted)
                        print(f"[VEHICLE] {vtype.upper()} ID:{obj_id} plate={plate} EXITING "
                              f"(duration:{duration}s) {'*** WATCHLIST ***' if is_watchlisted else ''} at {ts}")
                        if is_watchlisted:
                            winsound.PlaySound("SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC)

                    # Draw overlay
                    if is_watchlisted:
                        box_color = (0, 0, 255)       # red — watchlist vehicle
                        label_top = f"!!! WATCHLIST: {plate} !!!"
                    elif vs["direction"] == "ENTERING":
                        box_color = (0, 255, 0)        # green — entering
                        label_top = f"{vtype.upper()} ENTERING"
                    elif vs["direction"] == "EXITING":
                        box_color = (0, 165, 255)      # orange — exiting
                        label_top = f"{vtype.upper()} EXITING"
                    else:
                        box_color = (255, 255, 0)      # yellow — detecting direction
                        label_top = f"{vtype.upper()} detecting..."

                    cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 3)
                    for i, line in enumerate([label_top, f"Plate: {plate}", f"ID: {obj_id}"]):
                        cv2.putText(annotated_frame, line,
                                    (int(x1), int(y1) - 10 - i * 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2)

            # ── Pass 3: Other object movement (people-only skips vehicles check) ──
            if detection_mode in ("people", "both"):
                for box, obj_id, class_id, conf in zip(boxes, ids, class_ids, confs):
                    class_name = model.names[class_id]
                    if class_name == "person" or class_name in VEHICLE_CLASSES:
                        continue

                    x1, y1, x2, y2 = box
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

                    if obj_id not in baseline_positions:
                        baseline_positions[obj_id] = (cx, cy)
                    else:
                        bx, by   = baseline_positions[obj_id]
                        distance = np.sqrt((cx - bx)**2 + (cy - by)**2)

                        if distance > MOVEMENT_THRESHOLD and obj_id not in moved_objects:
                            moved_objects.add(obj_id)
                            current_time = time.time()
                            if current_time - last_alert_time > ALERT_COOLDOWN:
                                actor      = "Someone (Unseen)"
                                entry_fstr = "N/A"
                                if identified_people:
                                    actor      = ", ".join(set(identified_people))
                                    entry_fstr = ", ".join(
                                        str(person_entry_frames.get(p, "N/A"))
                                        for p in set(identified_people))
                                action = f"moved the {class_name}"
                                ts     = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                with open(csv_file, 'a', newline='') as f:
                                    csv.writer(f).writerow([ts, actor, entry_fstr, action])
                                print(f"ALERT: {actor} (frame {entry_fstr}) {action} at {ts}.")
                                winsound.PlaySound("SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC)
                                last_alert_time = current_time

                    if obj_id in moved_objects:
                        cv2.putText(annotated_frame, f"MOVED: {class_name}",
                                    (int(x1), int(y1)-30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        cv2.rectangle(annotated_frame,
                                      (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)

        # ── Restricted person persistence overlay ──────────────────────────────
        if detection_mode in ("people", "both"):
            y_offset = 30
            for name in list(active_restricted_people):
                if frame_count - person_last_seen.get(name, 0) > 30:
                    active_restricted_people.remove(name)
                    del person_entry_frames[name]
                    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    print(f"*** ALERT: Restricted Person '{name}' EXITED frame "
                          f"{person_last_seen.get(name,0)} ({ts}) ***")
                else:
                    cv2.putText(annotated_frame, f"WARNING: {name} is PREVALENT!",
                                (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    y_offset += 30

        # ── Mode label on frame ────────────────────────────────────────────────
        mode_label = f"Mode: {detection_mode.upper()}"
        if watchlist_plates:
            mode_label += f"  |  Watchlist: {len(watchlist_plates)} plate(s)"
        cv2.putText(annotated_frame, mode_label, (10, annotated_frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if out_video is not None:
            out_video.write(annotated_frame)

        cv2.imshow('Security Monitor', annotated_frame)

        # ── Speed-aware frame delay ────────────────────────────────────────────
        speed = playback_ctrl.speed if playback_ctrl else 1.0
        if choice == '2' and speed != 1.0:
            if speed > 1.0:
                # skip extra frames for fast-forward
                for _ in range(int(speed) - 1):
                    if not cap.read()[0]:
                        break
                delay = max(1, int(1000 / fps))
            else:
                delay = max(1, int(1000 / (fps * speed)))
        else:
            delay = 1

        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break

    # ── Cleanup ────────────────────────────────────────────────────────────────
    if out_video is not None:
        out_video.release()
    cap.release()
    cv2.destroyAllWindows()
    save_vehicle_history(vehicle_history)
    print("Application closed.")


if __name__ == "__main__":
    main()
