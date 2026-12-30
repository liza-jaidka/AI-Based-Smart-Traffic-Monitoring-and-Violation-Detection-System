import cv2
import numpy as np
from ultralytics import YOLO
import os          
import csv         
import datetime    
import threading   
import requests    
import easyocr    

model = YOLO('yolov8n.pt')

# Custom models are optional so the project does not crash if a model is missing.
helmet_model = YOLO('helmet_model.pt') if os.path.exists('helmet_model.pt') else None
seatbelt_model = YOLO('seatbelt_model.pt') if os.path.exists('seatbelt_model.pt') else None

print(f"Helmet model: {'Loaded' if helmet_model is not None else 'Not found'}")
if helmet_model is not None:
    print("Helmet classes:", helmet_model.names)
print(f"Seatbelt model: {'Loaded' if seatbelt_model is not None else 'Not found'}")

# Video source
# Priority: traffic_video.mp4 -> helmet_video.mp4 -> seatbelt_video_1.mp4 -> webcam.
video_candidates = [
    'traffic_video.mp4',
    'new_traffic.mp4',
    'helmet_video.mp4',
    'seatbelt_video_1.mp4'
]

cap = None
video_path = None

for candidate in video_candidates:
    if os.path.exists(candidate):
        video_path = candidate
        cap = cv2.VideoCapture(video_path)
        print(f'Using video: {video_path}')
        break

if cap is None:
    cap = cv2.VideoCapture(0)
    print('Test videos not found. Using webcam (camera 0).')

if not cap.isOpened():
    raise RuntimeError('Could not open the video source/webcam. Check your camera or video path.')

print("Loading OCR Engine...")
reader = easyocr.Reader(['en'], gpu=False) 
print("OCR Engine Loaded!")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0: fps = 30 

# Speed Trap Calibrations
LINE_1_Y = 350
LINE_2_Y = 700
KNOWN_DISTANCE_METERS = 10.0
SPEED_LIMIT = 60
MIN_SPEED_KMH = 5
MAX_SPEED_KMH = 120 

# Telegram API Config
# Leave blank to disable Telegram alerts.
TELEGRAM_TOKEN = ""
TELEGRAM_CHAT_ID = ""

def send_telegram_alert(photo_path, caption):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
        with open(photo_path, 'rb') as photo:
            files = {'photo': photo}
            data = {'chat_id': TELEGRAM_CHAT_ID, 'caption': caption}
            requests.post(url, files=files, data=data)
    except Exception as e:
        print(f"Telegram alert failed: {e}")

# ==========================================
# 2. STATE MEMORY & DATABASE
# ==========================================
entry_frames = {}     
calculated_speeds = {} 
logged_violations = set()
logged_helmet_violations = set() 
logged_seatbelt_violations = set() 
logged_overload_violations = set() # NEW: Memory for overloading

start_y_coords = {}
wrong_way_violators = set()
speeding_violators = set()
frame_count = 0

os.makedirs("violations_evidence", exist_ok=True)

if not os.path.exists("violation_log.csv"):
    with open("violation_log.csv", mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Timestamp", "Vehicle_ID", "Violation_Type", "Value", "License_Plate", "Photo_File"])

LANE_DIVIDER_X = 640 

# ==========================================
# 3. PRESENTATION WINDOW
# ==========================================
WINDOW_NAME = "AI Smart Traffic Monitoring System"

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    WINDOW_NAME,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# ==========================================
# 4. MAIN INFERENCE LOOP
# ==========================================
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
        
    frame_count += 1
    frame_height, frame_width = frame.shape[:2]
    LANE_DIVIDER_X = int(frame_width / 2) 

    # Base YOLO Tracking
    results = model.track(frame, persist=True, stream=True, imgsz=416, verbose=False)
    
    for r in results:
        annotated_frame = r.plot()
        
        if r.boxes is not None and r.boxes.id is not None:
            boxes = r.boxes.xyxy.cpu().tolist()
            track_ids = r.boxes.id.int().cpu().tolist()
            class_ids = r.boxes.cls.int().cpu().tolist() 
            
            for box, track_id, class_id in zip(boxes, track_ids, class_ids):
                x1, y1, x2, y2 = map(int, box)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                cv2.circle(annotated_frame, (cx, cy), 5, (255, 0, 0), -1)

                # --------------------------------------------------------
                # A. HELMET DETECTION
                # --------------------------------------------------------
                # The old version passed the COMPLETE motorcycle box to the
                # helmet model. In this CCTV video the rider's head is small,
                # so we first associate a person with the motorcycle and run
                # the helmet model on the person crop.
                if (
                    class_id == 3
                    and helmet_model is not None
                    and track_id not in logged_helmet_violations
                    and frame_count % 2 == 0
                ):
                    rider_crop = None

                    # Find a person whose center lies inside this motorcycle.
                    for other_box, other_class_id in zip(boxes, class_ids):
                        if other_class_id == 0:
                            ox1, oy1, ox2, oy2 = map(int, other_box)
                            person_cx = int((ox1 + ox2) / 2)
                            person_cy = int((oy1 + oy2) / 2)

                            if x1 <= person_cx <= x2 and y1 <= person_cy <= y2:
                                rider_crop = frame[
                                    max(0, oy1):min(frame_height, oy2),
                                    max(0, ox1):min(frame_width, ox2)
                                ]
                                break

                    # Fallback when YOLO does not produce a separate person box.
                    if rider_crop is None:
                        bike_crop = frame[
                            max(0, y1):min(frame_height, y2),
                            max(0, x1):min(frame_width, x2)
                        ]
                        if bike_crop.size > 0:
                            rider_crop = bike_crop[:max(1, int(bike_crop.shape[0] * 0.70)), :]

                    if rider_crop is not None and rider_crop.size > 0:
                        h_results = helmet_model.predict(
                            rider_crop,
                            verbose=False,
                            conf=0.25,
                            imgsz=416
                        )

                        no_helmet_detected = False
                        helmet_conf = 0.0

                        for hr in h_results:
                            if hr.boxes is not None and len(hr.boxes) > 0:
                                for h_cls, h_conf in zip(
                                    hr.boxes.cls.cpu().tolist(),
                                    hr.boxes.conf.cpu().tolist()
                                ):
                                    class_name = str(hr.names[int(h_cls)]).lower()
                                    if "without" in class_name and "helmet" in class_name:
                                        no_helmet_detected = True
                                        helmet_conf = float(h_conf)
                                        break
                            if no_helmet_detected:
                                break

                        # Draw an obvious violation label.
                        if no_helmet_detected:
                            cv2.rectangle(
                                annotated_frame,
                                (x1, y1), (x2, y2),
                                (0, 0, 255), 3
                            )
                            cv2.putText(
                                annotated_frame,
                                f"NO HELMET {helmet_conf:.2f}",
                                (x1, max(25, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65, (0, 0, 255), 2, cv2.LINE_AA
                            )

                            logged_helmet_violations.add(track_id)

                            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            photo_path = f"violations_evidence/nohelmet_id{track_id}.jpg"
                            cv2.imwrite(photo_path, rider_crop)

                            plate_text = "UNREADABLE"
                            ocr_results = reader.readtext(rider_crop, detail=0)
                            for text in ocr_results:
                                clean_text = ''.join(e for e in text if e.isalnum()).upper()
                                if len(clean_text) >= 4:
                                    plate_text = clean_text
                                    break

                            with open("violation_log.csv", mode="a", newline="") as file:
                                writer = csv.writer(file)
                                writer.writerow([
                                    now, track_id, "No Helmet", "N/A",
                                    plate_text, photo_path
                                ])

                            print(
                                f"⚠️ NO HELMET: ID {track_id} | "
                                f"Confidence: {helmet_conf:.2f} | Plate: {plate_text}"
                            )

                            caption = (
                                f"⚠️ NO HELMET VIOLATION ⚠️\n"
                                f"Vehicle ID: {track_id}\n"
                                f"Plate: {plate_text}"
                            )
                            threading.Thread(
                                target=send_telegram_alert,
                                args=(photo_path, caption)
                            ).start()

                # --------------------------------------------------------
                # A.2 OVERLOADING DETECTION (Spatial Logic via Centroid Clustering)
                # --------------------------------------------------------
                # Only check if it's explicitly a motorcycle (Class 3)
                if class_id == 3 and track_id not in logged_overload_violations:
                    riders_on_bike = 0
                    
                    # Scan every box in the frame to find 'Person' classes (0)
                    for other_box, other_class_id in zip(boxes, class_ids):
                        if other_class_id == 0: 
                            ox1, oy1, ox2, oy2 = map(int, other_box)
                            
                            # Find the center of the person
                            person_cx = int((ox1 + ox2) / 2)
                            person_cy = int((oy1 + oy2) / 2)
                            
                            # Add a 10px buffer to the motorcycle box for flexibility
                            buffer = 10
                            if (x1 - buffer) <= person_cx <= (x2 + buffer) and (y1 - buffer) <= person_cy <= (y2 + buffer):
                                riders_on_bike += 1
                    
                    # If 3 or more people share the same motorcycle bounding box
                    if riders_on_bike >= 3:
                        logged_overload_violations.add(track_id)
                        
                        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        photo_path = f"violations_evidence/overload_id{track_id}.jpg"
                        
                        bike_crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                        if bike_crop.size > 0:
                            cv2.imwrite(photo_path, bike_crop) 
                        
                        plate_text = "UNREADABLE"
                        ocr_results = reader.readtext(bike_crop, detail=0) if bike_crop.size > 0 else []
                        for text in ocr_results:
                            clean_text = ''.join(e for e in text if e.isalnum()).upper()
                            if len(clean_text) >= 4:
                                plate_text = clean_text
                                break
                        
                        with open("violation_log.csv", mode="a", newline="") as file:
                            writer = csv.writer(file)
                            # Using the 'Value' column to store the rider count
                            writer.writerow([now, track_id, "Overloading", f"{riders_on_bike} Riders", plate_text, photo_path])
                            print(f"⚠️ OVERLOADING: ID {track_id} | Riders: {riders_on_bike} | Plate: {plate_text}")
                        
                        caption = f"⚠️ OVERLOADING VIOLATION ⚠️\nVehicle ID: {track_id}\nRiders Detected: {riders_on_bike}\nPlate: {plate_text}"
                        threading.Thread(target=send_telegram_alert, args=(photo_path, caption)).start()
                        
                        cv2.putText(annotated_frame, f"OVERLOADED ({riders_on_bike})", (cx - 60, cy - 80), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                # --------------------------------------------------------
                # B. SEATBELT DETECTION (Cars/Trucks Only - Class IDs 2, 7)
                # --------------------------------------------------------
                if class_id in [2, 7] and seatbelt_model is not None and track_id not in logged_seatbelt_violations and frame_count % 4 == 0:
                    if y2 > y1 and x2 > x1:
                        car_crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                        
                        if car_crop.size > 0:
                            crop_h, crop_w = car_crop.shape[:2]
                            windshield_crop = car_crop[0:int(crop_h * 0.55), 0:crop_w]
                            
                            if windshield_crop.size > 0:
                                s_results = seatbelt_model.predict(windshield_crop, verbose=False, conf=0.50, imgsz=320)
                                
                                no_belt_detected = False
                                for sr in s_results:
                                    if sr.boxes:
                                        for s_cls in sr.boxes.cls:
                                            class_name = sr.names[int(s_cls)].lower()
                                            if "no" in class_name or "without" in class_name or "unbelt" in class_name:
                                                no_belt_detected = True
                                                break
                                
                                if no_belt_detected:
                                    logged_seatbelt_violations.add(track_id)
                                    
                                    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                    photo_path = f"violations_evidence/noseatbelt_id{track_id}.jpg"
                                    
                                    cv2.imwrite(photo_path, car_crop) 
                                    
                                    plate_text = "UNREADABLE"
                                    ocr_results = reader.readtext(car_crop, detail=0)
                                    for text in ocr_results:
                                        clean_text = ''.join(e for e in text if e.isalnum()).upper()
                                        if len(clean_text) >= 4:
                                            plate_text = clean_text
                                            break
                                    
                                    with open("violation_log.csv", mode="a", newline="") as file:
                                        writer = csv.writer(file)
                                        writer.writerow([now, track_id, "No Seatbelt", "N/A", plate_text, photo_path])
                                        print(f"⚠️ NO SEATBELT: ID {track_id} | Plate: {plate_text}")
                                    
                                    caption = f"⚠️ NO SEATBELT VIOLATION ⚠️\nVehicle ID: {track_id}\nPlate: {plate_text}"
                                    threading.Thread(target=send_telegram_alert, args=(photo_path, caption)).start()
                                    
                                    cv2.putText(annotated_frame, "NO SEATBELT", (cx - 50, cy - 60), 
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

                # --------------------------------------------------------
                # C. WRONG-WAY DETECTION
                # Short clips are not reliable enough for lane-direction inference.
                # Keep the module active only for videos >= 20 seconds.
                # --------------------------------------------------------
                if cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(fps, 1) >= 20 and class_id in [2, 3, 5, 7] and track_id not in start_y_coords:
                    start_y_coords[track_id] = cy
                    
                if cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(fps, 1) >= 20 and class_id in [2, 3, 5, 7] and track_id in start_y_coords and abs(cy - start_y_coords[track_id]) > 40:
                    delta_y = cy - start_y_coords[track_id]
                    is_wrong_way = False
                    
                    if cx < LANE_DIVIDER_X:
                        if delta_y > 0: 
                            is_wrong_way = True
                    else:
                        if delta_y < 0: 
                            is_wrong_way = True

                    if is_wrong_way and track_id not in wrong_way_violators:
                        wrong_way_violators.add(track_id)
                        logged_violations.add(track_id) 
                        
                        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        car_crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                        photo_path = f"violations_evidence/wrongway_id{track_id}.jpg"
                        plate_text = "UNREADABLE"
                        
                        if car_crop.size > 0:
                            cv2.imwrite(photo_path, car_crop)
                            ocr_results = reader.readtext(car_crop, detail=0)
                            for text in ocr_results:
                                clean_text = ''.join(e for e in text if e.isalnum()).upper()
                                if len(clean_text) >= 4:
                                    plate_text = clean_text
                                    break
                        
                        with open("violation_log.csv", mode="a", newline="") as file:
                            writer = csv.writer(file)
                            writer.writerow([now, track_id, "Wrong Way", "N/A", plate_text, photo_path])
                            print(f"⚠️ WRONG WAY: ID {track_id} | Plate: {plate_text}")
                        
                        caption = f"⚠️ WRONG-WAY VIOLATION ⚠️\nVehicle ID: {track_id}\nPlate: {plate_text}"
                        threading.Thread(target=send_telegram_alert, args=(photo_path, caption)).start()
                
                if track_id in wrong_way_violators:
                     cv2.putText(annotated_frame, "WRONG WAY", (cx - 40, cy - 40), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                # --------------------------------------------------------
                # D. BIDIRECTIONAL SPEED TRAP
                # For the newly downloaded ~12-second clip, speed is deliberately
                # not estimated because there is not enough temporal distance for
                # a trustworthy km/h calculation. Longer clips use the calibrated
                # two-line measurement below.
                # --------------------------------------------------------
                video_duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(fps, 1)
                if video_duration >= 20 and class_id in [2, 3, 5, 7]:
                    if cx < LANE_DIVIDER_X:
                        if cy < LINE_2_Y and track_id not in entry_frames:
                            if start_y_coords.get(track_id, cy) > LINE_2_Y:
                                entry_frames[track_id] = frame_count
                        if cy < LINE_1_Y and track_id in entry_frames and track_id not in calculated_speeds:
                            frames_elapsed = frame_count - entry_frames[track_id]
                            time_seconds = frames_elapsed / fps
                            if time_seconds > 0 and frames_elapsed >= 15:
                                speed_kmh = (KNOWN_DISTANCE_METERS / time_seconds) * 3.6
                                if MIN_SPEED_KMH <= speed_kmh <= MAX_SPEED_KMH:
                                    calculated_speeds[track_id] = int(speed_kmh)
                    else:
                        if cy > LINE_1_Y and track_id not in entry_frames:
                            if start_y_coords.get(track_id, cy) < LINE_1_Y:
                                entry_frames[track_id] = frame_count
                        if cy > LINE_2_Y and track_id in entry_frames and track_id not in calculated_speeds:
                            frames_elapsed = frame_count - entry_frames[track_id]
                            time_seconds = frames_elapsed / fps
                            if time_seconds > 0 and frames_elapsed >= 15:
                                speed_kmh = (KNOWN_DISTANCE_METERS / time_seconds) * 3.6
                                if MIN_SPEED_KMH <= speed_kmh <= MAX_SPEED_KMH:
                                    calculated_speeds[track_id] = int(speed_kmh)

                if track_id in calculated_speeds and track_id not in wrong_way_violators:
                    speed = calculated_speeds[track_id]
                    if speed > SPEED_LIMIT:
                        color = (0, 0, 255) 
                        if track_id not in logged_violations:
                            logged_violations.add(track_id)
                            speeding_violators.add(track_id)
                            
                            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            car_crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                            photo_path = f"violations_evidence/speeder_id{track_id}.jpg"
                            plate_text = "UNREADABLE" 
                            
                            if car_crop.size > 0: 
                                cv2.imwrite(photo_path, car_crop)
                                ocr_results = reader.readtext(car_crop, detail=0) 
                                for text in ocr_results:
                                    clean_text = ''.join(e for e in text if e.isalnum()).upper()
                                    if len(clean_text) >= 4:
                                        plate_text = clean_text
                                        break
                            
                            with open("violation_log.csv", mode="a", newline="") as file:
                                writer = csv.writer(file)
                                writer.writerow([now, track_id, "Speeding", f"{speed} km/h", plate_text, photo_path])
                                print(f"🚨 SPEEDING: ID {track_id} | Speed: {speed} km/h | Plate: {plate_text}")
                            
                            caption = f"🚨 SPEEDING VIOLATION 🚨\nVehicle ID: {track_id}\nSpeed: {speed} km/h\nPlate: {plate_text}"
                            threading.Thread(target=send_telegram_alert, args=(photo_path, caption)).start()
                    else:
                        color = (0, 255, 0) 
                    
                    cv2.putText(annotated_frame, f"{speed} km/h", (cx, cy - 20), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # --------------------------------------------------------
    # E. RENDER UI ELEMENTS
    # --------------------------------------------------------
    cv2.line(annotated_frame, (0, LINE_1_Y), (frame_width, LINE_1_Y), (0, 255, 255), 2) 
    cv2.line(annotated_frame, (0, LINE_2_Y), (frame_width, LINE_2_Y), (0, 0, 255), 2)   
    
    for i in range(0, frame_height, 40):
        cv2.line(annotated_frame, (LANE_DIVIDER_X, i), (LANE_DIVIDER_X, i + 20), (255, 255, 255), 2)

    # --------------------------------------------------------
    # LARGE LIVE COLLEGE PRESENTATION MODE
    # --------------------------------------------------------
    CANVAS_W = 1280
    CANVAS_H = 720

    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    canvas[:] = (8, 12, 20)

    # Header
    cv2.rectangle(canvas, (0, 0), (CANVAS_W, 62), (15, 23, 42), -1)
    cv2.putText(
        canvas, "AI SMART TRAFFIC MONITORING SYSTEM",
        (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.92,
        (255, 255, 255), 2, cv2.LINE_AA
    )
    cv2.putText(
        canvas, "● LIVE",
        (CANVAS_W - 110, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.70,
        (0, 255, 100), 2, cv2.LINE_AA
    )

    # --------------------------------------------------------
    # ADAPTIVE VIDEO SIZE
    # Landscape CCTV videos get a large center area.
    # Portrait videos retain the previous compact center layout.
    # --------------------------------------------------------
    video_top = 78
    video_bottom = CANVAS_H - 38
    video_max_h = video_bottom - video_top

    src_h, src_w = annotated_frame.shape[:2]
    is_landscape = src_w >= src_h

    if is_landscape:
        video_max_w = 850
    else:
        video_max_w = 470

    scale = min(video_max_w / src_w, video_max_h / src_h)
    display_w = max(1, int(src_w * scale))
    display_h = max(1, int(src_h * scale))

    live_frame = cv2.resize(
        annotated_frame,
        (display_w, display_h),
        interpolation=cv2.INTER_AREA
    )

    # Side panels remain outside the landscape video.
    if is_landscape:
        video_x = 215
        panel_x1, panel_x2 = 18, 195
        right_x1, right_x2 = 1085, 1262
        panel_y1, panel_y2 = 92, 635
    else:
        video_x = (CANVAS_W - display_w) // 2
        panel_x1, panel_x2 = 18, 205
        right_x1, right_x2 = 1075, 1262
        panel_y1, panel_y2 = 92, 635

    video_y = video_top + (video_max_h - display_h) // 2

    # Safety: center the video if the calculated position would overflow.
    if video_x + display_w > CANVAS_W - 5:
        video_x = max(210, CANVAS_W - display_w - 210)

    cv2.rectangle(
        canvas,
        (video_x - 4, video_y - 4),
        (video_x + display_w + 4, video_y + display_h + 4),
        (90, 115, 145), 2
    )

    canvas[
        video_y:video_y + display_h,
        video_x:video_x + display_w
    ] = live_frame

    # --------------------------------------------------------
    # LEFT LIVE STATUS PANEL
    # --------------------------------------------------------
    cv2.rectangle(
        canvas, (panel_x1, panel_y1), (panel_x2, panel_y2),
        (20, 28, 43), -1
    )
    cv2.rectangle(
        canvas, (panel_x1, panel_y1), (panel_x2, panel_y2),
        (55, 70, 95), 1
    )

    cv2.putText(
        canvas, "LIVE STATUS", (panel_x1 + 16, panel_y1 + 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA
    )

    # Count UNIQUE violations, not every frame.
    status_items = [
        ("Helmet", len(logged_helmet_violations)),
        ("Seatbelt", len(logged_seatbelt_violations)),
        ("Overload", len(logged_overload_violations)),
        ("Wrong Way", len(wrong_way_violators)),
        ("Speeding", len(speeding_violators)),
    ]

    y = panel_y1 + 76
    for label, value in status_items:
        cv2.putText(
            canvas, label, (panel_x1 + 16, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 202, 218), 1, cv2.LINE_AA
        )
        cv2.putText(
            canvas, str(value), (panel_x2 - 38, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA
        )
        y += 62

    cv2.line(
        canvas, (panel_x1 + 14, y - 28),
        (panel_x2 - 14, y - 28), (60, 75, 100), 1
    )

    cv2.putText(
        canvas, "Frames", (panel_x1 + 16, y + 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 202, 218), 1, cv2.LINE_AA
    )
    cv2.putText(
        canvas, str(frame_count), (panel_x2 - 62, y + 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA
    )

    # --------------------------------------------------------
    # RIGHT AI MODULES PANEL
    # --------------------------------------------------------
    cv2.rectangle(
        canvas, (right_x1, panel_y1), (right_x2, panel_y2),
        (20, 28, 43), -1
    )
    cv2.rectangle(
        canvas, (right_x1, panel_y1), (right_x2, panel_y2),
        (55, 70, 95), 1
    )

    cv2.putText(
        canvas, "AI MODULES", (right_x1 + 14, panel_y1 + 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA
    )

    modules = [
        "YOLO Detection",
        "Vehicle Tracking",
        "Helmet Detection",
        "Seatbelt Detection",
        "Wrong-Way Detection",
        "Speed Detection",
        "License Plate OCR",
    ]

    y = panel_y1 + 70
    for module in modules:
        cv2.circle(canvas, (right_x1 + 17, y - 4), 4, (0, 220, 100), -1)
        cv2.putText(
            canvas, module, (right_x1 + 29, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.34, (210, 220, 235), 1, cv2.LINE_AA
        )
        y += 48

    # Footer
    cv2.rectangle(
        canvas, (0, CANVAS_H - 30), (CANVAS_W, CANVAS_H),
        (15, 23, 42), -1
    )
    cv2.putText(
        canvas,
        "Q: Stop   |   F: Fullscreen / Windowed   |   LIVE AI ANALYSIS",
        (25, CANVAS_H - 9),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42,
        (190, 205, 225), 1, cv2.LINE_AA
    )

    if cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(fps, 1) < 20:
        cv2.putText(canvas, "Speed/Direction: waiting for longer calibrated footage",
                    (270, CANVAS_H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (190, 205, 225), 1, cv2.LINE_AA)

    cv2.imshow(WINDOW_NAME, canvas)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        print("Stopping Smart Traffic Monitor...")
        break

    if key == ord("f"):
        current_mode = cv2.getWindowProperty(
            WINDOW_NAME,
            cv2.WND_PROP_FULLSCREEN
        )

        if current_mode == cv2.WINDOW_FULLSCREEN:
            cv2.setWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_NORMAL
            )
        else:
            cv2.setWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN
            )

cap.release()
cv2.destroyAllWindows()