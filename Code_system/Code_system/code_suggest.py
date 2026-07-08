import os
import time
import subprocess
import gc
import threading
import queue
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
from picamera2 import Picamera2
import board
import busio
import adafruit_ssd1306

# ================= CẤU HÌNH CHÍNH =================
PATH_MODEL = "/home/raspi4/yolov8s.onnx"
PATH_LABEL = "/home/raspi4/label.txt"
TEXT_OUTPUT_PATH = "/home/raspi4/recognized_text.txt"
MODEL_SIZE = 416
SHOW_WINDOW = False

# CẤU HÌNH CAMERA/CPU
CAMERA_WIDTH = 480 #640
CAMERA_HEIGHT = 360 #480
CAMERA_FORMAT = "RGB888"
INFER_EVERY_N = 3
DISPLAY_EVERY_N = 1
DISPLAY_WIDTH = 480
DISPLAY_HEIGHT = 360
PRINT_INTERVAL = 0.5
OLED_INTERVAL = 0.25
ONNX_INTRA_THREADS = 4
ONNX_INTER_THREADS = 1
ROTATE_180 = False
DRAW_DETECTION_BOX = True

# CẤU HÌNH NHẬN DIỆN
CONF_THRESHOLD = 0.35
SPECIAL_DETECT_THRESHOLD = 0.20
NMS_THRESHOLD = 0.5
NO_ACTION_LABELS = ["nothing", "unknown", "none", "background", "no_sign", "nosign"]

# CẤU HÌNH GHÉP CHỮ
WORD_CONF_THRESHOLD = 70.0
SPECIAL_LABELS = ["space", "spacebar", "space_bar", "space bar", "space-bar", "delete", "del", "backspace"]
SPECIAL_WORD_CONF_THRESHOLD = 50.0
STABLE_SECONDS = 0.03 #0.05
SPECIAL_STABLE_SECONDS = 0.0
RESET_SECONDS = 0.1
WORD_MAX_LEN = 32

# CẤU HÌNH GỢI Ý CHỮ
# Ví dụ gõ "HAN" sẽ gợi ý "HA NOI" vì cùng prefix sau khi bỏ khoảng trắng.
SUGGESTION_MIN_CHARS = 2
OLED_LINE_CHARS = 21
SUGGESTION_SCROLL_SECONDS = 0.35
SUGGESTION_WORDS = [
    "HA NOI",
    "HA GIANG",
    "HA NAM",
    "HA TINH",
    "HAI PHONG",
    "HO CHI MINH",
    "DA NANG",
    "HUE",
    "CAN THO",
    "AN GIANG",
    "BAC NINH",
    "CA MAU",
    "CAO BANG",
    "DAK LAK",
    "DIEN BIEN",
    "DONG NAI",
    "DONG THAP",
    "GIA LAI",
    "KHANH HOA",
    "LAI CHAU",
    "LAM DONG",
    "LANG SON",
    "LAO CAI",
    "NGHE AN",
    "NINH BINH",
    "PHU THO",
    "QUANG NGAI",
    "QUANG NINH",
    "QUANG TRI",
    "SON LA",
    "TAY NINH",
    "THAI NGUYEN",
    "THANH HOA",
    "TUYEN QUANG",
    "VINH LONG",
    # Universities in Da Nang
    "BACH KHOA",
    "SU PHAM",
    "KINH TE",
    "Y DUOC",
    "NGOAI NGU",
    "DUY TAN",
    "KIEN TRUC",
    "FPT",
    "VIET HAN ",
]

# THREAD + QUEUE
stop_event = threading.Event()
frame_queue = queue.Queue(maxsize=1)
infer_queue = queue.Queue(maxsize=1)
result_lock = threading.Lock()
latest_result = {"label":"nothing","score":0.0,"box":None,"last_infer_time":0.0}


# OLED
oled = None
font = ImageFont.load_default()

def init_oled():
    global oled
    try:
        i2c = busio.I2C(board.SCL, board.SDA)
        oled = adafruit_ssd1306.SSD1306_I2C(128, 64, i2c)
        oled.fill(0)
        oled.show()
        print("OLED OK")
    except Exception as e:
        oled = None
        print(f"Không khởi tạo được OLED: {e}")

def update_oled(line1, line2="", line3=""):
    if oled is None:
        return
    try:
        oled.fill(0)
        img_oled = Image.new("1", (oled.width, oled.height))
        draw = ImageDraw.Draw(img_oled)
        draw.text((0,0), str(line1)[:21], font=font, fill=255)
        draw.text((0,21), str(line2)[:21], font=font, fill=255)
        draw.text((0,42), str(line3)[:21], font=font, fill=255)
        oled.image(img_oled)
        oled.show()
    except Exception as e:
        print(f"Lỗi OLED: {e}")

def oled_text_view(text):
    return str(text).replace(" ", "_")

def normalize_suggestion_key(text):
    return "".join(ch for ch in str(text).upper() if ch.isalnum())

def get_current_typing_prefix(text):
    raw_text = str(text)
    current_part = raw_text.split(" ")[-1]
    prefix = normalize_suggestion_key(current_part)

    if len(prefix) >= SUGGESTION_MIN_CHARS:
        return prefix

    # Ho tro truong hop nguoi dung bieu dien tung chu cai co khoang trang:
    # "H A N" van duoc gom thanh "HAN" de goi y "HA NOI".
    max_key_len = max(len(normalize_suggestion_key(word)) for word in SUGGESTION_WORDS)
    compact_tail = []
    for ch in reversed(raw_text):
        if ch.isalnum():
            compact_tail.append(ch)
        elif ch != " ":
            break
        if len(compact_tail) >= max_key_len:
            break

    return normalize_suggestion_key("".join(reversed(compact_tail)))

def get_word_suggestions(text):
    prefix = get_current_typing_prefix(text)
    if len(prefix) < SUGGESTION_MIN_CHARS:
        return []

    suggestions = []
    for word in SUGGESTION_WORDS:
        if normalize_suggestion_key(word).startswith(prefix):
            suggestions.append(word)

    return suggestions

def format_suggestions_for_display(suggestions):
    if not suggestions:
        return ""
    return "G:" + ", ".join(suggestions)

def format_suggestion_for_oled(suggestions, now=None):
    if not suggestions:
        return ""
    if now is None:
        now = time.time()

    text = "SUG:" + " | ".join(suggestions)
    if len(text) <= OLED_LINE_CHARS:
        return text

    scroll_text = text + "   "
    start = int(now / SUGGESTION_SCROLL_SECONDS) % len(scroll_text)
    loop_text = scroll_text + scroll_text
    return loop_text[start:start + OLED_LINE_CHARS]

def find_typed_tail_start(text, prefix):
    need = len(prefix)
    found = 0

    for i in range(len(text) - 1, -1, -1):
        ch = text[i]
        if ch.isalnum():
            found += 1
        elif ch != " ":
            return i + 1

        if found >= need:
            return i

    return 0

def replace_typed_tail_with_suggestion(text, prefix, suggestion):
    start = find_typed_tail_start(text, prefix)
    before = text[:start].rstrip()

    if before:
        return f"{before} {suggestion}"

    return suggestion

# LOAD MODEL ONNX
print("Đang load model ONNX...")
session_options = ort.SessionOptions()
session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session_options.intra_op_num_threads = ONNX_INTRA_THREADS
session_options.inter_op_num_threads = ONNX_INTER_THREADS
session = ort.InferenceSession(PATH_MODEL, sess_options=session_options, providers=["CPUExecutionProvider"])
input_info = session.get_inputs()[0]
input_name = input_info.name
input_shape = input_info.shape
with open(PATH_LABEL, "r", encoding="utf-8") as f:
    labels = [line.strip() for line in f.readlines() if line.strip()]
print("Model OK")

# Hàm put_latest
def put_latest(q, item):
    try:
        if q.full():
            q.get_nowait()
        q.put_nowait(item)
    except Exception:
        pass

# ============================================================
# HÀM QUEUE: LUÔN GIỮ FRAME MỚI NHẤT, BỎ FRAME CŨ
# ============================================================
def put_latest(q, item):
    try:
        if q.full():
            q.get_nowait()
        q.put_nowait(item)
    except Exception:
        pass

# ============================================================
# TIỀN XỬ LÝ ẢNH
# ============================================================
def preprocess(frame_rgb):
    h, w = frame_rgb.shape[:2]

    scale = min(MODEL_SIZE / w, MODEL_SIZE / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = MODEL_SIZE - new_w
    pad_h = MODEL_SIZE - new_h

    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    img_array = padded.astype(np.float32) / 255.0
    img_array = np.transpose(img_array, (2, 0, 1))
    input_batch = np.expand_dims(img_array, axis=0).astype(np.float32)

    meta = {
        "scale": scale,
        "left": left,
        "top": top,
        "orig_w": w,
        "orig_h": h
    }

    return input_batch, meta

# ============================================================
# XỬ LÝ YOLO OUTPUT
# ============================================================
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def xywh_to_xyxy(box):
    x, y, w, h = box
    return [
        float(x - w / 2),
        float(y - h / 2),
        float(x + w / 2),
        float(y + h / 2)
    ]

def scale_box_to_camera(box, meta):
    x1, y1, x2, y2 = box

    x1 = (x1 - meta["left"]) / meta["scale"]
    x2 = (x2 - meta["left"]) / meta["scale"]
    y1 = (y1 - meta["top"]) / meta["scale"]
    y2 = (y2 - meta["top"]) / meta["scale"]

    x1 = int(max(0, min(meta["orig_w"] - 1, x1)))
    x2 = int(max(0, min(meta["orig_w"] - 1, x2)))
    y1 = int(max(0, min(meta["orig_h"] - 1, y1)))
    y2 = int(max(0, min(meta["orig_h"] - 1, y2)))

    return [x1, y1, x2, y2]

def nms_fast(boxes, scores, threshold=0.45):
    if len(boxes) == 0:
        return []

    cv_boxes = []
    for x1, y1, x2, y2 in boxes:
        cv_boxes.append([int(x1), int(y1), int(max(1, x2 - x1)), int(max(1, y2 - y1))])

    indices = cv2.dnn.NMSBoxes(
        cv_boxes,
        [float(s) for s in scores],
        score_threshold=0.0,
        nms_threshold=threshold
    )

    if indices is None or len(indices) == 0:
        return []

    return np.array(indices).reshape(-1).tolist()

printed_output_shape = False

def predict(frame_rgb):
    global printed_output_shape

    input_batch, meta = preprocess(frame_rgb)
    outputs = session.run(None, {input_name: input_batch})
    output = outputs[0]

    if not printed_output_shape:
        print("Raw output shape:", output.shape)
        printed_output_shape = True

    output = np.squeeze(output)
    num_classes = len(labels)

    if output.ndim != 2:
        raise ValueError(f"Output shape không hỗ trợ: {output.shape}")

    expected_dim_1 = 4 + num_classes
    expected_dim_2 = 5 + num_classes

    if output.shape[0] in [expected_dim_1, expected_dim_2]:
        pred = output.T
    elif output.shape[1] in [expected_dim_1, expected_dim_2]:
        pred = output
    else:
        raise ValueError(
            f"Không nhận dạng được output shape: {output.shape}, "
            f"expected {expected_dim_1} hoặc {expected_dim_2}"
        )

    boxes = []
    scores = []
    class_ids = []
    for det in pred:
        if len(det) == expected_dim_1:
            box = det[0:4]
            objectness = 1.0
            class_scores = det[4:4 + num_classes]
        else:
            box = det[0:4]
            objectness = det[4]
            class_scores = det[5:5 + num_classes]

        if np.max(class_scores) > 1.0 or np.min(class_scores) < 0.0:
            class_scores = sigmoid(class_scores)

        if objectness > 1.0 or objectness < 0.0:
            objectness = sigmoid(objectness)

        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id] * objectness)

        label_key = labels[class_id].strip().lower() if class_id < len(labels) else f"class_{class_id}"

        # Không cho class nothing/unknown/background đè lên Space hoặc chữ thật.
        # Khi không có ký hiệu thật, hàm predict() vẫn tự trả về "nothing" ở cuối.
        if label_key in NO_ACTION_LABELS:
            continue

        # Space/Delete dùng ngưỡng riêng thấp hơn chữ thường.
        # Ví dụ label.txt có "Space" thì strip().lower() sẽ thành "space".
        if label_key in SPECIAL_LABELS:
            detect_threshold = SPECIAL_DETECT_THRESHOLD
        else:
            detect_threshold = CONF_THRESHOLD

        # Nếu confidence quá thấp thì bỏ sớm để giảm số box cần NMS.
        if confidence < detect_threshold:
            continue

        xyxy_model = xywh_to_xyxy(box)
        xyxy_camera = scale_box_to_camera(xyxy_model, meta)

        boxes.append(xyxy_camera)
        scores.append(confidence)
        class_ids.append(class_id)

    if not boxes:
        return "nothing", 0.0, None

    keep = nms_fast(boxes, scores, NMS_THRESHOLD)
    if not keep:
        return "nothing", 0.0, None

    best_i = keep[0]
    best_class_id = class_ids[best_i]
    best_score = scores[best_i] * 100.0
    best_box = boxes[best_i]

    label = labels[best_class_id] if best_class_id < len(labels) else f"class_{best_class_id}"

    return label, best_score, best_box

# ============================================================
# GHÉP CHỮ THÀNH TỪ
# ============================================================
word_text = ""
candidate_label = None
candidate_since = 0
locked_label = None
nothing_since = None
word_lock = threading.Lock()

def save_word_to_file():
    try:
        with open(TEXT_OUTPUT_PATH, "w", encoding="utf-8") as f:
            f.write(word_text)
    except Exception as e:
        print(f"Lỗi lưu text: {e}")

def normalize_label(label):
    if label is None:
        return "nothing"

    label = str(label).strip()
    if label == "":
        return "nothing"

    return label.lower()

def is_space_label(key):
    return key in ["space", "spacebar", "space_bar", "space bar", "space-bar"]

def is_delete_label(key):
    return key in ["delete", "del", "backspace"]

def apply_label_to_word(label):
    global word_text

    key = normalize_label(label)

    if key == "nothing":
        return None

    with word_lock:
        if is_space_label(key):
            word_text += " "
            word_text = word_text[-WORD_MAX_LEN:]
            save_word_to_file()
            return "SPACE"

        if is_delete_label(key):
            if len(word_text) > 0:
                word_text = word_text[:-1]
            save_word_to_file()
            return "DELETE"

        if key in ["unknown", "none", "background", "no_sign", "nosign"]:
            return None

        added = key.upper()
        word_text += added
        word_text = word_text[-WORD_MAX_LEN:]
        save_word_to_file()
        return added

def update_word_builder(label, score):
    global candidate_label, candidate_since
    global locked_label, nothing_since

    now = time.time()
    label = normalize_label(label)

    is_special_command = is_space_label(label) or is_delete_label(label)
    required_conf = SPECIAL_WORD_CONF_THRESHOLD if is_special_command else WORD_CONF_THRESHOLD

    if label == "nothing" or score < required_conf:
        if nothing_since is None:
            nothing_since = now

        if now - nothing_since >= RESET_SECONDS:
            candidate_label = None
            candidate_since = 0
            locked_label = None

        return word_text, None

    nothing_since = None

    if is_special_command:
        if label != locked_label:
            added = apply_label_to_word(label)
            locked_label = label
            candidate_label = label
            candidate_since = now
            return word_text, added
        return word_text, None

    if label != candidate_label:
        candidate_label = label
        candidate_since = now
        return word_text, None

    stable_time = now - candidate_since
    required_stable = SPECIAL_STABLE_SECONDS if label in SPECIAL_LABELS else STABLE_SECONDS

    if stable_time >= required_stable:
        if label != locked_label:
            added = apply_label_to_word(label)
            locked_label = label
            return word_text, added

    return word_text, None

def clear_text():
    global word_text
    with word_lock:
        word_text = ""
        save_word_to_file()
    print("Đã xóa toàn bộ text")

def auto_accept_suggestion_if_ready():
    global word_text

    with word_lock:
        prefix = get_current_typing_prefix(word_text)
        if len(prefix) < SUGGESTION_MIN_CHARS:
            return None

        suggestions = get_word_suggestions(word_text)
        if not suggestions:
            return None

        exact_matches = [
            word for word in suggestions
            if normalize_suggestion_key(word) == prefix
        ]

        if exact_matches:
            selected = exact_matches[0]
        elif len(suggestions) == 1:
            selected = suggestions[0]
        else:
            return None

        new_text = replace_typed_tail_with_suggestion(word_text, prefix, selected)
        if new_text == word_text:
            return None

        word_text = new_text[-WORD_MAX_LEN:]
        save_word_to_file()
        return selected

# ============================================================
# HIỂN THỊ FRAME
# ============================================================
def draw_result_on_frame(frame_rgb, label, score, current_word, box=None):
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    # Detection box thật. Nếu muốn bỏ hết box, đổi DRAW_DETECTION_BOX = False.
    if DRAW_DETECTION_BOX and box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.rectangle(frame_bgr, (0, 0), (CAMERA_WIDTH, 135), (0, 0, 0), -1)

    cv2.putText(
        frame_bgr,
        f"Sign: {label} {score:.1f}%",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame_bgr,
        f"Text: {oled_text_view(current_word)}",
        (10, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2
    )

    suggestion_text = format_suggestions_for_display(get_word_suggestions(current_word))
    if suggestion_text:
        cv2.putText(
            frame_bgr,
            suggestion_text,
            (10, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2
        )

    return frame_bgr

# ============================================================
# THREAD HIỂN THỊ OPENCV
# ============================================================
def display_loop():
    cv2.namedWindow("Sign Language AI", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Sign Language AI", DISPLAY_WIDTH, DISPLAY_HEIGHT)

    while not stop_event.is_set():
        try:
            frame_show = frame_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        frame_show = cv2.resize(frame_show, (DISPLAY_WIDTH, DISPLAY_HEIGHT), interpolation=cv2.INTER_AREA)
        cv2.imshow("Sign Language AI", frame_show)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            stop_event.set()
            break

        if key == ord("c"):
            clear_text()

    try:
        cv2.destroyAllWindows()
    except Exception:
        pass

# ============================================================
# THREAD AI INFERENCE
# ============================================================
def inference_loop():
    global latest_result

    last_print = 0
    last_oled = 0
    last_display_text = ""
    last_action = ""

    while not stop_event.is_set():
        try:
            frame_rgb = infer_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        try:
            label, score, box = predict(frame_rgb)
            current_word, added = update_word_builder(label, score)
            now = time.time()

            if added and added not in ["SPACE", "DELETE", "CLEAR"]:
                accepted_suggestion = auto_accept_suggestion_if_ready()
                if accepted_suggestion:
                    with word_lock:
                        current_word = word_text
                    added = f"AUTO {accepted_suggestion}"

            if added:
                last_action = added

            with result_lock:
                latest_result = {
                    "label": label,
                    "score": score,
                    "box": box,
                    "last_infer_time": now,
                }

            if added or current_word != last_display_text or now - last_oled >= OLED_INTERVAL:
                visible_text = oled_text_view(current_word[-19:])
                suggest_line = format_suggestion_for_oled(get_word_suggestions(current_word), now)

                if last_action in ["SPACE", "DELETE", "CLEAR"]:
                    text_line = f"{last_action} T:{oled_text_view(current_word[-12:])}"
                else:
                    text_line = f"T:{visible_text}"

                update_oled(f"{label} {score:.0f}%", text_line, suggest_line)

                last_display_text = current_word
                last_oled = now

                if added not in ["SPACE", "DELETE"]:
                    last_action = ""

            if now - last_print >= PRINT_INTERVAL:
                if added:
                    print(f"Đã xử lý: {added} | Text: {repr(current_word)}")

                print(
                    f"Kết quả: {label} ({score:.1f}%) | "
                    f"Text: {repr(current_word)} | "
                    f"Suggest: {get_word_suggestions(current_word)}"
                )
                last_print = now

        except Exception as e:
            print("Lỗi inference:", e)
            update_oled("AI Error", str(e)[:18], f"T:{oled_text_view(word_text[-19:])}")
# RESET CAMERA
# ============================================================
def reset_camera_resources():
    print("Đang reset camera resources...")

    processes = [
        "libcamera",
        "rpicam",
        "libcamera-hello",
        "rpicam-hello",
        "libcamera-still",
        "rpicam-still",
        "libcamera-vid",
        "rpicam-vid"
    ]

    for name in processes:
        try:
            subprocess.run(
                ["pkill", "-f", name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1
            )
        except Exception:
            pass

    gc.collect()
    time.sleep(2)
    print("Reset camera resources xong.")

def close_camera_clean(picam2):
    if picam2 is None:
        return

    print("Đang đóng camera sạch...")

    try:
        picam2.stop()
        print("Đã stop camera.")
    except Exception as e:
        print("Không thể stop camera:", e)

    time.sleep(0.5)

    try:
        picam2.close()
        print("Đã close camera.")
    except Exception as e:
        print("Không thể close camera:", e)

    try:
        del picam2
    except Exception:
        pass

    gc.collect()
    time.sleep(1)
    print("Đã reset camera sau khi chạy.")

# ============================================================
# MAIN CẬP NHẬT FPS + LATENCY
def main():
    init_oled()
    update_oled("Starting...", "CSI Camera", "")
    reset_camera_resources()
    picam2 = None
    import csv

    csv_file = open("fps_latency_log.csv", "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["timestamp", "fps_display", "fps_ai", "latency_ms", "label", "score"])

    try:
        print("Đang mở camera CSI...")
        picam2 = Picamera2()
        config = picam2.create_preview_configuration(main={"size":(CAMERA_WIDTH, CAMERA_HEIGHT), "format":CAMERA_FORMAT})
        picam2.configure(config)
        picam2.start()
        time.sleep(1)
        print("Camera OK. Đang nhận dạng realtime...")
        update_oled("Camera OK", "AI running", "T:")

        infer_thread = threading.Thread(target=inference_loop, daemon=True)
        infer_thread.start()
        if SHOW_WINDOW:
            display_thread = threading.Thread(target=display_loop, daemon=True)
            display_thread.start()

        frame_count = 0
        display_frame_count = 0
        last_fps_time = time.time()
        prev_infer_time = None

        while not stop_event.is_set():
            frame_rgb = picam2.capture_array()
            if ROTATE_180:
                frame_rgb = cv2.rotate(frame_rgb, cv2.ROTATE_180)

            if frame_count % INFER_EVERY_N == 0:
                put_latest(infer_queue, frame_rgb.copy())

            with result_lock:
                label = latest_result.get("label","nothing")
                score = latest_result.get("score",0.0)
                infer_time = latest_result.get("last_infer_time", time.time())

            with word_lock:
                current_word = word_text

            if SHOW_WINDOW and frame_count % DISPLAY_EVERY_N == 0:
                frame_show = draw_result_on_frame(
                    frame_rgb,label,score,current_word,
                    latest_result.get("box",None)
                )
                put_latest(frame_queue, frame_show)

            # TÍNH FPS + LATENCY
            now = time.time()
            frame_count += 1
            display_frame_count += 1
            if now - last_fps_time >= 1.0:
                fps_display = display_frame_count / (now - last_fps_time)
                display_frame_count = 0
                last_fps_time = now
                if prev_infer_time is not None:
                    fps_ai = 1.0 / max(1e-6, infer_time - prev_infer_time)
                else:
                    fps_ai = 0.0
                prev_infer_time = infer_time
                latency = (now - infer_time) * 1000
                print(f"FPS hiển thị: {fps_display:.2f} | FPS AI: {fps_ai:.2f} | Độ trễ: {latency:.1f} ms | Label: {label} ({score:.1f}%)")
                # --- GHI VÀO CSV ---
                csv_writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), fps_display, fps_ai, latency, label, score])

    except KeyboardInterrupt:
        print("Đã dừng bằng Ctrl+C")
        print(f"Chuỗi cuối cùng: {repr(word_text)}")
    except Exception as e:
        print("Lỗi chương trình:", e)
        update_oled("Error", str(e)[:18], f"T:{oled_text_view(word_text[-19:])}")
    finally:
        

        stop_event.set()
        close_camera_clean(picam2)
        update_oled("Stopped","Final text",f"T:{oled_text_view(word_text[-19:])}")
        time.sleep(1)
        if oled:
            try:
                oled.fill(0)
                oled.show()
            except Exception:
                pass
        csv_file.close()
        print("Đã thoát chương trình.")

if __name__ == "__main__":
    main()
    

    

