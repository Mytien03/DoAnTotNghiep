from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64
import mediapipe as mp
from ultralytics import YOLO
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# THÊM MỚI
import time
import csv
import os
from datetime import datetime

app = Flask(__name__)

# --- KHỞI TẠO AI ---
yolo_model = YOLO(r'D:\pbl5\k-neural-api\A_DATN\best.pt')
base_options = python.BaseOptions(
    model_asset_path=r'D:\pbl5\k-neural-api\A_DATN\hand_landmarker.task'
)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# THÊM MỚI: file lưu số liệu thời gian thực
METRICS_PATH = r'D:\pbl5\k-neural-api\A_DATN\realtime_metrics.csv'


# --- BỘ TỪ ĐIỂN NGỮ CẢNH ---
CONTEXT_VOCABS = {
    "basic": [],
    "airport": [
        "hello", "buy", "ticket", "passport", "flight", "gate",
        "luggage", "delay", "boarding", "restroom", "help", "cancel"
    ],
    "hospital": [
        "doctor", "nurse", "pain", "medicine", "help", "emergency", "water"
    ]
}


def get_suggestion(current_text, context="basic"):
    if not current_text or current_text[-1] == " ":
        return ""
    if context not in CONTEXT_VOCABS or not CONTEXT_VOCABS[context]:
        return ""

    last_word = current_text.split()[-1].lower()
    for word in CONTEXT_VOCABS[context]:
        if word.startswith(last_word) and word != last_word:
            return word[len(last_word):]
    return ""


# --- BIẾN TOÀN CỤC ---
output_text = ""
last_prediction = ""
last_added_char = ""
consecutive_frames = 0
no_hand_frames = 0


# =======================
# =======================
# THÊM MỚI: RESET LOG MỖI LẦN CHẠY SERVER
# =======================
RESET_METRICS_ON_START = True


def init_metrics_file():
    # Nếu muốn reset bảng mỗi lần chạy mới
    if RESET_METRICS_ON_START and os.path.exists(METRICS_PATH):
        os.remove(METRICS_PATH)

    with open(METRICS_PATH, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "time",
            "temp_char",
            "confidence",
            "locked_char",
            "context",
            "decode_time_ms",
            "hand_crop_time_ms",
            "inference_time_ms",
            "encode_time_ms",
            "server_time_ms",
            "fps_estimate"
        ])

def save_metrics(row):
    with open(METRICS_PATH, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


init_metrics_file()


def get_hand_crop(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = detector.detect(mp_image)

    if not result.hand_landmarks:
        return None, None

    h, w, _ = frame.shape
    xs = [int(lm.x * w) for lm in result.hand_landmarks[0]]
    ys = [int(lm.y * h) for lm in result.hand_landmarks[0]]

    x_min, x_max = max(0, min(xs) - 20), min(w, max(xs) + 20)
    y_min, y_max = max(0, min(ys) - 20), min(h, max(ys) + 20)

    return frame[y_min:y_max, x_min:x_max], (x_min, y_min, x_max, y_max)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/detect', methods=['POST'])
def detect():
    global output_text, last_prediction, last_added_char, consecutive_frames, no_hand_frames

    server_start = time.perf_counter()

    try:
        req_data = request.json
        data = req_data['image']

        # Nhận ngữ cảnh từ giao diện web gửi lên
        current_context = req_data.get('context', 'basic')

        # =======================
        # ĐO THỜI GIAN GIẢI MÃ ẢNH
        # =======================
        decode_start = time.perf_counter()

        encoded_data = data.split(',')[1]
        nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        decode_end = time.perf_counter()
        decode_time_ms = (decode_end - decode_start) * 1000

        # =======================
        # ĐO THỜI GIAN MEDIAPIPE CẮT TAY
        # =======================
        hand_crop_start = time.perf_counter()

        crop_img, bbox = get_hand_crop(frame)

        hand_crop_end = time.perf_counter()
        hand_crop_time_ms = (hand_crop_end - hand_crop_start) * 1000

        temp_char = ""
        locked_char = ""
        confidence = 0.0
        inference_time_ms = 0.0

        if crop_img is not None and crop_img.shape[0] > 0 and crop_img.shape[1] > 0:
            no_hand_frames = 0

            # =======================
            # ĐO THỜI GIAN YOLO SUY LUẬN
            # =======================
            inference_start = time.perf_counter()

            results = yolo_model.predict(crop_img, conf=0.70, verbose=True)

            inference_end = time.perf_counter()
            inference_time_ms = (inference_end - inference_start) * 1000

            if len(results[0].boxes) > 0:
                class_id = int(results[0].boxes.cls[0])
                temp_char = yolo_model.names[class_id]

                # Độ tin cậy %
                confidence = float(results[0].boxes.conf[0]) * 100
                # THÊM DÒNG NÀY ĐỂ KIỂM TRA TRỰC TIẾP
                print(f"==> KẾT QUẢ NHẬN DIỆN: {temp_char} ({confidence:.2f}%)")
                display_text = f"{temp_char} {confidence:.1f}%"

                cv2.rectangle(
                    frame,
                    (bbox[0], bbox[1]),
                    (bbox[2], bbox[3]),
                    (0, 255, 136),
                    2
                )

                cv2.putText(
                    frame,
                    display_text,
                    (bbox[0], bbox[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 136),
                    2
                )

                # --- XỬ LÝ KHÓA KÝ TỰ (LOCKING LOGIC) ---
                if temp_char and temp_char.lower() != 'nothing':  # Bỏ qua nếu là class 'nothing'
                    if temp_char != last_added_char:
                        if temp_char == last_prediction:
                            consecutive_frames += 1
                        else:
                            consecutive_frames = 0
                            last_prediction = temp_char

                        # 'space' hoặc 'delete' chỉ cần giữ 2 frames là kích hoạt
                        frames_to_lock = 2 if temp_char.lower() in ['space', 'delete'] else 3

                        if consecutive_frames >= frames_to_lock:
                            locked_char = temp_char

                            if temp_char.lower() == 'space':
                                output_text += " "
                            elif temp_char.lower() == 'delete':
                                if len(output_text) > 0:  # Kiểm tra chuỗi có ký tự mới xóa
                                    output_text = output_text[:-1]
                            else:
                                output_text += temp_char

                            last_added_char = temp_char
                            consecutive_frames = 0
                    else:
                        consecutive_frames = 0
                else:
                    # Nếu là class 'nothing' hoặc không bắt được chữ gì
                    last_added_char = ""
                    last_prediction = ""
                    consecutive_frames = 0

        else:
            last_added_char = ""
            consecutive_frames = 0
            no_hand_frames += 1
            #
            # # Tự động chốt gợi ý khi thả tay
            # if no_hand_frames == 4 and len(output_text) > 0 and output_text[-1] != " ":
            #     suggestion = get_suggestion(output_text, current_context)
            #     output_text += suggestion + " "

        # =======================
        # ĐO THỜI GIAN MÃ HÓA ẢNH TRẢ VỀ
        # =======================
        encode_start = time.perf_counter()

        _, buffer = cv2.imencode('.jpg', frame)
        frame_encoded = base64.b64encode(buffer).decode('utf-8')

        encode_end = time.perf_counter()
        encode_time_ms = (encode_end - encode_start) * 1000

        server_end = time.perf_counter()
        server_time_ms = (server_end - server_start) * 1000

        fps_estimate = 1000 / server_time_ms if server_time_ms > 0 else 0

        # =======================
        # LƯU LOG ĐỂ VIẾT CHƯƠNG 4.2
        # =======================
        save_metrics([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            temp_char,
            round(confidence, 2),
            locked_char,
            current_context,
            round(decode_time_ms, 2),
            round(hand_crop_time_ms, 2),
            round(inference_time_ms, 2),
            round(encode_time_ms, 2),
            round(server_time_ms, 2),
            round(fps_estimate, 2)
        ])

        return jsonify({
            'image': 'data:image/jpeg;base64,' + frame_encoded,
            'locked_char': locked_char,
            'current_text': output_text,
            'temp_char': temp_char,
            'suggestion': get_suggestion(output_text, current_context),

            # THÊM MỚI: trả số liệu thời gian thực cho index.html
            'confidence': round(confidence, 2),
            'decode_time_ms': round(decode_time_ms, 2),
            'hand_crop_time_ms': round(hand_crop_time_ms, 2),
            'inference_time_ms': round(inference_time_ms, 2),
            'encode_time_ms': round(encode_time_ms, 2),
            'server_time_ms': round(server_time_ms, 2),
            'fps_estimate': round(fps_estimate, 2)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/clear_data', methods=['POST'])
def clear_data():
    global output_text, last_added_char, last_prediction, consecutive_frames, no_hand_frames

    output_text = ""
    last_added_char = ""
    last_prediction = ""
    consecutive_frames = 0
    no_hand_frames = 0

    return jsonify({"status": "success"})


# =======================
# THÊM MỚI: XEM THỐNG KÊ TRUNG BÌNH
# =======================
@app.route('/metrics-summary', methods=['GET'])
def metrics_summary():
    if not os.path.exists(METRICS_PATH):
        return jsonify({"error": "No metrics file found"}), 404

    rows = []

    with open(METRICS_PATH, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if len(rows) == 0:
        return jsonify({"message": "No metrics data available"})

    def avg_float(column_name):
        values = []
        for row in rows:
            try:
                values.append(float(row[column_name]))
            except:
                pass

        if len(values) == 0:
            return 0

        return sum(values) / len(values)

    summary = {
        "total_frames": len(rows),
        "avg_decode_time_ms": round(avg_float("decode_time_ms"), 2),
        "avg_hand_crop_time_ms": round(avg_float("hand_crop_time_ms"), 2),
        "avg_inference_time_ms": round(avg_float("inference_time_ms"), 2),
        "avg_encode_time_ms": round(avg_float("encode_time_ms"), 2),
        "avg_server_time_ms": round(avg_float("server_time_ms"), 2),
        "avg_fps_estimate": round(avg_float("fps_estimate"), 2),
        "last_result": rows[-1]
    }

    return jsonify(summary)


# =======================
# THÊM MỚI: XÓA LOG ĐỂ TEST LẠI
# =======================
@app.route('/reset-metrics', methods=['GET'])
def reset_metrics():
    if os.path.exists(METRICS_PATH):
        os.remove(METRICS_PATH)

    init_metrics_file()

    return jsonify({"status": "Metrics reset successfully"})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000)