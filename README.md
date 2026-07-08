# Hệ thống nhận dạng ngôn ngữ ký hiệu thời gian thực

Đây là đồ án tốt nghiệp với đề tài **“Thiết kế hệ thống nhận dạng ngôn ngữ ký hiệu thời gian thực hỗ trợ giao tiếp cho người khiếm thính”**. Hệ thống sử dụng camera để thu nhận hình ảnh bàn tay, nhận dạng ký hiệu bằng mô hình YOLO, sau đó chuyển kết quả thành ký tự hoặc chuỗi văn bản và hiển thị cho người dùng qua giao diện web hoặc màn hình OLED trên Raspberry Pi.

## Tác giả

- Hoàng Thị Hương Giang - 21DTCLC4 - 106210183
- Đinh Thị Mỹ Tiên - 21DTCLC4 - 106210201

Trường Đại học Bách khoa - Đại học Đà Nẵng, Khoa Điện tử - Viễn thông.

## Mục tiêu đề tài

Hệ thống hướng đến việc hỗ trợ giao tiếp cho người khiếm thính bằng cách nhận dạng các ký hiệu tay theo thời gian thực. Phạm vi hiện tại tập trung vào bộ ký hiệu tĩnh của bảng chữ cái ASL, gồm các lớp từ `A` đến `Z`, cùng các lệnh đặc biệt như `space`, `delete` và lớp `nothing`.

## Tính năng chính

- Nhận dạng ký hiệu tay theo thời gian thực bằng YOLOv8s hoặc YOLO11s.
- Hỗ trợ 29 lớp: `A-Z`, `space`, `delete`, `nothing`.
- Ghép các ký tự nhận dạng được thành chuỗi văn bản.
- Lọc nhiễu bằng ngưỡng độ tin cậy và thời gian giữ ổn định ký hiệu.
- Hỗ trợ lệnh `space` để thêm khoảng trắng và `delete` để xóa ký tự cuối.
- Giao diện web Flask hiển thị camera, ký tự hiện tại, văn bản đã dịch, FPS, độ trễ và lịch sử hội thoại.
- Gợi ý từ theo ngữ cảnh trên bản web demo, ví dụ ngữ cảnh sân bay hoặc bệnh viện.
- Triển khai thử nghiệm trên Raspberry Pi 4 với camera CSI và màn hình OLED SSD1306.
- Ghi log hiệu năng vào file CSV để đánh giá FPS và latency.

## Cấu trúc thư mục

```text
DO_AN_TOT_NGHIEP_2026/
├── BaocaoDATN.docx
├── BaocaoDATN.pdf
├── Code_system/
│   └── Code_system/
│       ├── code_main.py          # Chương trình chạy realtime trên Raspberry Pi
│       ├── code_suggest.py       # Bản mở rộng có gợi ý từ
│       └── label.txt             # Danh sách nhãn nhận dạng
├── Code_train_model/
│   └── Code_train_model/
│       ├── trainyolo11s.ipynb    # Notebook huấn luyện YOLO11s
│       └── trainyolov8s.ipynb    # Notebook huấn luyện YOLOv8s
├── Web_local/
│   └── Web_local/
│       ├── app.py                # Backend Flask xử lý nhận dạng
│       └── index (1).html        # Giao diện web demo
├── Video_Demo/
│   └── Video_Demo/
│       ├── Demo_Suggest.mp4
│       ├── Demo_yolo11s.mp4
│       └── Demo_yolov8s.mp4
├── Code_system.zip
└── Hướng dẫn setup hệ thống.txt
```

## Công nghệ sử dụng

- Python
- OpenCV
- NumPy
- Ultralytics YOLO
- MediaPipe Hand Landmarker
- Flask
- ONNX Runtime
- Picamera2
- Raspberry Pi 4
- OLED SSD1306 qua I2C
- Kaggle Notebook cho quá trình huấn luyện mô hình

## Kết quả thực nghiệm

Theo báo cáo đồ án, hai mô hình YOLO11s và YOLOv8s được huấn luyện trên cùng bộ dữ liệu với kích thước ảnh đầu vào `416x416`, `200` epoch, batch size `32` và optimizer `AdamW`.

| Mô hình | Precision | Recall | F1-score | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| YOLO11s | 0.96864 | 0.94739 | 0.95790 | 0.97431 | 0.83641 |
| YOLOv8s | 0.96718 | 0.93947 | ~0.95 | 0.96938 | 0.83231 |

Kết quả tốc độ xử lý trung bình:

| Nền tảng | YOLOv8s | YOLO11s |
|---|---:|---:|
| Webcam | 14.86 FPS | 24.78 FPS |
| Raspberry Pi 4 | 27.69 FPS | 11.57 FPS |

Kết quả độ trễ trung bình:

| Nền tảng | YOLOv8s | YOLO11s |
|---|---:|---:|
| Webcam | 67.3 ms | 40.4 ms |
| Raspberry Pi 4 | 36.1 ms | 86.45 ms |

Nhìn chung, YOLO11s cho kết quả nhận dạng tốt hơn về độ chính xác, trong khi YOLOv8s phù hợp hơn khi triển khai trên Raspberry Pi 4 nếu ưu tiên FPS và độ ổn định trên thiết bị biên.

## Chuẩn bị mô hình và dữ liệu

Repository hiện tại không chứa file trọng số mô hình `.pt`, `.onnx` hoặc file `hand_landmarker.task`. Trước khi chạy, cần chuẩn bị các file sau:

```text
best.pt                 # Trọng số YOLO dùng cho web demo
hand_landmarker.task    # MediaPipe Hand Landmarker
/yolov8s.onnx hoặc /yolo11s.onnx  # Mô hình ONNX dùng cho Raspberry Pi
```

Có thể huấn luyện lại mô hình bằng các notebook trong thư mục `Code_train_model/Code_train_model/`. Sau khi huấn luyện trên Kaggle, xuất mô hình sang ONNX để chạy nhẹ hơn trên Raspberry Pi:

```python
model.export(format="onnx", imgsz=416)
```

## Cài đặt và chạy web demo local

Cài thư viện Python cần thiết:

```bash
pip install flask opencv-python numpy mediapipe ultralytics
```

Đặt file mô hình và MediaPipe task vào một thư mục dễ quản lý, ví dụ:

```text
models/
├── best.pt
└── hand_landmarker.task
```

Mở file `Web_local/Web_local/app.py` và chỉnh lại các đường dẫn đang được hard-code:

```python
yolo_model = YOLO("models/best.pt")
base_options = python.BaseOptions(model_asset_path="models/hand_landmarker.task")
METRICS_PATH = "realtime_metrics.csv"
```

Chạy server Flask:

```bash
cd Web_local/Web_local
python app.py
```

Sau đó mở trình duyệt tại:

```text
http://localhost:10000
```

Trình duyệt cần được cấp quyền truy cập webcam. Giao diện web sẽ gửi từng frame về backend qua route `/detect`, backend cắt vùng tay bằng MediaPipe, nhận dạng bằng YOLO và trả kết quả về giao diện.

## Cài đặt và chạy trên Raspberry Pi 4

Phần Raspberry Pi sử dụng camera CSI, mô hình ONNX, Picamera2 và màn hình OLED SSD1306.

Cài các gói hệ thống cơ bản:

```bash
sudo apt update
sudo apt install -y python3-pip python3-opencv python3-picamera2 i2c-tools
```

Cài thư viện Python:

```bash
pip install numpy pillow onnxruntime adafruit-circuitpython-ssd1306 adafruit-blinka
```

Bật camera và I2C trong Raspberry Pi OS:

```bash
sudo raspi-config
```

Sao chép các file cần thiết vào Raspberry Pi, ví dụ:

```text
/home/raspi4/code_main.py
/home/raspi4/code_suggest.py
/home/raspi4/label.txt
/home/raspi4/yolov8s.onnx
```

Kiểm tra lại các hằng số trong `code_main.py` hoặc `code_suggest.py`:

```python
PATH_MODEL = "/home/raspi4/yolov8s.onnx"
PATH_LABEL = "/home/raspi4/label.txt"
TEXT_OUTPUT_PATH = "/home/raspi4/recognized_text.txt"
```

Chạy chương trình chính:

```bash
python3 code_main.py
```

Hoặc chạy bản có gợi ý từ:

```bash
python3 code_suggest.py
```

Chương trình chạy theo vòng lặp realtime. Dừng chương trình bằng `Ctrl + C`.

## Huấn luyện mô hình

Hai notebook huấn luyện nằm trong thư mục:

```text
Code_train_model/Code_train_model/trainyolov8s.ipynb
Code_train_model/Code_train_model/trainyolo11s.ipynb
```

Quy trình huấn luyện chính:

1. Cài `ultralytics`, `mediapipe`, `opencv-python`, `tqdm`, `scikit-learn`.
2. Tải `hand_landmarker.task`.
3. Đọc bộ dữ liệu ASL từ Kaggle.
4. Dùng MediaPipe để xác định vùng bàn tay và tạo bounding box.
5. Chuyển dữ liệu sang định dạng YOLO.
6. Chia dữ liệu train/validation theo tỷ lệ 80/20.
7. Huấn luyện YOLOv8s hoặc YOLO11s với ảnh `416x416`, `200` epoch, batch size `32`.
8. Đánh giá bằng Precision, Recall, F1-score, mAP@50 và mAP@50-95.
9. Xuất mô hình sang ONNX để triển khai trên Raspberry Pi.

## API chính của web demo

### `GET /`

Hiển thị giao diện web.

### `POST /detect`

Nhận frame từ webcam dưới dạng base64, xử lý nhận dạng và trả về kết quả JSON.

Dữ liệu trả về gồm:

```json
{
  "locked_char": "A",
  "current_text": "A",
  "temp_char": "A",
  "suggestion": "",
  "confidence": 95.2,
  "inference_time_ms": 40.4,
  "server_time_ms": 67.3,
  "fps_estimate": 14.86
}
```

### `POST /clear_data`

Xóa chuỗi văn bản hiện tại.

### `GET /metrics-summary`

Trả về thống kê trung bình từ file `realtime_metrics.csv`.

### `GET /reset-metrics`

Xóa và tạo lại file log hiệu năng.

## Lưu ý khi sử dụng

- Đảm bảo bàn tay nằm gọn trong khung hình và đủ ánh sáng.
- Cần chỉnh đường dẫn model trong code trước khi chạy.
- Nếu chạy web demo, file `index (1).html` có thể cần đổi tên hoặc đặt đúng thư mục template theo cấu trúc Flask, ví dụ `templates/index.html`.
- Với Raspberry Pi, cần kiểm tra camera CSI, I2C và địa chỉ OLED trước khi chạy.
- Hệ thống hiện tập trung vào ký hiệu tĩnh, chưa xử lý đầy đủ ký hiệu động, từ hoặc câu phức tạp.
- Tập từ gợi ý còn giới hạn và được khai báo trực tiếp trong code.

## Hướng phát triển

- Mở rộng nhận dạng từ, câu và ký hiệu động.
- Tối ưu mô hình cho thiết bị nhúng bằng TensorRT, TFLite, NCNN hoặc quantization.
- Mở rộng bộ dữ liệu trong nhiều điều kiện ánh sáng, nền, góc camera và người dùng khác nhau.
- Tăng độ ổn định khi nhận dạng các ký hiệu có hình dạng gần giống nhau.
- Bổ sung giao diện cấu hình model, ngưỡng confidence và tập từ gợi ý.
- Tích hợp chuyển văn bản thành giọng nói trên thiết bị nhúng.

## Demo

Các video minh họa có trong thư mục:

```text
Video_Demo/Video_Demo/
├── Demo_Suggest.mp4
├── Demo_yolo11s.mp4
└── Demo_yolov8s.mp4
```

## License

Repository chưa có file license. Nếu công khai mã nguồn, nên bổ sung giấy phép sử dụng phù hợp như MIT, Apache-2.0 hoặc license nội bộ của nhóm/trường.
