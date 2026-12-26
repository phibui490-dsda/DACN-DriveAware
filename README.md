# DACN-DriveAware
Đồ án chuyên ngành - Học máy &amp; Ứng dụng - Bùi Nhựt Phi

# DriveAware: Hệ thống cảnh báo buồn ngủ và mất tập trung cho tài xế dựa trên chỉ số PERCLOS và mốc khuôn mặt

## Câu định vị: Đồ án giải quyết vấn đề phát hiện sớm các dấu hiệu buồn ngủ và mất tập trung nhằm giảm nguy cơ lái xe không an toàn cho tài xế phương tiện cơ giới đường bộ từ 4 bánh trở lên, đo bằng: số cảnh báo nhầm mỗi giờ video và độ trễ cảnh báo.

## Bảng đối chứng Trước – Sau:
| Chỉ số | Cách đo | Trạng thái Trước | Trạng thái sau | Ngày đo | Bằng chứng |
|---|---|---|---|---|---|

Đồ án chuyên ngành: dùng webcam để phát hiện tài xế **buồn ngủ** hoặc **mất tập trung** và phát cảnh báo âm thanh 2 mức (WARNING / CRITICAL). Chạy hoàn toàn trên CPU, không cần GPU, không lưu ảnh hay video.

## Tính năng

- Nhận diện 478 mốc khuôn mặt bằng MediaPipe Face Landmarker.
- Tính độ mở mắt (EAR), độ mở miệng (MAR), góc đầu (yaw/pitch) và hướng nhìn của mống mắt.
- **Hiệu chuẩn 8 giây đầu** theo từng người, nên không phụ thuộc kích thước mắt hay vị trí ngồi.
- Thống kê trên cửa sổ trượt 30 giây: PERCLOS, chớp mắt chậm, ngáp, nhìn lệch, mắt đờ đẫn.
- Phát hiện 4 trạng thái: tỉnh táo, buồn ngủ, mất tập trung, không thấy mặt.
- Quyết định bằng luật ngưỡng, kết hợp thêm Random Forest nếu đã train.
- Cảnh báo âm thanh 2 mức, lưu lịch sử phiên và sự kiện vào SQLite.
- Các ngưỡng đều nằm trong một file cấu hình, báo lỗi nếu gõ sai tên khóa.

## Cách hoạt động

```
camera → detector → features → calibration → temporal → decision → alert
          (478 mốc)  (EAR, MAR,  (8 s đầu)   (cửa sổ     (luật ngưỡng   + database
                      góc đầu,                30 s,       + Random        (SQLite)
                      hướng nhìn)             14 đặc      Forest)
                                              trưng)
```

Random Forest chỉ là lớp bổ trợ: luật ngưỡng chạy trước; model được dùng khi cửa sổ 30 giây đã đầy ít nhất 50% và nếu độ tin cậy ≥ 70% thì nâng cảnh báo lên mức WARNING. Model không bao giờ hạ cảnh báo của luật.

## Cài đặt

Yêu cầu: Python 3.12, một webcam.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m scripts.download_model
```

Lệnh cuối tải file `models/face_landmarker.task` của MediaPipe (khoảng 4 MB). Repo đã kèm model Random Forest đã train (`models/state_classifier.joblib`).

## Sử dụng

```powershell
python main.py
```

Nhìn thẳng vào camera trong 8 giây đầu để hiệu chuẩn.

| Phím | Chức năng |
|---|---|
| `q` | Thoát |
| `c` | Hiệu chuẩn lại |
| `m` | Tắt/bật tiếng |
| `l` | Ẩn/hiện mốc khuôn mặt |

Xem lịch sử cảnh báo:

```powershell
python -m scripts.report                          # danh sách các phiên
python -m scripts.report --session 1              # sự kiện của một phiên
python -m scripts.report --export data/events.csv # xuất CSV
```

## Cấu hình

Mọi ngưỡng nằm trong [`config/settings.yaml`](config/settings.yaml). Một số ngưỡng chính:

| Khóa | Mặc định | Ý nghĩa |
|---|---|---|
| `eyes.closed_ratio` | 0,70 | Mắt coi là nhắm khi EAR chuẩn hóa nhỏ hơn mức này |
| `eyes.microsleep_s` | 1,5 | Nhắm liên tục từng này giây trở lên thì cảnh báo nghiêm trọng |
| `mouth.yawn_mar` / `yawn_min_s` | 0,60 / 1,2 | Miệng mở rộng liên tục tối thiểu 1,2 giây tính là 1 cái ngáp |
| `head.yaw_limit_deg` / `pitch_limit_deg` | 25 / 20 | Góc quay và cúi tối đa so với lúc hiệu chuẩn |
| `head.distraction_s` | 2,0 | Quay đầu hoặc liếc mắt liên tục từng này giây thì cảnh báo mất tập trung |
| `perclos.warning` / `critical` | 0,15 / 0,30 | Ngưỡng PERCLOS trong cửa sổ 30 giây |
| `decision.ml_threshold` | 0,70 | Độ tin cậy tối thiểu để dùng kết quả Random Forest |

## Train lại model

Thu dữ liệu từ ít nhất 2 người (phím `0` tỉnh táo, `1` buồn ngủ, `2` mất tập trung, `p` tạm dừng, `q` thoát), rồi train:

```powershell
python -m scripts.collect_data --subject nguoi_01
python -m scripts.train_model
```

Dữ liệu được nối thêm vào `data/real_features.csv`. `train_model` dùng mọi file `data/*features*.csv`, chia train/test **theo người** (không để một người nằm ở cả hai phía), tự đánh giá bằng cách bỏ riêng từng người ra để test, rồi train lại trên toàn bộ dữ liệu và ghi `models/state_classifier.joblib` cùng `models/metrics.json`. Dùng dữ liệu ở thư mục khác: `python -m scripts.train_model --data "duong_dan/*features*.csv"`.

Chưa có model thì hệ thống vẫn chạy bằng luật ngưỡng.

## Đánh giá

```powershell
python -m scripts.evaluate --subject nguoi_01
```

Chạy 10 tình huống diễn lại trước webcam, mỗi tình huống 3 lần (30 lần): nhấn `SPACE` để bắt đầu rồi làm theo hướng dẫn trên màn hình. Kết quả ghi vào `data/evaluation.csv`, kèm bảng precision/recall, độ trễ và FPS. Dùng `--only ten_tinh_huong` để chạy riêng một tình huống. Chỉ diễn khi ngồi yên, không làm khi đang lái xe.

## Kết quả đã đo

Số liệu thật từ dữ liệu tự thu bằng webcam. **Đây không phải độ chính xác tổng quát**: chỉ có 5 người, và mọi trạng thái đều do người thu diễn lại, không phải buồn ngủ thật.

**Random Forest** (`models/metrics.json`): train trên 3.133 mẫu của 5 người. Khi bỏ riêng từng người ra để test, macro-F1 gộp là **0,85**.

| Người bị bỏ ra | Tỉnh táo | Buồn ngủ | Mất tập trung |
|---|---|---|---|
| Người 1 | 91% | 97% | 66% |
| Người 2 | 45% | 83% | 23% |
| Người 3 | 100% | 99% | 74% |
| Người 4 | 72% | 100% | 89% |
| Người 5 | 69% | 77% | 99% |

(Tỉ lệ nhận đúng của từng lớp.) Người 2 kém nhất, vì ít dữ liệu nhất và kiểu diễn khác các người còn lại. Lần chia train/test ngẫu nhiên theo người cho macro-F1 thấp hơn, 0,73.

**Toàn hệ thống** (`scripts.evaluate`, 1 người diễn, 10 tình huống × 3 lần):

| Chỉ số | Giá trị |
|---|---|
| Số tình huống đúng | 29/30 |
| Báo động giả (lúc tỉnh táo) | 1/9 |
| Độ trễ cảnh báo | nhắm mắt ≈ 2 s, quay/cúi đầu ≈ 3 s, ngáp ≈ 6 s, liếc mắt 4 đến 7 s |
| Thời gian xử lý | ≈ 12 ms/khung hình (≈ 84 FPS) trên CPU |

Lưu ý khi đọc kết quả:
- Mỗi tình huống chỉ dài 12 đến 15 giây, còn model chỉ hoạt động khi cửa sổ 30 giây đầy 50%, nên 29/30 chủ yếu phản ánh luật ngưỡng, không phải Random Forest. Chưa có số so sánh trước/sau khi dùng model.
- Mất mặt sau khi đầu cúi hoặc nghiêng nhiều được báo là **mất tập trung**; mất mặt khi nhìn thẳng báo là **không thấy mặt**. Góc đầu không phân biệt được "cúi quá sâu" với "ra khỏi khung hình" nên tình huống "rời khung hình" chấp nhận cả hai kết quả.
- Lỗi còn lại: liếc gương rất nhanh đôi lúc bị báo nhầm là mất tập trung.
- Có thử thêm bộ dữ liệu công khai (YawDD, DMD) nhưng model train trên chúng nhận ra rất kém dữ liệu tự thu (khác camera và cách quay), nên không dùng.
- Dữ liệu tự thu (`data/real_features.csv`) không đưa lên repo. Thu lại bằng `collect_data`.

## Cấu trúc thư mục

```
main.py                 điểm vào, chạy giám sát bằng webcam
config/settings.yaml    toàn bộ ngưỡng và tham số
driver_monitor/         thư viện chính
  camera.py             mở webcam / file video
  detector.py           MediaPipe Face Landmarker
  features.py           EAR, MAR, góc đầu, hướng nhìn
  calibration.py        hiệu chuẩn theo người
  temporal.py           cửa sổ trượt 30 s, 14 đặc trưng
  decision.py           luật ngưỡng + Random Forest
  states.py             enum State, Level
  alert.py              cảnh báo âm thanh
  database.py           SQLite (phiên, sự kiện)
  ui.py                 vẽ lớp phủ lên hình
  pipeline.py           nối các bước trên
scripts/                thu dữ liệu, train, đánh giá, xem lịch sử, tải model
models/                 model Random Forest đã train và số liệu
tests/                  kiểm thử tự động (không cần webcam)
```

## Kiểm thử

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

Test dùng dữ liệu mốc khuôn mặt giả (`tests/fixtures`), nên không cần webcam. CI chạy test tự động bằng GitHub Actions trên mỗi lần push.

## Quyền riêng tư

Chương trình không lưu ảnh hay video, chỉ lưu các chỉ số và sự kiện cảnh báo trong thư mục `data/`.
