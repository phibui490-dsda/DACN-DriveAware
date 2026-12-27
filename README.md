# DACN-DriveAware
Đồ án chuyên ngành - Học máy & Ứng dụng - Bùi Nhựt Phi

# DriveAware: Hệ thống cảnh báo buồn ngủ và mất tập trung cho tài xế dựa trên chỉ số PERCLOS và mốc khuôn mặt

## Câu định vị

Đồ án giải quyết vấn đề phát hiện sớm các dấu hiệu buồn ngủ và mất tập trung nhằm giảm nguy cơ lái xe không an toàn cho tài xế phương tiện cơ giới đường bộ từ 4 bánh trở lên, đo bằng: số cảnh báo nhầm mỗi giờ video và độ trễ cảnh báo.

## Bảng đối chứng Trước – Sau

| Chỉ số | Cách đo | Trạng thái Trước | Trạng thái Sau | Ngày đo | Bằng chứng |
|---|---|---|---|---|---|
| Độ trễ cảnh báo | Thời gian từ lúc bắt đầu tình huống đến cảnh báo đúng loại (`scripts.evaluate`) | Chưa đo | Nhắm mắt 1,9–2,6 s · quay/cúi đầu 2,5–3,6 s · rời khung hình 2,7–3,5 s · chớp chậm 4,1–5,5 s · ngáp 5,9–6,4 s · liếc mắt 4,2–6,9 s | 26/12/2026 | [`data/evaluation.csv`](data/evaluation.csv) (người diễn `final_01`) |
| Cảnh báo nhầm khi tỉnh táo | Số lần báo nhầm trên số lần diễn 3 tình huống tỉnh táo | Chưa đo | 1/9 lần (liếc gương rất nhanh). **Chưa đo theo giờ video** | 26/12/2026 | [`data/evaluation.csv`](data/evaluation.csv) |
| Tình huống nhận đúng | Số tình huống đúng trên 30 lần diễn | Chưa đo | 29/30 | 26/12/2026 | [`data/evaluation.csv`](data/evaluation.csv) |
| Tốc độ xử lý | Thời gian mỗi khung hình trên CPU | Chưa đo | ≈ 12 ms (≈ 84 FPS) | 26/12/2026 | [`data/evaluation.csv`](data/evaluation.csv) |
| macro-F1 của Random Forest | Bỏ riêng từng người trong 5 người ra để test | Chưa đo | 0,85 | 26/12/2026 | [`models/metrics.json`](models/metrics.json) |

Cột "Trước" ghi **Chưa đo** vì chưa có phép so sánh với một phương án gốc (chỉ luật ngưỡng, hoặc một baseline đơn giản) trên cùng bài kiểm tra. Xem thêm phần [Kết quả đã đo](#kết-quả-đã-đo) để biết giới hạn của các số trên.

## Tổng quan

Dùng webcam để phát hiện tài xế **buồn ngủ** hoặc **mất tập trung** và phát cảnh báo âm thanh 2 mức (WARNING / CRITICAL). Chạy hoàn toàn trên CPU, không cần GPU, không lưu ảnh hay video.

**Tính năng**

- Nhận diện 478 mốc khuôn mặt bằng MediaPipe Face Landmarker.
- Tính độ mở mắt (EAR), độ mở miệng (MAR), góc đầu (yaw/pitch) và hướng nhìn của mống mắt.
- Hiệu chuẩn 8 giây đầu theo từng người, nên không phụ thuộc kích thước mắt hay vị trí ngồi.
- Thống kê trên cửa sổ trượt 30 giây: PERCLOS, chớp mắt chậm, ngáp, nhìn lệch, mắt đờ đẫn.
- Phát hiện 4 trạng thái: tỉnh táo, buồn ngủ, mất tập trung, không thấy mặt.
- Quyết định bằng luật ngưỡng, kết hợp thêm Random Forest.
- Cảnh báo âm thanh 2 mức, lưu lịch sử phiên và sự kiện vào SQLite.
- Các ngưỡng nằm trong một file cấu hình, báo lỗi nếu gõ sai tên khóa.

## Cách hoạt động

```
camera → detector → features → calibration → temporal → decision → alert
                                                                  └→ database (SQLite)
```

| Bước | Việc làm |
|---|---|
| `camera`, `detector` | Lấy khung hình, trích 478 mốc khuôn mặt |
| `features` | EAR, MAR, góc đầu, hướng nhìn |
| `calibration` | Đo mức chuẩn của từng người trong 8 giây đầu |
| `temporal` | Cửa sổ trượt 30 giây, 14 đặc trưng (PERCLOS, chớp chậm, ngáp, nhìn lệch...) |
| `decision` | Luật ngưỡng, kèm Random Forest |
| `alert`, `database` | Cảnh báo âm thanh và lưu sự kiện |

Random Forest chỉ là lớp bổ trợ: luật ngưỡng chạy trước; model được dùng khi cửa sổ 30 giây đã đầy ít nhất 50%, và nếu độ tin cậy ≥ 70% thì nâng cảnh báo lên mức WARNING. Model không bao giờ hạ cảnh báo của luật.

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

**Random Forest** (`models/metrics.json`): train trên 3.133 mẫu của 5 người. Khi bỏ riêng từng người ra để test (train trên 4 người, test trên người còn lại), macro-F1 gộp là **0,85**. Tỉ lệ nhận đúng từng lớp:

| Người bị bỏ ra | Tỉnh táo | Buồn ngủ | Mất tập trung |
|---|---|---|---|
| Người 1 | 91% | 97% | 66% |
| Người 2 | 45% | 83% | 23% |
| Người 3 | 100% | 99% | 74% |
| Người 4 | 72% | 100% | 89% |
| Người 5 | 69% | 77% | 99% |

Người 2 kém nhất vì ít dữ liệu nhất và kiểu diễn khác các người còn lại. Lần chia train/test ngẫu nhiên theo người cho macro-F1 thấp hơn, 0,73.

**Toàn hệ thống** (`scripts.evaluate`, 1 người diễn, 10 tình huống × 3 lần): đúng 29/30, báo động giả 1/9, ≈ 84 FPS. Độ trễ chi tiết có trong bảng đối chứng ở đầu trang.

Lưu ý khi đọc kết quả:
- Mỗi tình huống chỉ dài 12 đến 15 giây, còn model chỉ hoạt động khi cửa sổ 30 giây đầy 50%, nên 29/30 chủ yếu phản ánh luật ngưỡng, không phải Random Forest. Chưa có số so sánh trước/sau khi dùng model.
- Mất mặt sau khi đầu cúi hoặc nghiêng nhiều được báo là **mất tập trung**; mất mặt khi nhìn thẳng báo là **không thấy mặt**. Góc đầu không phân biệt được "cúi quá sâu" với "ra khỏi khung hình", nên tình huống "rời khung hình" chấp nhận cả hai kết quả.
- Lỗi còn lại: liếc gương rất nhanh đôi lúc bị báo nhầm là mất tập trung.
- `data/evaluation.csv` gồm cả các lần chạy thử trong lúc chỉnh hệ thống (`test_01` đến `test_04`). Số liệu cuối cùng là của `final_01`.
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
