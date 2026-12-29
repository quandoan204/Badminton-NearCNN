# NearCNN · Bản đồ nhiệt sân cầu lông

Ứng dụng Windows theo dõi vận động viên ở nửa sân gần camera trong trận đánh đơn. Mỗi lần đổi sân bắt đầu một bản đồ nhiệt mới. Hai bộ trọng số Large và Lite đã được lưu trong dự án.

![Giao diện và kết quả hai lượt sân](results/studio.png)

## Chạy thử trên CPU

Dùng Windows 10/11 x64 và Python 3.12 có Tkinter. Giải nén dự án, mở terminal trong thư mục chứa `app.py`. Lần cài đầu cần Internet.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Nếu đã cài môi trường của nhóm, mở Anaconda Prompt tại thư mục dự án và chạy lần lượt `conda activate badminton_train` và `python app.py`.

1. Chọn video gốc quay cố định từ cuối sân, thấy rõ bốn góc và các vạch trắng. Tự chuẩn bị video, ưu tiên MP4.
2. Chọn Large để ưu tiên độ khớp khung bao hoặc Lite để chạy nhanh. Thử 30 giây trước khi phân tích toàn trận.
3. Chọn đổi sân tự động, không đổi hoặc nhập mốc như `04:10`. Nhấn **Chạy phân tích**.
4. Xem bản đồ từng lượt và video minh họa. Mở thư mục kết quả trong `%USERPROFILE%\BadmintonHeatmap\Results`. Kiểm tra ảnh `court_preview.jpg` trong thư mục con nếu vị trí bị lệch.

## Ý tưởng

- `court.py` lấy trung vị nhiều khung hình, tách vạch sáng và tìm đường thẳng bằng Hough. Chương trình so khớp các đường với mẫu sân 6,10 × 13,40 m rồi tính phép chiếu từ ảnh sang mặt sân. Bước này dùng OpenCV và hình học.
- `detector.py` lọc nền tĩnh. `architecture.py` định nghĩa mạng Medium và Large bằng PyTorch. `net.py` nạp trọng số, chạy Lite bằng NumPy và giải mã dự đoán. Ứng dụng không gọi YOLO.
- `pipeline.py` phối hợp nhận diện và theo dõi. Hệ thống ước lượng điểm chân từ đáy khung bao, xử lý các khoảng mất dấu ngắn và chiếu về tọa độ sân.
- `segments.py` tách lượt và chọn điểm ở nửa sân gần. `palette.py` tích lũy mật độ thời gian. Kết quả có thể gồm cả thời gian nghỉ.

## Nguồn dữ liệu và cách chọn người ở sân gần

Nhóm sử dụng [Badminton v1 – badminton cv trên Roboflow Universe](https://universe.roboflow.com/object-detection-bounding-box-prjbe/badminton-crsqf-dvmno/dataset/1), workspace `object-detection-bounding-box-prjbe`, theo giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Bản xuất có 9.900 ảnh và ba lớp người, vợt, cầu. YOLOv8 là định dạng tệp nhãn của bản xuất. Nhóm huấn luyện NearCNN Medium và Large từ đầu bằng PyTorch.

**Đối chiếu dữ liệu.** Cả 9.627 ảnh trong bộ `player_detection_v2` đều trùng từng byte với ít nhất một ảnh trong bản xuất gốc theo SHA-256. Khi so sánh toàn bộ khung người (lớp 0) với sai số tối đa 0,00001 cho từng tọa độ chuẩn hóa, nhóm ghi nhận 9.556 ảnh khớp nhãn, 69 ảnh khác nhãn và 2 ảnh có nhãn gốc không đọc được theo cấu trúc 5 cột. Phép so sánh này chưa xác định nguyên nhân thay đổi nhãn hoặc cách tác giả tạo nhãn ban đầu.

**Từ hai người đến một mục tiêu.** Với góc quay cố định từ cuối sân, người ở gần thường có điểm chân thấp hơn trong ảnh. [Bộ đọc dữ liệu](dataset.py) giữ ảnh có đúng hai khung người hợp lệ, tính vị trí đáy mỗi khung bằng `cy + h/2` và chọn khung có đáy thấp hơn trên ảnh. Hai đáy phải cách nhau ít nhất 4,5% chiều cao ảnh. Bước lọc loại 17 ảnh trong tập kiểm định.

| Tập | Số ảnh sử dụng | Mục đích |
|---|---:|---|
| Train | 7.710 | Học trọng số |
| Validation | 938 | Chọn mô hình và epoch |
| Test | 962 | Đánh giá mô hình đã chọn |
| **Tổng** | **9.610** | |

## Kiến trúc NearCNN

![Kiến trúc NearCNN Large](results/architecture.png)

Trong [kiến trúc Large](architecture.py), các lớp tích chập và khối kết nối tắt trích xuất đặc trưng cục bộ. Nhánh ngữ cảnh thu nhỏ bản đồ đặc trưng để quan sát vùng rộng hơn, rồi phóng to để ghép với đặc trưng cục bộ và lưới tọa độ. Mỗi ô trên lưới 32 × 52 dự đoán điểm hiện diện và bốn giá trị mô tả khung bao. Điểm giữa cạnh dưới của khung được dùng để ước lượng vị trí chân trên sân.

## Quá trình huấn luyện

![Loss, IoU và F1 qua từng epoch của Medium và Large](results/training.png)

[Chương trình huấn luyện](train_v3.py) lật ngang ngẫu nhiên và thay đổi độ sáng, độ tương phản của ảnh train. Mỗi epoch, nhóm lưu trọng số khi trung bình cộng của F1 và IoU trung bình trên validation tăng. Sau 7 epoch liên tiếp không cải thiện, chương trình dừng.

- **Medium** lưu trọng số ở epoch 14 và dừng sau 21 epoch.
- **Large** lưu trọng số ở epoch 17 và dừng sau 24 epoch.

Ở cuối quá trình huấn luyện Large, loss trên tập train tiếp tục giảm trong khi loss trên validation có xu hướng tăng. Đây là dấu hiệu có thể xảy ra quá khớp. Tại epoch được chọn, Large đạt IoU trung bình cao hơn Medium khoảng 0,79 điểm phần trăm, với thời gian suy luận CPU mỗi ảnh gấp khoảng 3,17 lần trong phép đo của nhóm.

## Kết quả đã ghi nhận

| Mô hình | F1 trên 938 ảnh validation | IoU trung bình | Trung vị suy luận CPU mỗi ảnh |
|---|---:|---:|---:|
| Lite | 99,57% | 76,36% | 0,98 ms |
| Medium | 99,79% | 87,31% | 9,24 ms |
| Large | 99,89% | 88,10% | 29,28 ms |

Nhóm chọn Large theo trung bình của F1 và IoU trên validation. Trên 962 ảnh test, Large đạt precision 99,68%, recall 97,19%, F1 98,42% và IoU trung bình 84,63%. Mỗi ảnh có một mục tiêu gần, ngưỡng điểm là 0,35 và IoU tối thiểu là 0,50. Xem [số liệu gốc](results/comparison.json) và nhật ký [Medium](results/medium.csv), [Large](results/large.csv).

Trong [lần chạy video 10 phút](results/video_summary.txt), có 14.267/15.000 khung hình được tính vào heatmap (95,11%), gồm 946 khung nội suy. Đây là độ phủ tọa độ. Để đo độ chính xác tracking cần đối chiếu với nhãn theo từng khung. Thời gian xử lý toàn video còn bao gồm đọc, lọc nền, theo dõi và xuất MP4.

## Huấn luyện lại Medium và Large

Tùy chọn cho người có GPU NVIDIA. Dùng môi trường riêng với PyTorch hỗ trợ CUDA và các gói trong `requirements.txt`. Bản PyTorch CPU ở phần chạy thử chỉ dùng để suy luận. Lite được cung cấp dưới dạng trọng số để đối chiếu, mã train Lite gốc nằm ngoài gói này.

1. Chuẩn bị bộ ảnh và nhãn `player_detection_v2` riêng. Đặt `data.yaml` tại `data/processed/player_detection_v2/` hoặc chọn tệp này khi chương trình hỏi. Bên cạnh YAML cần các thư mục `train`, `valid`, `test`, mỗi thư mục chứa `images` và `labels`. Nhãn TXT cùng tên ảnh, mỗi người một dòng `0 cx cy width height` theo tỉ lệ chuẩn hóa. Ảnh và nhãn gốc không nằm trong kho.
2. Chạy `python train_v3.py`. Kiểm tra khung xanh trong `preview.jpg` trước khi nhấn Y. Lần huấn luyện được báo cáo dùng 7.710 ảnh train, 938 validation và 962 test sau lọc. Kiểm tra trùng tệp không loại trừ các khung gần giống nhau của cùng trận.
3. Mở `training/` để xem kết quả theo lần chạy. Chọn **Tệp khác** trong ứng dụng để nạp trọng số mới.

## Kiểm tra và giới hạn

Chạy `python -m unittest test_v2` để kiểm tra phần hiệu chỉnh điểm chân. Khi camera di chuyển, chuyển cảnh hoặc các vạch sân bị che, phép chiếu có thể sai. Nếu mốc tự động chưa đúng, nhập thời gian đổi sân từ video gốc.
