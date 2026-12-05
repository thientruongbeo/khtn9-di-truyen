# Đột biến nhiễm sắc thể và di truyền người — công cụ học tập KHTN 9

Ứng dụng web chạy cục bộ (Streamlit) hỗ trợ học **KHTN 9 – Kết nối tri thức, Bài 46 (Đột biến nhiễm sắc thể)** và
**Bài 47 (Di truyền học với con người)**: tra cứu kiến thức, đo hình học khuôn mặt và thử «sàng lọc» trên hồ sơ mô phỏng.

> **Đây là công cụ học tập và mô phỏng, không phải công cụ y tế.** Kết quả không phải chẩn đoán và không dùng để đánh
> giá bất kỳ người thật nào. Chỉ xét nghiệm di truyền do cơ sở y tế thực hiện (ví dụ karyotype) mới xác định được bộ NST.

## Có gì trong ứng dụng

| Tab | Nội dung |
|---|---|
| Tra cứu KHTN 9 | Bệnh/tật di truyền, đột biến NST (cấu trúc, số lượng), phương pháp nghiên cứu di truyền người, tư vấn di truyền; chọn nhanh Down, Turner, mèo kêu, bạch tạng, hở khe môi–hàm kèm sơ đồ bộ NST |
| Phòng thí nghiệm (mô phỏng) | Khuôn mặt **sơ đồ** vẽ từ tham số → điểm mốc → chỉ số tỉ lệ → mô hình → mức tương đồng với hồ sơ tham chiếu, giải thích đặc trưng, bước tiếp theo (tư vấn di truyền, karyotype), ví dụ vì sao sàng lọc ≠ chẩn đoán |
| Đo hình học từ ảnh | Tải ảnh hoặc chụp camera → điểm mốc → tỉ lệ khuôn mặt, độ cân xứng, độ sáng vùng da–mắt–tóc. **Chỉ đo, không chấm điểm hội chứng** |
| Giới hạn và đạo đức | Vì sao thiết kế như vậy, cách dùng đúng, cách nói tôn trọng |

### Một lựa chọn thiết kế có chủ ý

Mô hình «sàng lọc» **chỉ chạy trên hồ sơ mô phỏng**, không chạy trên ảnh người thật. Lý do: không có dữ liệu y khoa đã kiểm
chứng để huấn luyện (nên mọi «điểm» trên ảnh thật sẽ là con số tùy ý); nét mặt biến thiên theo dân tộc, tuổi, góc chụp
(khe mắt hơi xếch và nếp góc mắt là biến thể bình thường ở nhiều người châu Á); và việc gán nhãn di truyền cho một con người từ
khuôn mặt có thể gây kỳ thị hoặc lo sợ vô cớ, đặc biệt trong môi trường lớp học.

## Cấu trúc thư mục

```
app.py                # giao diện Streamlit (4 tab)
vision_features.py    # điểm mốc (MediaPipe → OpenCV) và các chỉ số tỉ lệ; chỉ ĐO
screening_model.py    # dữ liệu tổng hợp, huấn luyện (scikit-learn hoặc numpy), giải thích đặc trưng
khtn9_knowledge.py    # nội dung kiến thức KHTN 9
visuals.py            # khuôn mặt sơ đồ và sơ đồ bộ NST (Pillow)
make_samples.py       # tạo ảnh mẫu sơ đồ + manifest.csv (đáp án) cho bài tập
requirements.txt
.streamlit/config.toml  # bảng màu Sage & Slate, tắt thu thập thống kê
```

## Cài đặt và chạy

Cần Python 3.9 trở lên.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Mở địa chỉ hiển thị trong terminal (thường là http://localhost:8501). Không cần mạng khi đã cài xong.

## Đo ảnh thật (tùy chọn)

Tab «Phòng thí nghiệm» và «Ảnh mẫu mô phỏng» chạy không cần gói nặng. Để đo ảnh thật:

```bash
pip install mediapipe
mkdir models
curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

Có thể đặt tệp ở chỗ khác và chỉ đường dẫn bằng biến môi trường `FACE_LANDMARKER_MODEL`. Bản mediapipe cũ có
`mp.solutions` cũng được hỗ trợ, không cần tệp mô hình. Phương án nhẹ hơn nhưng thô hơn: `pip install "opencv-python-headless<5"`
(chỉ cho vài chỉ số, vì OpenCV 5 không còn kèm Haar cascade). Nếu thiếu cả hai, ứng dụng báo rõ và **không bịa số liệu**.

Chụp ảnh chính diện, đủ sáng, mặt thẳng, miệng khép, không đeo kính che mắt. Ảnh chỉ xử lý trong bộ nhớ, không lưu và
không gửi đi đâu; chỉ dùng ảnh của chính bạn hoặc người đã đồng ý.

## Ảnh mẫu và huấn luyện thử

```bash
python make_samples.py --out samples --n 3        # ảnh sơ đồ + samples/manifest.csv (đáp án)
python screening_model.py --noise 1.0             # huấn luyện và in độ chính xác, ma trận nhầm lẫn
python screening_model.py --noise 2.0 --numpy     # tăng chồng lấn; ép dùng bản numpy
```

Muốn thử nghiệm, sửa `SHIFTS` (độ lệch của từng hồ sơ, đơn vị σ) và `SIGN_PREV` (tần suất dấu hiệu) trong
`screening_model.py`. Đó là các giá trị giảng dạy, **không phải số liệu y khoa**.

## Ghi chú

* Nội dung kiến thức được biên soạn lại theo tinh thần chương trình, không chép nguyên văn SGK. Hãy đối chiếu số bài, thuật
  ngữ và ví dụ với SGK bản in hoặc giáo viên.
* Bảng màu: nền `#F4F6F4`, thẻ `#FFFFFF`/`#EBF0EC` viền `#D5DDD7`, chữ `#1E2926`/`#52605B`, nhấn `#3D6B5E`, `#8C7A6B`,
  `#5B7C8D`, cảnh báo nhẹ `#B5835A`.
