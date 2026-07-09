# Tóm tắt kỹ thuật chi tiết

## 1. Mục tiêu đề tài

Đề tài xây dựng một hệ thống phân loại tín hiệu RF/radar bằng học sâu. Thay vì
thiết kế đặc trưng thủ công từ tín hiệu miền thời gian, hệ thống biểu diễn tín
hiệu dưới dạng ảnh phổ thời gian - tần số, sau đó dùng mạng CNN nhẹ để học đặc
trưng trực tiếp từ ảnh spectrogram.

Mục tiêu chính:

- Phân loại 12 lớp tín hiệu RF/radar.
- Tận dụng đặc trưng không gian cục bộ của ảnh spectrogram.
- Thiết kế mô hình có dưới 100.000 tham số để hướng tới triển khai trên thiết
  bị tài nguyên hạn chế.
- So sánh biến thể dùng ACONC với baseline dùng ReLU.
- Đánh giá bằng accuracy, precision, recall, F1-score và confusion matrix.

## 2. Bối cảnh và hướng tiếp cận

Trong các hệ thống giám sát phổ tần, việc nhận dạng loại tín hiệu đang xuất
hiện trong môi trường vô tuyến là bài toán quan trọng. Các phương pháp truyền
thống như FFT, STFT, Wavelet hoặc trích xuất đặc trưng thủ công có thể cung cấp
thông tin hữu ích, nhưng thường phụ thuộc nhiều vào kinh nghiệm chuyên gia và
khó tổng quát khi điều kiện nhiễu hoặc dạng tín hiệu thay đổi.

Hướng tiếp cận của đề tài là:

1. Chuyển tín hiệu thành biểu diễn phổ thời gian - tần số.
2. Lưu biểu diễn này dưới dạng ảnh spectrogram RGB.
3. Huấn luyện CNN để tự học đặc trưng phân biệt giữa các lớp.
4. Dùng kiến trúc nhẹ để giảm số tham số nhưng vẫn giữ hiệu năng tốt.

## 3. Quy trình xử lý tổng thể

```text
Tín hiệu RF / IQ thô
        |
        v
Tiền xử lý và chia cửa sổ
        |
        v
Biến đổi STFT thành spectrogram
        |
        v
Ảnh RGB 224 x 224
        |
        v
Pipeline train / validation
        |
        v
TFDACA-Lite Net
        |
        v
Nhãn tín hiệu và độ tin cậy dự đoán
```

<p align="center">
  <img src="../images/data-processing-pipeline.png" alt="Pipeline xử lý dữ liệu" width="560">
</p>

Trong repository public, mã nguồn bắt đầu từ các ảnh spectrogram đã được chuẩn
bị sẵn. Dataset gốc, tín hiệu thô và script tạo STFT không được đưa vào repo.

## 4. Dataset

Báo cáo mô tả dataset gồm **76.800 ảnh spectrogram RGB** thuộc 12 lớp tín hiệu.
Mỗi lớp có 6.400 ảnh. Dữ liệu được chia theo tỷ lệ 80% train và 20% validation.

| Nhóm tín hiệu | Lớp |
|---|---|
| Điều chế số | 16-QAM, BPSK, QPSK, PAM4 |
| Điều chế tương tự | DSB-AM, B-FM |
| Dịch tần pha liên tục | CPFSK, GFSK |
| Radar | LFM, StepFM, Barker, Rect |

Mỗi ảnh được resize về `224 x 224`, chuyển thành tensor PyTorch dạng
`3 x 224 x 224`, sau đó chuẩn hóa với mean `0.5` và standard deviation `0.5`
trên từng kênh.

## 5. Tăng cường dữ liệu

Pipeline train sử dụng một số phép biến đổi để mô phỏng sai lệch thời gian,
nhiễu cục bộ và mất mát thông tin trong phổ tín hiệu.

Các kỹ thuật chính:

- Dịch theo trục thời gian.
- Che khuất ngẫu nhiên một vùng ảnh bằng random erasing.
- Chuẩn hóa giá trị pixel về phân phối gần `[-1, 1]`.
- Có thể dùng weighted sampler khi cần cân bằng batch.

<p align="center">
  <img src="../images/augmentation-examples.png" alt="Ví dụ tăng cường dữ liệu spectrogram" width="760">
</p>

Không dùng lật ngang/dọc hoặc xoay ảnh tùy tiện vì các phép này có thể làm sai
ý nghĩa vật lý của trục thời gian và tần số.

## 6. Kiến trúc mô hình

Mô hình chính là **TFDACA-Lite Net (RaCoM Advanced)**. Kiến trúc gồm stem
convolution, bốn stage `InvResAttentionBlock`, tầng fusion, global average
pooling, dropout và linear classifier 12 lớp.

<p align="center">
  <img src="../images/model.png" alt="Kiến trúc TFDACA-Lite Net" width="780">
</p>

Các thành phần quan trọng:

- **Inverted residual block:** mở rộng số kênh, lọc bằng depthwise convolution,
  rồi project về số kênh đầu ra.
- **Depthwise separable convolution:** giảm số phép tính so với convolution
  thông thường.
- **TFDACA-Lite attention:** học trọng số chú ý theo hai trục thời gian và tần
  số.
- **ACONC activation:** hàm kích hoạt thích nghi có tham số học được theo từng
  kênh.
- **Global average pooling:** giảm số tham số của classifier.

So sánh số tham số:

| Mô hình | Hàm kích hoạt | Số tham số |
|---|---:|---:|
| RaCoM Advanced baseline | ReLU | 94.716 |
| RaCoM Advanced đề xuất | ACONC | 98.460 |

ACONC thêm 3.744 tham số nhưng vẫn giữ tổng số tham số dưới 100.000.

## 7. Thiết lập huấn luyện

| Thiết lập | Giá trị |
|---|---:|
| Batch size | 32 |
| Epoch | 60 |
| Optimizer | AdamW |
| Learning rate ban đầu | 1e-3 |
| Learning rate nhỏ nhất | 1e-5 |
| Weight decay | 1e-4 |
| Label smoothing | 0.1 |
| Dropout | 0.4 |
| Seed | 42 |

Tính tái lập được kiểm soát bằng cách cố định seed cho Python, PyTorch CPU,
PyTorch GPU và cấu hình cuDNN deterministic.

## 8. Kết quả tham chiếu

Kết quả tốt nhất được báo cáo cho mô hình dùng ACONC:

| Metric | Giá trị |
|---|---:|
| Validation accuracy | 90.48% |
| Macro precision | 90.70% |
| Macro recall | 90.45% |
| Macro F1-score | 90.44% |
| Weighted F1-score | 90.46% |
| Số mẫu validation | 15.360 |

<p align="center">
  <img src="../images/training-loss.png" alt="Training và validation loss" width="48%">
  <img src="../images/training-accuracy.png" alt="Training và validation accuracy" width="48%">
</p>

Training loss giảm nhanh trong các epoch đầu, sau đó giảm chậm dần. Validation
accuracy tăng nhanh và ổn định quanh mức 90% từ khoảng epoch 20. Training
accuracy tiếp tục tăng đến giai đoạn cuối, trong khi validation accuracy gần như
bão hòa, cho thấy có overfitting nhẹ.

## 9. Phân tích confusion matrix

<p align="center">
  <img src="../images/confusion-matrix.png" alt="Confusion matrix mô hình tham chiếu" width="780">
</p>

Các lớp có hiệu suất tốt:

| Lớp | Số mẫu đúng | Tổng mẫu | Nhận xét |
|---|---:|---:|---|
| LFM | 1310 | 1311 | Gần như chính xác hoàn toàn |
| Barker | 1268 | 1275 | Rất ít nhầm lẫn |
| B-FM | 1259 | 1289 | Ổn định |
| GFSK | 1236 | 1252 | Hiệu suất cao |
| Rect | 1266 | 1305 | Chủ yếu nhầm sang StepFM |

Các lớp khó hơn:

| Lớp | Số mẫu đúng | Tổng mẫu | Tỷ lệ đúng |
|---|---:|---:|---:|
| 16-QAM | 956 | 1250 | 76.48% |
| QPSK | 978 | 1255 | 77.93% |
| PAM4 | 1022 | 1302 | 78.49% |
| BPSK | 942 | 1290 | 73.02% |

Nhóm điều chế số dễ nhầm lẫn hơn vì các phổ có cấu trúc gần nhau, đặc biệt khi
biên độ/pha bị biến dạng hoặc nhiễu làm các mẫu phổ chồng lấn.

## 10. So sánh ACONC và ReLU

| Tiêu chí | ACONC | ReLU | Chênh lệch |
|---|---:|---:|---:|
| Số tham số | 98.460 | 94.716 | +3.744 |
| Accuracy | 0.9048 | 0.9003 | +0.0045 |
| Precision | 0.9087 | 0.9048 | +0.0039 |
| Recall | 0.9045 | 0.8999 | +0.0046 |
| F1-score | 0.9046 | 0.8996 | +0.0050 |

ACONC có lợi thế ở giai đoạn hội tụ ban đầu và giúp validation accuracy ổn định
hơn. Mức cải thiện không quá lớn, nhưng đạt được trong khi tổng số tham số vẫn
nhỏ hơn 100.000.

## 11. Hạn chế

- Dataset gốc và checkpoint không được cung cấp trong repo public.
- Kết quả tham chiếu chưa được tái lập lại trong môi trường repo này.
- Nhóm điều chế số phức tạp vẫn là nguồn lỗi chính.
- Validation accuracy bão hòa sớm trong khi training accuracy tiếp tục tăng.
- Chưa có đánh giá latency, bộ nhớ và công suất trên phần cứng nhúng.

## 12. Hướng phát triển

- Bổ sung script chuyển tín hiệu thô/IQ thành ảnh spectrogram.
- Công bố một subset dữ liệu nhỏ hoặc dữ liệu synthetic để smoke test.
- Tăng cường explainability bằng Grad-CAM hoặc attention visualization.
- Thử nghiệm kiến trúc hybrid CNN-Transformer.
- Tối ưu mô hình cho ONNX, TorchScript hoặc thiết bị edge.
- Đánh giá robustness ở nhiều mức SNR và môi trường nhiễu khác nhau.
