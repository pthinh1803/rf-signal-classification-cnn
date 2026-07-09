# Kiến trúc TFDACA-Lite Net

## Mục tiêu thiết kế

Mô hình được thiết kế cho bài toán phân loại 12 loại tín hiệu RF/radar từ ảnh
spectrogram RGB. Ràng buộc chính là giữ tổng số tham số dưới 100.000 để mô hình
có tiềm năng triển khai trên thiết bị tài nguyên hạn chế.

Các mục tiêu kiến trúc:

- Học đặc trưng cục bộ trên ảnh phổ thời gian - tần số.
- Giữ số tham số thấp bằng depthwise separable convolution.
- Dùng attention để nhấn mạnh vùng thời gian/tần số quan trọng.
- So sánh hàm kích hoạt thích nghi ACONC với baseline ReLU.
- Tránh classifier head quá lớn bằng global average pooling.

## Sơ đồ tổng thể

```mermaid
flowchart LR
    A["RGB spectrogram<br/>3 x 224 x 224"] --> B["Stem<br/>Conv 3x3, stride 2<br/>16 channels"]
    B --> C["Stage 1<br/>2 InvResAttention<br/>24 channels"]
    C --> D["Stage 2<br/>2 InvResAttention<br/>32 channels"]
    D --> E["Stage 3<br/>2 InvResAttention<br/>48 channels"]
    E --> F["Stage 4<br/>2 InvResAttention<br/>64 channels"]
    F --> G["Fuse<br/>Conv 1x1<br/>80 channels"]
    G --> H["Global Average Pooling"]
    H --> I["Dropout 0.4"]
    I --> J["Linear<br/>12 classes"]
```

<p align="center">
  <img src="../images/model.png" alt="Kiến trúc model TFDACA-Lite Net" width="780">
</p>

## Cấu hình stage

| Thành phần | Đầu vào | Đầu ra | Ghi chú |
|---|---:|---:|---|
| Stem | 3 | 16 | Conv 3x3, stride 2 |
| Stage 1 | 16 | 24 | 2 khối InvResAttention |
| Stage 2 | 24 | 32 | 2 khối InvResAttention |
| Stage 3 | 32 | 48 | 2 khối InvResAttention |
| Stage 4 | 48 | 64 | 2 khối InvResAttention |
| Fuse | 64 | 80 | Conv 1x1 |
| Head | 80 | 12 | GAP, dropout, linear |

Mỗi stage gồm hai block. Block đầu dùng stride 2 để giảm kích thước không gian;
block thứ hai dùng stride 1 và có residual connection nếu số kênh không đổi.

## InvResAttentionBlock

Một `InvResAttentionBlock` gồm:

1. **Expand 1x1 convolution:** tăng số kênh với tỷ lệ mở rộng 2.
2. **Depthwise 3x3 convolution:** trích xuất đặc trưng cục bộ với chi phí thấp.
3. **Project 1x1 convolution:** chiếu đặc trưng về số kênh đầu ra.
4. **TFDACA-Lite attention:** tạo attention map theo thời gian và tần số.
5. **Residual connection:** dùng khi stride bằng 1 và input/output channel bằng
   nhau.

Thiết kế này giống tinh thần MobileNet: tăng khả năng biểu diễn ở không gian
ẩn, nhưng giảm chi phí bằng depthwise convolution.

## TFDACA-Lite Attention

TFDACA là viết tắt của Time-Frequency Dual-Axis Channel Attention. Ý tưởng là
tách ngữ cảnh theo hai trục:

- Trục thời gian: average pooling theo chiều rộng.
- Trục tần số: average pooling theo chiều cao.

Hai nhánh này được xử lý bằng convolution bất đối xứng:

- Nhánh thời gian dùng kernel `3 x 1`.
- Nhánh tần số dùng kernel `1 x 3`.

Sau đó hai nhánh được cộng bằng broadcasting, project bằng convolution `1 x 1`,
qua sigmoid để tạo attention map, rồi nhân element-wise với feature map gốc.

Với số kênh `C` và reduction ratio `4`, số tham số xấp xỉ:

```text
TFDACA params = 7C^2 / 4
```

Mục tiêu của module này là giúp model tập trung vào các vùng phổ quan trọng mà
không tăng quá nhiều tham số.

## ACONC Activation

ACONC là hàm kích hoạt thích nghi có tham số học được theo từng kênh:

```text
ACONC(x) = (p1 - p2) * x * sigmoid(beta * (p1 - p2) * x) + p2 * x
```

Trong đó:

- `p1` và `p2` điều chỉnh hai nhánh tuyến tính.
- `beta` điều chỉnh độ sắc của hàm kích hoạt.
- Các tham số được học riêng theo từng kênh.

So với ReLU, ACONC không triệt tiêu hoàn toàn vùng âm theo cách cố định. Nó có
thể học dạng gần ReLU, gần tuyến tính hoặc dạng kích hoạt mềm hơn tùy dữ liệu.

## So sánh ReLU và ACONC

| Tiêu chí | ReLU | ACONC |
|---|---|---|
| Tham số học thêm | Không | Có `p1`, `p2`, `beta` |
| Chi phí tính toán | Thấp hơn | Cao hơn nhẹ |
| Độ linh hoạt | Cố định | Thích nghi theo kênh |
| Tổng tham số model | 94.716 | 98.460 |
| Reference accuracy | 90.03% | 90.48% |

ACONC thêm 3.744 tham số, tương đương khoảng 3.95% so với baseline ReLU, nhưng
vẫn giữ mô hình dưới 100.000 tham số.

## Head phân loại

Phần classifier gồm:

```text
AdaptiveAvgPool2d(1 x 1)
        |
Dropout(p = 0.4)
        |
Linear(80, 12)
```

Global average pooling giúp giảm số tham số vì classifier chỉ nhận vector 80
chiều thay vì flatten toàn bộ feature map.

## Lý do chọn thiết kế nhẹ

Trong bài toán giám sát phổ tần hoặc nhận dạng tín hiệu thời gian thực, mô hình
có thể cần chạy trên thiết bị có giới hạn bộ nhớ, năng lượng hoặc độ trễ. Vì
vậy, mô hình nhẹ có lợi thế:

- Giảm dung lượng checkpoint.
- Giảm chi phí suy luận.
- Dễ tối ưu cho TorchScript/ONNX.
- Phù hợp hơn với edge deployment.

## Hạn chế kiến trúc

- Mô hình vẫn nhầm lẫn ở nhóm điều chế số có phổ gần nhau.
- Attention hiện chỉ ở mức nhẹ, chưa có cơ chế long-range như Transformer.
- Chưa có benchmark latency thực tế trên thiết bị nhúng.
- Chưa có phân tích explainability như Grad-CAM hoặc attention heatmap.
