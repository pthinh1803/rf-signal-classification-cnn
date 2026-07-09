# Results

## Trạng thái kết quả

`reference_metrics.json` chứa số liệu tham chiếu được trích lại từ báo cáo dự
án. Đây là kết quả **reference only**, chưa được tái lập trong repository public
vì dataset gốc và checkpoint không được cung cấp.

Kết quả do mã nguồn tạo mới nên được đặt trong:

```text
results/runs/
```

Thư mục này đã được ignore vì có thể chứa checkpoint và artifact dung lượng lớn.

## Metric tham chiếu

| Metric | Giá trị |
|---|---:|
| Model | TFDACA-Lite Net (RaCoM Advanced) |
| Activation | ACONC |
| Learnable parameters | 98.460 |
| Validation accuracy | 0.9048 |
| Macro precision | 0.9070 |
| Macro recall | 0.9045 |
| Macro F1-score | 0.9044 |
| Weighted F1-score | 0.9046 |
| Validation samples | 15.360 |

<p align="center">
  <img src="../images/training-loss.png" alt="Training và validation loss" width="48%">
  <img src="../images/training-accuracy.png" alt="Training và validation accuracy" width="48%">
</p>

## Diễn giải đường cong huấn luyện

Training loss giảm mạnh trong các epoch đầu, cho thấy mô hình nhanh chóng học
được đặc trưng chính của ảnh spectrogram. Validation loss cũng giảm sớm và dao
động quanh một ngưỡng ổn định.

Validation accuracy đạt gần 90% từ khoảng epoch 15-24 và sau đó gần như bão hòa.
Trong khi đó training accuracy tiếp tục tăng đến cuối quá trình huấn luyện. Điều
này cho thấy có overfitting nhẹ, nhưng validation accuracy vẫn duy trì ở mức
cao.

## Confusion Matrix

<p align="center">
  <img src="../images/confusion-matrix.png" alt="Confusion matrix mô hình tham chiếu" width="780">
</p>

Các lớp có đường chéo chính rất cao gồm `LFM`, `Barker`, `B-FM`, `GFSK`,
`CPFSK`, `DSB-AM`, `Rect`, và `StepFM`. Các lỗi lớn nhất tập trung ở nhóm điều
chế số.

## Classification Report

| Lớp | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 16-QAM | 0.7193 | 0.7648 | 0.7414 | 1250 |
| B-FM | 0.9921 | 0.9767 | 0.9844 | 1289 |
| BPSK | 0.8997 | 0.7302 | 0.8062 | 1290 |
| Barker | 0.9837 | 0.9945 | 0.9891 | 1275 |
| CPFSK | 0.9807 | 0.9645 | 0.9725 | 1210 |
| DSB-AM | 0.9809 | 0.9572 | 0.9688 | 1309 |
| GFSK | 0.9856 | 0.9872 | 0.9864 | 1252 |
| LFM | 1.0000 | 0.9992 | 0.9996 | 1311 |
| PAM4 | 0.8169 | 0.7849 | 0.8006 | 1302 |
| QPSK | 0.7701 | 0.7793 | 0.7747 | 1255 |
| Rect | 0.9476 | 0.9701 | 0.9587 | 1385 |
| StepFM | 0.9795 | 0.9451 | 0.9620 | 1312 |

Tổng số mẫu validation trong classification report là 15.360.

## Nhóm lớp mạnh

| Lớp | Nhận xét |
|---|---|
| LFM | Có đặc trưng tuyến tính rõ ràng, gần như không bị nhầm |
| Barker | Mẫu mã có đặc trưng tự tương quan mạnh |
| B-FM | Phổ ổn định, ít chồng lấn với nhóm điều chế số |
| GFSK / CPFSK | Dạng FSK pha liên tục đủ khác biệt |
| Rect / StepFM | Phân biệt tốt, nhưng vẫn có nhầm lẫn giữa hai lớp radar này |

## Nhóm lớp khó

| Lớp | Vấn đề chính |
|---|---|
| 16-QAM | Dễ nhầm với QPSK, PAM4 và BPSK trong điều kiện phổ gần nhau |
| QPSK | Đặc trưng pha có thể chồng lấn với các điều chế số khác |
| PAM4 | Biên độ nhiều mức dễ bị nhiễu làm mờ ranh giới |
| BPSK | Recall thấp nhất trong nhóm được báo cáo |

Những lớp này đều thuộc nhóm điều chế số hoặc có cấu trúc phổ tương đối gần
nhau. Khi SNR thấp hoặc phổ bị biến dạng, model khó tách rời ranh giới lớp.

## So sánh ACONC và ReLU

| Tiêu chí | ACONC | ReLU | Chênh lệch |
|---|---:|---:|---:|
| Số tham số | 98.460 | 94.716 | +3.744 |
| Accuracy | 0.9048 | 0.9003 | +0.0045 |
| Precision | 0.9087 | 0.9048 | +0.0039 |
| Recall | 0.9045 | 0.8999 | +0.0046 |
| F1-score | 0.9046 | 0.8996 | +0.0050 |

ACONC cải thiện nhẹ nhưng nhất quán so với ReLU. Lợi thế chính là khả năng học
hàm kích hoạt thích nghi theo từng kênh, giúp mô hình ổn định hơn ở giai đoạn
hội tụ đầu.

## Cách tạo kết quả mới

Sau khi chuẩn bị dataset, chạy:

```powershell
python -m rf_signal_classification.train `
  --data-dir C:\path\to\dataset `
  --output-dir ..\results\runs\aconc `
  --activation aconc
```

Sau đó đánh giá checkpoint:

```powershell
python -m rf_signal_classification.evaluate `
  --data-dir C:\path\to\dataset `
  --checkpoint ..\results\runs\aconc\best.pt `
  --output-dir ..\results\runs\aconc\evaluation
```

Artifact đánh giá mới sẽ gồm:

- `metrics.json`
- `classification_report.json`
- `confusion_matrix.png`

Không commit checkpoint hoặc artifact lớn nếu chúng chứa dữ liệu riêng tư hoặc
có dung lượng lớn.
