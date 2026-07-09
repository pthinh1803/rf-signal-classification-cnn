# Dataset Documentation

## Tổng quan

Dataset trong báo cáo được xây dựng từ các ảnh spectrogram RGB biểu diễn tín
hiệu RF/radar trong miền thời gian - tần số. Trục ngang biểu diễn thời gian,
trục dọc biểu diễn tần số và cường độ màu biểu diễn năng lượng phổ tại từng vị
trí.

Repository public không chứa dataset gốc. Mã nguồn chỉ giả định rằng người dùng
đã chuẩn bị sẵn ảnh theo cấu trúc `ImageFolder` của Torchvision.

## Quy mô được báo cáo

| Thuộc tính | Giá trị |
|---|---:|
| Tổng số ảnh | 76.800 |
| Số lớp | 12 |
| Số ảnh mỗi lớp | 6.400 |
| Tỷ lệ train/validation | 80/20 |
| Kích thước đầu vào | 224 x 224 |
| Số kênh | 3 kênh RGB |

Theo mô tả dataset, mỗi lớp có 5.120 ảnh train và 1.280 ảnh validation. Báo cáo
classification về sau ghi nhận tổng số mẫu validation là 15.360, phù hợp với
20% của 76.800 ảnh.

## Danh sách lớp

Thứ tự lớp trong code phải khớp với `source/rf_signal_classification/constants.py`.

| STT | Lớp | Nhóm | Mô tả ngắn |
|---:|---|---|---|
| 1 | 16-QAM | Điều chế số | Điều chế biên độ vuông góc 16 mức |
| 2 | B-FM | Điều chế tương tự | Broadcast frequency modulation |
| 3 | BPSK | Điều chế số | Binary phase-shift keying |
| 4 | Barker | Radar | Dạng mã Barker có tự tương quan tốt |
| 5 | CPFSK | FSK pha liên tục | Continuous phase frequency-shift keying |
| 6 | DSB-AM | Điều chế tương tự | Double-sideband amplitude modulation |
| 7 | GFSK | FSK pha liên tục | Gaussian frequency-shift keying |
| 8 | LFM | Radar | Linear frequency modulation |
| 9 | PAM4 | Điều chế số | Pulse-amplitude modulation 4 mức |
| 10 | QPSK | Điều chế số | Quadrature phase-shift keying |
| 11 | Rect | Radar | Xung chữ nhật |
| 12 | StepFM | Radar | Step frequency modulation |

## Cấu trúc thư mục

```text
dataset/
├── train/
│   ├── 16-QAM/
│   ├── B-FM/
│   ├── BPSK/
│   ├── Barker/
│   ├── CPFSK/
│   ├── DSB-AM/
│   ├── GFSK/
│   ├── LFM/
│   ├── PAM4/
│   ├── QPSK/
│   ├── Rect/
│   └── StepFM/
└── val/
    ├── 16-QAM/
    ├── B-FM/
    ├── BPSK/
    ├── Barker/
    ├── CPFSK/
    ├── DSB-AM/
    ├── GFSK/
    ├── LFM/
    ├── PAM4/
    ├── QPSK/
    ├── Rect/
    └── StepFM/
```

`ImageFolder` sắp xếp lớp theo thứ tự alphabet. Vì vậy repo kiểm tra thứ tự lớp
để tránh trường hợp checkpoint hoặc dataset bị đảo nhãn.

## Tiền xử lý

Pipeline validation:

1. Resize ảnh về `224 x 224`.
2. Chuyển ảnh thành tensor `C x H x W`.
3. Chuẩn hóa từng kênh với mean `0.5` và standard deviation `0.5`.

Pipeline train:

1. Resize ảnh về `224 x 224`.
2. Chuyển ảnh thành tensor.
3. Dịch ảnh theo trục thời gian bằng `RandomTimeShift`.
4. Áp dụng `RandomErasing` để mô phỏng mất thông tin cục bộ.
5. Chuẩn hóa từng kênh.

<p align="center">
  <img src="../images/augmentation-examples.png" alt="Ví dụ augmentation trên spectrogram" width="760">
</p>

## Lý do không dùng một số augmentation

Không phải mọi augmentation ảnh đều phù hợp với spectrogram RF:

- Lật dọc làm đảo trục tần số, có thể làm sai ý nghĩa vật lý.
- Lật ngang có thể làm đảo thứ tự thời gian nếu không có giả định đối xứng.
- Xoay ảnh làm trộn hai trục thời gian và tần số.
- Color jitter tùy tiện có thể làm sai quan hệ giữa màu và năng lượng phổ.

Vì vậy code public dùng time shift và random erasing ở mức kiểm soát thay vì
áp dụng các biến đổi ảnh tổng quát.

## Class Weighting và Balanced Sampling

Dataset được mô tả là cân bằng, nhưng code vẫn hỗ trợ:

- `--class-weighting`: dùng trọng số lớp trong CrossEntropyLoss.
- `--balanced-sampling`: dùng WeightedRandomSampler cho train loader.

Hai lựa chọn này hữu ích khi người dùng thay dataset hoặc chỉ có một subset
không cân bằng.

## Lưu ý public

- Dataset gốc không được commit.
- Không commit ảnh spectrogram nếu chúng thuộc dataset riêng tư.
- Checkpoint `.pt` và `.pth` đã được ignore.
- Kết quả trong `results/reference_metrics.json` là mốc tham chiếu từ báo cáo,
  không phải kết quả tái chạy trong repo này.
