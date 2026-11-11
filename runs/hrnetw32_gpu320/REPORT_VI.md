# Báo cáo huấn luyện HRNetV2-W32 phân đoạn hạt

Ngày báo cáo: 05/11/2026. Run: `runs/hrnetw32_gpu320`.

## 1. Kết quả chính

Huấn luyện đã hoàn tất **150/150 epoch**, được xác nhận bằng 150 dòng dữ liệu trong `history.csv` và thông báo hoàn tất trong `train.log`.

- **Mô hình tốt nhất: epoch 69 (unfreeze), foreground mIoU = 49.95%.**
- Recall trung bình ba lớp hạt (foreground mPA): **68.57%**.
- Epoch cuối: foreground mIoU **47.45%**.
- File dùng để dự đoán tiếp: `best.pt`, được chọn theo mIoU validation cao nhất, không phải trọng số epoch 150.
- Các điểm số dưới đây là **validation trên 8 ảnh**, chưa phải kết quả trên tập test độc lập.

## 2. Dữ liệu và cách chia tập

| Hạng mục | Giá trị |
|---|---|
| Ảnh có nhãn được xuất | 49 |
| Train / validation | 41 / 8 ảnh gốc |
| Ảnh không có annotation trong XML bị bỏ qua | 0000000170C.jpg |
| Lớp | 0: Background, 1: Brush, 2: Burr, 3: Cast |
| Pixel chồng nhãn khác lớp | 1,521, gán 255 để bỏ qua |
| Vùng ngoài mask | Nền, theo xác nhận đã gán nhãn đầy đủ của người dùng |
| Tăng cường dữ liệu | 1 bản gốc + 8 biến thể cho mỗi ảnh train |
| Số mẫu mỗi epoch | 41 × 9 = 369; batch 1 |
| Seed chia tập | 42 |

Chia tập trước tăng cường dữ liệu; validation không có ảnh tăng cường. Mỗi epoch đánh giá trên cùng 8 ảnh. Chưa xác minh việc các ảnh có chung nguồn mẫu hoặc cùng trường quan sát có nằm ở cả hai tập hay không.

Ảnh validation: `0000000151C`, `0000000169C`, `0000000172C`, `0000000179C`, `0000000181C`, `0000000185C`, `0000000193C`, `0000000195C`.

## 3. Cấu hình thực nghiệm

| Tham số | Cấu hình |
|---|---|
| Mô hình | HRNet-W32 trích xuất đặc trưng đa độ phân giải, ghép đặc trưng và lớp Conv 1×1 ra 4 lớp |
| Khởi tạo | ImageNet, `hrnet_w32.ms_in1k` từ timm |
| Đầu vào | 320×320, giữ tỷ lệ bằng letterbox; padding bỏ qua trong loss/metrics |
| Giai đoạn 1 | 50 epoch freeze backbone, học lớp đầu ra |
| Giai đoạn 2 | 100 epoch unfreeze toàn bộ mô hình |
| Batch size | 1 ở cả hai giai đoạn |
| Optimizer | Adam, LR ban đầu 0.0001; tạo lại optimizer khi đổi giai đoạn |
| Loss | Cross-entropy, ignore_index=255 |
| Giảm LR | ReduceLROnPlateau theo validation loss, factor 0.5, patience 10 |
| Early stopping | Tắt |
| GPU | NVIDIA GeForce GTX 1050 Ti 4 GB |
| Phần mềm | PyTorch 2.7.1+cu118; phiên bản các gói lưu trong requirements-gpu-lock.txt |

LR thực tế qua từng epoch không được lưu trong history. Cấu hình này là bản thích nghi của project; không phải tái lập chính xác một nghiên cứu gốc.

## 4. Chỉ số mô hình tốt nhất — epoch 69

| Lớp | IoU | Recall (PA) | Precision | Dice/F1 pixel | Pixel nhãn thật |
|---|---:|---:|---:|---:|---:|
| Background | 99.16% | 99.50% | 99.65% | 99.58% | 587,370 |
| Brush | 66.20% | 83.56% | 76.11% | 79.66% | 2,878 |
| Burr | 33.44% | 38.92% | 70.35% | 50.12% | 11,998 |
| Cast | 50.20% | 83.21% | 55.86% | 66.85% | 12,152 |

**Foreground mIoU: 49.95%; foreground mPA: 68.57%.** Hai giá trị này lấy trung bình không trọng số của Brush, Burr, Cast, không tính nền.

- IoU = TP / (TP + FP + FN): độ khớp vùng dự đoán và nhãn thật.
- Recall = TP / (TP + FN): tỷ lệ pixel thật của lớp được tìm đúng.
- Precision = TP / (TP + FP): tỷ lệ pixel dự đoán cho lớp là đúng.
- Dice/F1 = 2TP / (2TP + FP + FN).

Precision và Dice được tính từ confusion matrix lưu sẵn. Đây là chỉ số pixel, không phải độ chính xác đếm hoặc nhận dạng từng hạt. Confusion matrix được cộng trên toàn bộ validation sau resize; không phải trung bình IoU riêng từng ảnh. Pixel 255 bị loại.

## 5. Diễn biến huấn luyện

| Epoch | Giai đoạn | Train CE | Validation CE | Foreground mIoU |
|---|---|---:|---:|---:|
| 1 | freeze | 0.3982 | 0.2147 | 0.00% |
| 25 | freeze | 0.0723 | 0.0643 | 41.73% |
| 44 | freeze | 0.0642 | 0.0642 | 43.81% |
| 50 | freeze | 0.0628 | 0.0638 | 42.22% |
| 51 | unfreeze | 0.0635 | 0.0593 | 37.31% |
| 60 | unfreeze | 0.0125 | 0.1287 | 47.99% |
| 69 | unfreeze | 0.0073 | 0.1575 | 49.95% |
| 75 | unfreeze | 0.0045 | 0.1762 | 47.62% |
| 100 | unfreeze | 0.0025 | 0.2494 | 47.81% |
| 125 | unfreeze | 0.0020 | 0.2954 | 48.32% |
| 150 | unfreeze | 0.0018 | 0.3202 | 47.45% |

Giai đoạn freeze tốt nhất ở epoch 44, mIoU 43.81%. Unfreeze nâng đỉnh lên 49.95%, tăng 6.14 điểm phần trăm.

Sau epoch 69, không epoch nào vượt được đỉnh này. Train CE tiếp tục giảm xuống 0.0018, trong khi validation CE tăng lên 0.3202 ở epoch 150 và mIoU cuối thấp hơn đỉnh. Đây là **dấu hiệu học quá khớp**: khớp tập train tốt hơn nhưng không cải thiện khả năng tổng quát trên validation. Không thể kết luận chỉ từ train loss rằng mô hình đã tốt.

## 6. Phân tích lỗi

Ma trận nhầm lẫn tại epoch tốt nhất: **hàng là nhãn thật, cột là dự đoán**.

| Nhãn thật / Dự đoán | Background | Brush | Burr | Cast |
|---|---:|---:|---:|---:|
| Background | 584,462 | 755 | 1,022 | 1,131 |
| Brush | 473 | 2,405 | 0 | 0 |
| Burr | 469 | 0 | 4,670 | 6,859 |
| Cast | 1,094 | 0 | 946 | 10,112 |

- **Brush tốt nhất trong ba lớp hạt:** IoU 66.20%, recall 83.56%.
- **Burr là điểm yếu chính:** IoU 33.44%, recall 38.92%. Có 6,859 / 11,998 pixel Burr bị dự đoán thành Cast (**57.17%** pixel Burr thật).
- **Cast:** recall 83.21%, nhưng IoU chỉ 50.20%; nhiều pixel Burr bị gán thành Cast làm vùng Cast dự đoán dư.
- Nền có IoU 99.16%, nhưng nền chiếm **95.60%** pixel đánh giá hợp lệ. Vì vậy điểm nền cao không đại diện cho chất lượng phân loại hạt.

## 7. Ảnh minh họa

![Ảnh gốc, nhãn thật và dự đoán của mô hình tốt nhất](best_preview.png)

Từ trái sang phải: ảnh gốc, nhãn thật (GT), dự đoán. Đen là nền; xanh lục là Brush; đỏ là Burr; xanh tím là Cast; xám trong GT là vùng bỏ qua. Đây chỉ là một ảnh validation, không đại diện toàn bộ 8 ảnh. Ảnh minh họa đã cắt bỏ padding và đưa dự đoán về kích thước ảnh gốc bằng nearest-neighbor; GT hiển thị ở độ phân giải gốc. Chỉ số phía trên vẫn được tính ở độ phân giải train 320, không tính padding.

## 8. Kết luận và hướng thử tiếp

Mô hình đã học được phân đoạn các lớp hạt, nhưng foreground mIoU **49.95%** và lỗi Burr–Cast cho thấy chất lượng còn hạn chế. Giữ `best.pt` ở epoch 69 làm baseline; không xem epoch cuối là mô hình tốt nhất.

Các thử nghiệm tiếp theo được đề xuất, **chưa thực hiện trong lượt này**:

1. Xem dự đoán của toàn bộ 8 ảnh validation, ưu tiên các vùng Burr bị nhầm thành Cast; kiểm tra tính nhất quán giữa hai lớp.
2. Thử LR nhỏ hơn khi unfreeze và bật early stopping để giảm số epoch không cải thiện. So sánh trên cùng split, thay đổi từng yếu tố một.
3. Thử độ phân giải cao hơn nếu bộ nhớ cho phép để giữ chi tiết hạt nhỏ; cần kiểm tra bộ nhớ trước.
4. Đánh giá thêm bằng tập test độc lập hoặc cross-validation có chia nhóm theo nguồn mẫu. Chỉ 8 ảnh validation và việc chọn checkpoint trên chính tập này khiến điểm số chưa đủ để khẳng định hiệu năng ngoài thực tế.

Chưa đo FPS, độ trễ suy luận hoặc tổng thời gian train một cách có kiểm soát; log không có timestamp từng epoch. Kết quả kiểm tra một bước GPU trước đó không được coi là benchmark suy luận.

## 9. File gốc để đối chiếu

- [Trọng số mô hình tốt nhất](best.pt)
- [Chỉ số mô hình tốt nhất](best_metrics.json)
- [Lịch sử đủ 150 epoch](history.csv)
- [Log huấn luyện](train.log)
- [Cấu hình](config.json)
- [Danh sách chia tập](split.json)
- [Báo cáo chuyển nhãn](../../data/conversion_report.json)
- [Phiên bản thư viện](../../requirements-gpu-lock.txt)
