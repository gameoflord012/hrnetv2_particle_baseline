# Hướng dẫn cài đặt và chạy trên máy mới (Windows PowerShell)

Giải nén toàn bộ ZIP, mở PowerShell trong thư mục chứa `train.py`.
Nên đặt project trên ổ còn nhiều dung lượng. Không cần dùng đường dẫn ổ D của máy tác giả.

## 1. Dữ liệu hiện tại

- `images/`: ảnh gốc và `instances_default.json` COCO.
- Không cần tạo mask PNG hoặc chuyển đổi XML.
- `data/`, `data_audit/`, kết quả trong `runs/` và ZIP hiện có thuộc pipeline cũ.
- ZIP chưa được đóng gói lại; dùng mã nguồn hiện tại để đọc COCO.

## 2. Tạo môi trường

Cài Python 3.12 64-bit trước. Các lệnh sau chạy tại thư mục project:

```powershell
py -3.12 -m venv .venv-gpu
New-Item -ItemType Directory -Force .tmp-install | Out-Null
$env:TEMP = Join-Path $PWD.Path '.tmp-install'
$env:TMP = $env:TEMP
$env:HF_HOME = Join-Path $PWD.Path '.cache/huggingface'
$env:TORCH_HOME = Join-Path $PWD.Path '.cache/torch'
$env:OMP_NUM_THREADS = '2'
```

Các biến trên chỉ có hiệu lực trong phiên PowerShell hiện tại; đặt lại khi mở cửa sổ mới nếu muốn file tải tạm và cache nằm trong project.

### Máy có NVIDIA GPU — cấu hình đã chạy trên GTX 1050 Ti

Cần driver NVIDIA hoạt động (`nvidia-smi`). Cài các phiên bản đã dùng:

```powershell
.\.venv-gpu\Scripts\python.exe -m pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv-gpu\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv-gpu\Scripts\python.exe -m pip check
.\.venv-gpu\Scripts\python.exe -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

Gói PyTorch GPU tải khoảng 2,8 GB, sau giải nén cần nhiều GB hơn. Cấu hình này đã kiểm tra trên GTX 1050 Ti; chưa kiểm tra trên GPU khác. `requirements-gpu-lock.txt` ghi các phiên bản của môi trường gốc để đối chiếu, không chứa bộ cài.

### Máy không có NVIDIA GPU

Thay lệnh cài torch phía trên bằng lệnh CPU sau, rồi cài `requirements.txt`:

```powershell
.\.venv-gpu\Scripts\python.exe -m pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv-gpu\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
```

Tên thư mục vẫn là `.venv-gpu` để giữ thống nhất các lệnh. `train.py` tự chọn CPU khi CUDA không khả dụng; train CPU sẽ chậm. Không chạy `check_gpu.py` trên máy CPU.

## 3. Đọc COCO trực tiếp

Mặc định dùng `images/instances_default.json` và ảnh trong `images/`.
Đổi đường dẫn bằng `--annotations <file.json> --images <thu_muc_anh>`.
JSON hiện có 113 ảnh: 64 có annotation, 49 không annotation bị bỏ qua.
Brush/Burr/Cast được ánh xạ theo tên; Chip chưa có annotation nên chưa train.
Vùng chồng khác lớp bị bỏ qua (255); instance cùng lớp được gộp.

Mặc định vùng ngoài annotation bị bỏ qua. Các lệnh train bên dưới dùng
`--verified-background`: chỉ dùng khi đã xác nhận vùng ngoài annotation là nền.
Mask chỉ được tạo từng ảnh trong RAM, không cache cả tập.
`--workers 0` mặc định giúp giảm RAM trên Windows.

Dùng thư mục `--out` mới. Split cũ không tương thích; split mới lưu COCO image ID
và checksum JSON, kiểm tra lại mỗi lần chạy.

## 4. Chạy thử trước khi train

Kiểm tra một bước GPU (không tải ImageNet, không lưu checkpoint):

```powershell
.\.venv-gpu\Scripts\python.exe check_gpu.py --size 320
```

Kiểm tra cả train và validation, dùng được cho GPU hoặc CPU:

```powershell
.\.venv-gpu\Scripts\python.exe -u train.py --annotations images/instances_default.json --images images --verified-background --out runs/smoke_friend --size 320 --init random --freeze-epochs 0 --unfreeze-epochs 1 --unfreeze-batch-size 1 --max-train-batches 1 --workers 0
```

Đây chỉ là kiểm tra luồng chạy, không phải kết quả chất lượng.

## 5. Huấn luyện mới

```powershell
.\.venv-gpu\Scripts\python.exe -u train.py --annotations images/instances_default.json --images images --verified-background --out runs/hrnetw32_friend --size 320 --init imagenet --freeze-epochs 50 --unfreeze-epochs 100 --freeze-batch-size 1 --unfreeze-batch-size 1 --patience 20 --workers 0 2>&1 | Tee-Object -FilePath train_friend.log
```

- Lần đầu cần mạng để tải trọng số ImageNet vào cache. Không cần tải lại gói PyTorch.
- 56 ảnh train, 8 ảnh validation; seed 42. Chỉ train được tăng cường thành 504 mẫu/epoch.
- Freeze 50 epoch: khóa backbone, học lớp đầu ra. Unfreeze: học toàn bộ mô hình tối đa 100 epoch.
- Tự dừng sau 20 epoch unfreeze liên tiếp không có mIoU validation tốt nhất mới. `--patience 0` tắt tự dừng; lượt kết quả đính kèm đã dùng giá trị 0.
- Mỗi lần thử dùng một `--out` mới để tránh ghi đè kết quả. Script chưa hỗ trợ resume; lệnh này khởi tạo lại từ ImageNet, không tiếp tục từ `best.pt` đính kèm.
- Cấu hình 320, batch 1 đã chạy trên GTX 1050 Ti 4 GB. Nếu thiếu bộ nhớ, thử size 256 hoặc đóng ứng dụng dùng GPU.
- Lệnh chạy trong cửa sổ hiện tại: giữ cửa sổ mở và tránh cho máy Sleep. Ctrl+C tại cửa sổ train sẽ dừng train.

## 6. Theo dõi và đọc kết quả

Ở cửa sổ PowerShell khác, cùng thư mục project:

```powershell
Get-Content .\train_friend.log -Tail 10 -Wait
```

Ctrl+C ở cửa sổ chỉ xem log không dừng train.

Trong thư mục output:

- `history.csv`: CE train, CE validation và mIoU/mPA mỗi epoch.
- `best_metrics.json`: điểm của checkpoint tốt nhất.
- `best_preview.png`: trái=ảnh gốc, giữa=nhãn thật, phải=dự đoán; chỉ cập nhật khi có đỉnh mIoU mới.
- `best.pt`: trọng số tốt nhất theo validation, không nhất thiết là epoch cuối.
- `config.json`, `split.json`: cấu hình và danh sách chia tập.

CE càng thấp càng tốt; foreground mIoU càng cao càng tốt, trung bình trên Brush/Burr/Cast, không tính nền. Các chỉ số là validation, chưa phải test độc lập.

## 7. Kết quả có sẵn

Mở [báo cáo đầy đủ](runs/hrnetw32_gpu320/REPORT_VI.md).
Lượt gốc hoàn tất 150 epoch; tốt nhất epoch 69, foreground mIoU 49,95%; epoch cuối 47,45%.
Không cần chạy lại để xem các kết quả này. Project hiện chưa có chương trình dòng lệnh dự đoán ảnh mới từ `best.pt`.

Ảnh preview mới được cắt padding và đưa về kích thước ảnh gốc; không đổi cách tính loss/IoU hoặc mask train. Tự dừng mặc định là 20 epoch unfreeze không có đỉnh mIoU mới.
