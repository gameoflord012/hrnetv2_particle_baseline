# Chuyển project sang máy khác

Gói ZIP chứa mã nguồn, config, requirements, toàn bộ ảnh gốc và annotation trong
`images/`, các model `.pt` và kết quả trong `runs/` (kể cả validation previews).
Không cần Git hoặc Git LFS để giải nén và dùng gói này.
Không kèm `.venv`, cache, `.git`, dữ liệu mask cũ trong `data/`, hoặc ZIP cũ.

## Tạo gói trên máy hiện tại

Dừng train trước khi đóng gói để checkpoint và kết quả nhất quán.
Script dùng thư viện chuẩn Python, không cần cài thêm dependency:

```powershell
python package_project.py
# Chỉ mang theo model và kết quả của một lượt train:
python package_project.py --run validation_previews
```

ZIP và checksum SHA256 được tạo trong `dist/`. Script kiểm tra tính toàn vẹn
của ZIP sau khi nén, không ghi đè gói đã tồn tại. `PACKAGE_MANIFEST.json` trong
gói liệt kê từng file, kích thước và SHA256. Thư mục `dist/` không đưa lên Git.

## Trên máy mới

1. Giải nén ZIP, mở PowerShell trong thư mục `hrnetv2_particle_baseline`.
2. Cài Python, tạo môi trường và cài PyTorch phù hợp máy theo `RUN_VI.md`, rồi
   cài `requirements.txt`. Không sao chép môi trường Python từ máy cũ.
3. Xem kết quả có sẵn trong `runs/`. Để xuất lại ảnh validation của model đã train:

```powershell
.\.venv-gpu\Scripts\python.exe export_validation.py --run runs/validation_previews
```

Lệnh trên nạp model đóng gói, không tải ImageNet và không train lại. Máy CPU cũng
chạy được, chậm hơn GPU. Nếu chọn lượt train khác lúc đóng gói, đổi `--run` tương ứng.

Chỉnh `config.py` để train lượt mới và chọn thư mục output mới. `best.pt` chứa
trọng số và thông tin đánh giá, không chứa trạng thái optimizer/scheduler;
project hiện chưa hỗ trợ resume chính xác từ epoch đang dở.
Khởi tạo lượt mới với ImageNet có thể cần tải trọng số vì cache không nằm trong ZIP.

Các lượt cũ dùng đường dẫn tương đối phải được chạy từ thư mục project.
Nếu ảnh hoặc JSON đã chuyển vị trí, `export_validation.py` hỗ trợ ghi đè
`--images` và `--annotations`. Annotation phải khớp checksum của split đã lưu.
