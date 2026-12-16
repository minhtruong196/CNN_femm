# Dual-Airgap Vernier · FEMM 5

Mô phỏng và thử nghiệm topology hai stator của động cơ Vernier bằng FEMM 5 và NGNet. Mẫu làm việc là OPT, design VM_6_28. Miền tối ưu nằm trong chóp răng của hai stator.

Bản hiện tại đánh giá 20 bộ trọng số ngẫu nhiên để kiểm tra pipeline. GA 60 cá thể × 40 thế hệ là cấu hình đã thống nhất cho bước tiếp theo. Runner GA trên FEMM, cache và checkpoint thế hệ cần được triển khai trước khi chạy tối ưu đầy đủ.

[Chi tiết thuật toán và các điểm cần chuyên gia rà soát](docs/ALGORITHM.md)

## Chạy trong VS Code

1. Chọn Python đã cài thư viện trong requirements.txt.
2. Cài FEMM 5 và đặt dữ liệu đầu vào cục bộ theo bảng bên dưới.
3. Mở script tương ứng và bấm **Run Python File**.

| Script | Công việc | Thư mục kết quả |
| --- | --- | --- |
| [run_femm_to_test.py](code/run_femm_to_test.py) | 20 mẫu NGNet, 32 vị trí rotor/mẫu, tối đa 10 worker | data/femm5_ngnet |
| [run_femm_opt_checks.py](code/run_femm_opt_checks.py) | Ba OPT với Smart Mesh bật, so với Ansys và FEMM 4.2 đã lưu | data/femm5_checks/smart_on |
| [run_femm_dxf_check.py](code/run_femm_dxf_check.py) | Riêng opt1.dxf, Smart Mesh tắt, Min Angle 28° | data/femm5_checks/VM_6_29 |
| [femm_model.py](code/femm_model.py) | Đọc thông số, nhập model, quay rotor, gọi solver và mở preview | |
| [ngnet.py](code/ngnet.py) | Miền chóp răng và trường Gaussian chuẩn hóa | |

Runner NGNet mở một cửa sổ FEMM hiển thị OPT lúc đầu và mẫu vừa hoàn thành sau đó. Worker solve chạy ở nền. Đóng cửa sổ xem vẫn cho phép batch tiếp tục. Cửa sổ cập nhật sau mỗi case gồm 32 vị trí.

Các tùy chọn có thể dùng trong cấu hình Run của VS Code.

| Tùy chọn | Runner | Tác dụng |
| --- | --- | --- |
| --workers N | NGNet | Số case song song, mặc định 10 |
| --headless | NGNet | Chạy toàn bộ ở nền |
| --export-models-only | NGNet | Xuất 20 model từ weights.json, không solve |
| --smart-off | Ba OPT | Chạy Smart Mesh tắt và lưu ở data/femm5_checks |
| --compare-only | Riêng opt1 | Đối chiếu từ waveform đã có |

## Môi trường và dữ liệu đầu vào

FEMM mặc định ở C:/femm-qt/bin/femm_headless.exe. Biến môi trường FEMM5_EXE cho phép đổi đường dẫn. Preview dùng femm_gui.exe cùng thư mục và binding pyfemm/femm.py đi kèm bản cài.

Môi trường đã dùng gồm Python 3.13.7, NumPy 2.4.2, SciPy 1.17.0, Shapely 2.1.2 và Matplotlib 3.10.8. requirements.txt khai báo phiên bản tối thiểu theo API mà mã sử dụng.

| Đầu vào cục bộ | Vai trò |
| --- | --- |
| data/opt.dxf, data/opt1.dxf, data/opt2.dxf | Hình gốc của VM_6_28, VM_6_29, VM_6_30 |
| Maxwell_archive/OPT.aedt | Đọc hình học, vận hành, cuộn dây và B–H, không khởi động Ansys |
| data/femm_dxf_test | Waveform Ansys/FEMM 4.2, điện trở và mốc OPT cho so sánh và fitness |
| Maxwell_archive/OPT.aedtresults | Nguồn dự phòng nếu thiếu waveform Ansys đã xuất |

Mã NGNet dùng chung nằm ở code/ngnet.py. Mọi import Python của phần FEMM nằm trong code hoặc thư viện đã cài. AEDT vẫn là dữ liệu đầu vào cục bộ bắt buộc. Khi clone Git sang máy khác cần khôi phục các dữ liệu trên vào đúng đường dẫn.

## Kết quả và cách lưu

Batch test lưu weights.json, results.csv, waveforms.csv, một PNG/mẫu, best_candidate.fem và 20 model trong models/candidate_01.fem đến candidate_20.fem. Các model kiểm tra ở góc rotor đầu 6,42°. preview.fem phục vụ cửa sổ theo dõi.

Mỗi case dùng thư mục tạm riêng cho 32 vị trí rotor. Thư mục tạm được dọn sau khi case kết thúc. Bấm Run lần nữa dùng cùng seed và ghi lại cùng thư mục kết quả. Batch test hiện chưa có resume. Lần tối ưu đầy đủ sau này sẽ giữ model tốt nhất cùng kết quả, PNG và checkpoint đã thống nhất.

Lần chạy 20 case sau sửa vật liệu ghi đủ 640 điểm solve, mất khoảng 7 phút 37 giây trên máy hiện tại. Một lượt solve mẫu 01 chạy riêng mất 1,95 giây. Thời gian batch gồm chuẩn bị hình học, gán vật liệu, xử lý song song và xuất kết quả.

## Đối chiếu ba OPT

Cả hai chế độ dùng 32 vị trí, cùng dòng, tốc độ và góc đầu. Min Angle là 30° cho opt và opt2, 28° cho opt1. PF được tính từ waveform bằng cùng phép đạo hàm từ thông cho cả hai solver.

| Mẫu | Nguồn | Torque trung bình (N·m) | PF | Ripple (%) |
| --- | --- | ---: | ---: | ---: |
| opt | Ansys | 11,209 | 0,5131 | 4,82 |
| opt | FEMM 5 · Smart Off | 11,315 | 0,5024 | 6,01 |
| opt | FEMM 5 · Smart On | 11,318 | 0,4999 | 7,25 |
| opt1 | Ansys | 9,400 | 0,6685 | 12,80 |
| opt1 | FEMM 5 · Smart Off | 9,550 | 0,6613 | 17,72 |
| opt1 | FEMM 5 · Smart On | 9,688 | 0,6626 | 10,73 |
| opt2 | Ansys | 7,939 | 0,7455 | 8,49 |
| opt2 | FEMM 5 · Smart Off | 8,245 | 0,7412 | 9,47 |
| opt2 | FEMM 5 · Smart On | 8,311 | 0,7422 | 7,79 |

Sai số torque trung bình và PF đều dưới 5% trong ba ca đối chiếu. Ripple chưa đồng đều giữa hai chế độ. Chi tiết nằm trong data/femm5_checks/smart_on/smart_mesh_ripple.csv và các comparison.json.

## Rà soát và dọn dự án · 16/12/2026

- Giữ data/femm_dxf_test vì runner đang đọc dữ liệu trong đó. Thư mục khoảng 0,32 MB, được loại khỏi Git.
- Giữ dữ liệu nguồn, kết quả hợp lệ, 20 model phục vụ kiểm tra và Maxwell archive ở máy.
- Xóa bộ thử lỗ khí nhân tạo trong data/femm_to_test/femm5_import, cache Python và batch.log của lần gọi Ansys thất bại.
- Chuyển ảnh miền thiết kế sang data/femm5_ngnet/opt_design_domains.png.
- Đưa phần NGNet cần dùng từ archive vào code/ngnet.py, giữ nguyên phép tính trường và contour.
- Kết quả 20 mẫu trước khi sửa thiếu nhãn thép đã được thay bằng lần chạy sau sửa. Sửa vật liệu dựa trên vùng kín thực tế sau cắt. Chi tiết và giới hạn kiểm tra nằm trong tài liệu thuật toán.

## Phạm vi đưa lên Git

Bộ mã dự kiến gồm code/*.py, README.md, docs/ALGORITHM.md, requirements.txt và .gitignore.

.gitignore loại toàn bộ data, Maxwell_archive, CNN_femm-main, model Ansys, DXF, file vật liệu, nghiệm FEMM, log, cache và cấu hình máy cá nhân. Các dữ liệu này tiếp tục dùng tại máy. Tài liệu thuật toán và bảng tóm tắt trên giúp người rà soát hiểu mã khi đọc trên Git.

Thư mục làm việc hiện chưa được khởi tạo Git. Chưa tạo commit hoặc push. Tiêu đề commit sẽ do chủ dự án chọn trước khi commit.
