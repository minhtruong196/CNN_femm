# Dual-Airgap Vernier · FEMM 5

Mô phỏng và thử nghiệm topology hai stator của động cơ Vernier bằng FEMM 5 và NGNet. V1 và V2 ban đầu dùng OPT (VM_6_28). Runner V1 OP1 và V3 dùng OP1 (VM_6_29). Miền tối ưu nằm trong chóp răng của hai stator và phần miệng rãnh mở rộng ở V2, V3.

Bản GA + NGNet V1 dùng trực tiếp pipeline FEMM 5 của batch kiểm tra 20 mẫu. Cấu hình mặc định gồm 60 cá thể, 40 thế hệ và 56 trọng số NGNet, với 32 trọng số cho stator ngoài và 24 cho stator trong.

[Chi tiết thuật toán và các điểm cần chuyên gia rà soát](docs/ALGORITHM.md)

## Vernier V2 · Kiểm tra hình học

Các script V1 và thư viện FEMM dùng chung nằm trong `code/V1`. Các script V2 nằm trong `code/V2`.

Mở [run_femm_v2_geometry.py](code/V2/run_femm_v2_geometry.py) và bấm **Run Python File** để xuất bốn ảnh Stage 1 và báo cáo JSON vào `data/femm5_v2_geometry`. Hình học V2 nằm trong [femm_v2_geometry.py](code/V2/femm_v2_geometry.py). Stage 1 chạy qua Python, độc lập với phiên FEMM và checkpoint của V1.

V2 mở rộng hai chóp răng tới đường giữa rãnh, đưa trọn hai nửa miệng rãnh vào miền thiết kế. Vật liệu tại miệng rãnh do các gene quyết định. Số biến và cách lặp sector được ghi trong [tài liệu thuật toán](docs/ALGORITHM.md#11-vernier-v2--stage-1). Stage 2 thực hiện sau khi người dùng yêu cầu. Stage 3 chỉ chạy thủ công sau khi duyệt kết quả Stage 2 và V1 đã hoàn tất.

Khi V1 chạy xong, mở [run_femm_v2_screening.py](code/V2/run_femm_v2_screening.py) rồi bấm **Run Python File** để chạy Stage 2. Nhập số worker hoặc bấm Enter để dùng 5, trong đó một worker mở cửa sổ FEMM. Runner đánh giá 20 mẫu ngẫu nhiên với 32 vị trí rotor mỗi mẫu. Kết quả gồm 20 PNG, `results.csv`, `waveforms.csv`, `weights.json`, `summary.json` và checkpoint riêng trong `data/femm5_v2_screening`. Model FEM ở góc rotor ban đầu nằm trong thư mục con `models`, với số mẫu trùng tên PNG. Mở lại cùng script để tiếp tục các mẫu chưa lưu. Dùng `--export-models-only` để xuất model từ checkpoint mà không khởi động FEMM.

Cấu hình GA V2 là **120 cá thể × 60 thế hệ**, tương ứng 7.200 lượt đánh giá danh nghĩa, với **Min Angle 25°**. Mở [run_femm_ga_v2.py](code/V2/run_femm_ga_v2.py) và bấm **Run Python File** để bắt đầu hoặc tiếp tục checkpoint trong `data/femm5_ga_v2`. Nhấn Enter để dùng 5 worker, trong đó một worker hiển thị. Khi chạy đủ 60 thế hệ, dùng `python code/V2/run_femm_ga_v2.py --generations 80` để nối đến tổng cộng 80 thế hệ nếu cần. Stage 2 dùng seed riêng và chạy độc lập với quần thể GA. Kết quả Stage 2 và mốc OPT đã lưu dùng Min Angle 30°.

GA cập nhật `progress.png`, `results.csv`, `weights.json` và `convergence.csv` sau mỗi thế hệ. Khi kết thúc hoặc dừng bằng Ctrl+C, runner xuất `waveforms.csv` từ checkpoint. Nếu có mẫu đạt torque OPT, `best_candidate.png` và `best_candidate.fem` lưu ứng viên có fitness tốt nhất trong toàn bộ lịch sử thỏa điều kiện đó. File FEM ở góc rotor ban đầu. `summary.json` ghi kết quả so với OPT và V1 hoặc trạng thái chưa có ứng viên đạt ngưỡng torque.

## Vernier V3 · Răng không đều trên OP1 (VM_6_29)

Các script V3 nằm trong `code/V3` và dùng chung pipeline FEMM của V1/V2. V3 dùng `data/opt1.dxf` và `data/femm5_op1.json` đã xác nhận cho OP1. Hai chóp răng liên tiếp trên mỗi stator có NGNet riêng, chỉ gồm khí và thép. Miền mở rộng tới ±30° quanh tâm mỗi răng, phủ hai nửa miệng rãnh đến đường giữa rãnh. Mẫu A-B được lặp ba lần quanh mỗi stator với rotor và PM rotor gốc.

| Miền độc lập | Lưới tâm Gaussian (chu vi × bán kính) | Số trọng số | Chỉ số gene (từ 0) |
| --- | --- | ---: | --- |
| Outer A | 11 × 4 | 44 | 0–43 |
| Outer B | 11 × 4 | 44 | 44–87 |
| Inner A | 10 × 4 | 40 | 88–127 |
| Inner B | 10 × 4 | 40 | 128–167 |
| **Tổng** | | **168** | |

Stator ngoài dùng 11 cột để tăng khả năng điều khiển topology theo chu vi, đặc biệt tại miệng rãnh. Stator trong dùng 10 cột theo độ phân giải miền mở rộng V2. Cả hai giữ bốn hàng theo bán kính. Bước tâm Gaussian theo chu vi xấp xỉ 5,73 mm ở stator ngoài và 3,44 mm ở stator trong. Bốn bộ trọng số được khởi tạo và tối ưu độc lập, cho phép A và B tự do hội tụ về cùng hoặc khác hình học.

Trên mỗi stator, miền A0 có tâm ở 0° và B0 có tâm ở 60°. NGNet chỉ tính trường Gaussian tại A0/B0 với tổng cộng 168 trọng số độc lập. Hình học đã giải mã được quay thành A1/A2 tại 120°/240° và B1/B2 tại 180°/300°. Trong ảnh, chấm tròn là tâm Gaussian A0, hình vuông là tâm Gaussian B0, dấu cộng đỏ là tâm hình học của miền. Các miền viền nét đứt thể hiện hình học sao chép. Các tâm Gaussian ngoài biên một lượng nhỏ thuộc phần mở rộng trường NGNet để cắt contour đến đúng biên ±30°.

Các PNG đã xuất bằng Python trong `data/femm5_v3_op1_geometry`:

- [Hình học OP1 gốc](data/femm5_v3_op1_geometry/original_op1.png)
- [Hai răng A/B trên mỗi stator và tâm Gaussian thực](data/femm5_v3_op1_geometry/independent_domains.png)
- [Bốn lưới Gaussian trong tọa độ cục bộ](data/femm5_v3_op1_geometry/ngnet_centers_local.png)
- [Hai nửa miệng rãnh và đường biên chung](data/femm5_v3_op1_geometry/half_slot_openings.png)
- [Toàn máy A-B-A-B-A-B](data/femm5_v3_op1_geometry/full_motor_domains.png)
- [Báo cáo hình học và cấu hình](data/femm5_v3_op1_geometry/geometry_report.json)

Cấu hình GA là **180 cá thể × 80 thế hệ**, tương ứng 14.400 lượt đánh giá danh nghĩa, với seed 628, khởi tạo đều trên [−1, 1], tournament 3, BLX-α (α = 0,5, xác suất 0,9), đột biến Gaussian (σ = 0,2, xác suất 1/168 mỗi gene) và elitism 2. Fitness giữ công thức `F = 0.5 × (T/T_OP1) + 0.5 × (PF/PF_OP1) − 2.0 × max(0, 1 − T/T_OP1)`, với T_OP1 = 7.954478324895285 N·m và PF_OP1 = 0.7538808722192067 lấy trực tiếp từ baseline FEMM 5 của OP1. Điện trở pha là 0.543025028142321 Ω.

FEMM dùng Min Angle 25°, Smart Mesh tắt, dòng điện và cấu hình cuộn dây OP1, toàn bộ 32 vị trí rotor trong một chu kỳ điện. Ở 900 rpm và 210 Hz, chu kỳ cơ khí tương ứng 25,7142857°, bằng hai bước cực rotor và bước lấy mẫu là 0,8035714° cơ khí. Hình học rotor, vị trí PM và hướng từ hóa lặp lại sau chu kỳ này, kể cả khi A và B khác nhau. PF vẫn sử dụng bảy harmonic của pipeline đã xác nhận. Độ hội tụ của ripple với các topology mới chưa được khảo sát.

### Chạy V3 trong VS Code

1. Kiểm tra các PNG ở trên. Để xuất lại hình học, dùng `python code/V3/run_femm_ga_v3_op1.py --domains-only`. Chế độ này chỉ thực hiện hình học Python.
2. Mở [run_femm_ga_v3_op1.py](code/V3/run_femm_ga_v3_op1.py) và bấm **Run Python File**. Nhấn Enter để dùng năm worker FEMM (một worker hiển thị, các worker còn lại chạy headless), hoặc nhập số worker mong muốn.
3. Kết quả và checkpoint riêng nằm trong `data/femm5_ga_v3_op1/checkpoint.sqlite3` và các file cùng thư mục. Mở lại runner để tiếp tục checkpoint, kể cả sau Ctrl+C. Để tăng tổng số thế hệ, dùng `python code/V3/run_femm_ga_v3_op1.py --generations 100`. Có thể chỉ định số worker bằng `--workers N`.

V3 chạy trực tiếp GA sau khi duyệt PNG. Runner cập nhật `progress.png`, `results.csv`, `weights.json`, `convergence.csv` sau mỗi thế hệ và xuất `waveforms.csv` khi kết thúc hoặc dừng bằng Ctrl+C. `results.csv` bổ sung tám cột đếm vùng khí/thép riêng cho `outer_A`, `outer_B`, `inner_A`, `inner_B` (số thành phần polygon trong từng miền độc lập trước khi lặp). `summary.json`, `best_candidate.png` và `best_candidate.fem` dùng ứng viên có fitness cao nhất trong lịch sử với T ≥ T_OP1, nếu có. Các file FEM lưu model tại góc rotor ban đầu. Baseline và kết quả V3 được lưu riêng khỏi các chiến dịch V1, V2.

## Chạy trong VS Code

1. Chọn Python đã cài thư viện trong requirements.txt.
2. Cài FEMM 5 và đặt dữ liệu đầu vào cục bộ theo bảng bên dưới.
3. Mở script tương ứng và bấm **Run Python File**.

| Script | Công việc | Thư mục kết quả |
| --- | --- | --- |
| [run_femm_ga.py](code/V1/run_femm_ga.py) | Tối ưu GA + NGNet V1 trên OPT, 32 vị trí rotor/cá thể | data/femm5_ga_v1 |
| [run_femm_ga_op1.py](code/V1/run_femm_ga_op1.py) | Tối ưu GA + NGNet V1 trên OP1 (VM_6_29), 60 cá thể × 50 thế hệ, Min Angle 25° | data/femm5_ga_v1_op1 |
| [run_femm_ga_v3_op1.py](code/V3/run_femm_ga_v3_op1.py) | Răng không đều OP1, 168 biến, 180 cá thể × 80 thế hệ, Min Angle 25° | data/femm5_ga_v3_op1 |
| [run_femm_ga_extend.py](code/V1/run_femm_ga_extend.py) | Nối lượt đã hoàn thành từ thế hệ 41 đến 50 | data/femm5_ga_v1 |
| [run_femm_to_test.py](code/V1/run_femm_to_test.py) | 20 mẫu NGNet, 32 vị trí rotor/mẫu, tối đa 10 worker | data/femm5_ngnet |
| [run_femm_opt_checks.py](code/V1/run_femm_opt_checks.py) | Ba OPT với Smart Mesh bật, so với Ansys và FEMM 4.2 đã lưu | data/femm5_checks/smart_on |
| [run_femm_dxf_check.py](code/V1/run_femm_dxf_check.py) | Riêng opt1.dxf, Smart Mesh tắt, Min Angle 28° | data/femm5_checks/VM_6_29 |
| [femm_model.py](code/V1/femm_model.py) | Đọc thông số, nhập model, quay rotor, gọi solver và mở preview | |
| [ngnet.py](code/V1/ngnet.py) | Miền chóp răng và trường Gaussian chuẩn hóa | |

Để chạy GA, mở `code/V1/run_femm_ga.py` và bấm **Run Python File**. Nhập số worker FEMM đồng thời trong terminal. Enter, dữ liệu không hợp lệ hoặc số nhỏ hơn 1 dùng mặc định 5. Số worker tối đa bằng kích thước quần thể. Một worker trực tiếp giải qua cửa sổ FEMM để theo dõi. Các worker còn lại dùng FEMM headless.

Batch kiểm tra 20 mẫu có một cửa sổ preview cập nhật sau mỗi ca hoàn thành.

Runner OP1 dùng [opt1.dxf](data/opt1.dxf) và [femm5_op1.json](data/femm5_op1.json). JSON lưu vật liệu, cuộn dây, miền thiết kế, điều kiện vận hành và baseline FEMM 5 Min Angle 25°. Trên máy khác, clone repo và dùng Python cùng FEMM 5 theo phần môi trường bên dưới. Dùng `--domains-only` để xuất ảnh miền chóp răng và thông số hình học mà không khởi động FEMM.

Các tùy chọn có thể dùng trong cấu hình Run của VS Code.

| Tùy chọn | Runner | Tác dụng |
| --- | --- | --- |
| `--workers N` | GA V1 | Nhập sẵn số worker, bỏ qua lời nhắc |
| `--penalty LAMBDA` | GA V1 | Hệ số phạt thiếu torque, mặc định 2,0. Có thể đặt trong `GAConfig` tại `code/V1/ga_optimizer.py` |
| `--generations N` | GA V1 | Tổng số thế hệ cần đạt, tính cả các thế hệ trong checkpoint. Có thể tăng mốc của lượt đang lưu |
| `--output PATH` | GA V1 | Thư mục kết quả và checkpoint. Chọn thư mục mới để bắt đầu lượt chạy độc lập |
| --workers N | Batch 20 mẫu | Số case song song, mặc định 10 |
| --headless | Batch 20 mẫu | Chạy toàn bộ ở nền |
| --export-models-only | Batch 20 mẫu | Xuất 20 model từ weights.json, không solve |
| --smart-off | Ba OPT | Chạy Smart Mesh tắt và lưu ở data/femm5_checks |
| --compare-only | Riêng opt1 | Đối chiếu từ waveform đã có |

## Môi trường và dữ liệu đầu vào

FEMM mặc định ở C:/femm-qt/bin/femm_headless.exe. Biến môi trường FEMM5_EXE cho phép đổi đường dẫn. Worker hiển thị và preview dùng femm_gui.exe cùng thư mục và binding pyfemm/femm.py đi kèm bản cài.

Môi trường đã dùng gồm Python 3.13.7, NumPy 2.4.2, SciPy 1.17.0, Shapely 2.1.2 và Matplotlib 3.10.8. requirements.txt khai báo phiên bản tối thiểu theo API mà mã sử dụng.

| Đầu vào | Vai trò |
| --- | --- |
| [data/opt.dxf](data/opt.dxf) | Hình học gốc VM_6_28 cho GA V1 |
| [data/femm5_opt.json](data/femm5_opt.json) | Thông số OPT cho GA V1, gồm kích thước, vật liệu và đường B–H, gán pha và số vòng dây, điều kiện vận hành và hai miền chóp răng |
| [data/femm5_checks/VM_6_28/comparison.json](data/femm5_checks/VM_6_28/comparison.json) | Kết quả OPT FEMM 5 Smart Mesh Off dùng làm mốc torque, PF và điện trở pha cho GA V1 |
| `data/opt1.dxf`, `data/opt2.dxf` | Hình gốc VM_6_29 và VM_6_30 cho các script đối chiếu |
| `Maxwell_archive/OPT.aedt` | Nguồn thông số cho batch kiểm tra 20 mẫu và các script đối chiếu cũ |
| data/femm_dxf_test | Waveform Ansys/FEMM 4.2 và mốc OPT cho các script kiểm tra cũ |
| Maxwell_archive/OPT.aedtresults | Nguồn dự phòng nếu thiếu waveform Ansys đã xuất |

Runner GA V1 chỉ đọc DXF và hai tệp JSON trong `data`. Các giá trị trong `femm5_opt.json` được xuất từ thiết kế OPT đã dùng để kiểm chứng pipeline. Runner có thể nối checkpoint từ các bản OPT đọc AEDT đã được xác nhận tương đương, với cùng hình học DXF, bộ giải và cấu hình GA.

## GA V1 và kết quả

Khởi tạo từng trọng số theo phân bố đều trên [−1, 1], với seed mặc định 628. GA dùng tournament 3, BLX-α với α = 0,5 và xác suất crossover 0,9, đột biến Gaussian với σ = 0,2 và xác suất 1/56 mỗi gene, và giữ 2 cá thể tốt nhất. Các trọng số sau crossover và mutation được giới hạn trong [−1, 1]. Chỉ vector trọng số cuối trùng khớp hoàn toàn mới có thể dùng lại kết quả FEMM thành công. Ca CAD/FEA lỗi được ghi lại và xếp sau mọi ca giải thành công.

Mỗi cá thể được chấm `F = 0.5 × (T/T_OPT) + 0.5 × (PF/PF_OPT) − λ × max(0, 1 − T/T_OPT)`. Runner đọc trực tiếp T_OPT = 11.314869182501095 N·m và PF_OPT = 0.5024159450575567 từ JSON. Các cá thể có torque dưới mốc vẫn tham gia chọn lọc theo fitness đã phạt. Sau thế hệ cuối, runner tìm trong toàn bộ lịch sử cá thể có fitness cao nhất trong số những cá thể có T ≥ T_OPT. Nếu không có cá thể đạt mốc, terminal và `summary.json` ghi rõ kết quả.

- `checkpoint.sqlite3` lưu quần thể, trạng thái bộ sinh số ngẫu nhiên và kết quả sau từng ca. Mở lại cùng entry point và cùng thư mục để chạy tiếp các ca chưa lưu. Có thể đổi số worker khi tiếp tục. Nếu đổi cấu hình GA hoặc đầu vào FEMM, dùng thư mục kết quả mới.
- Để bắt đầu lượt mới, dùng `run_femm_ga.py` với thư mục `--output` chưa có checkpoint. Lượt mới mặc định chạy 40 thế hệ. Để nối lượt đã hoàn thành ở thế hệ 40, mở `run_femm_ga_extend.py` và bấm **Run Python File**. File này dùng checkpoint có sẵn để chạy tiếp đến thế hệ 50, với 60 cá thể mỗi thế hệ. Nếu dừng giữa chừng, chạy lại file nối để tiếp tục đến mốc đã lưu. Để nối xa hơn, truyền `--generations` với tổng số thế hệ mong muốn.
- `results.csv`, `weights.json` và `convergence.csv` được cập nhật sau mỗi thế hệ và khi dừng bằng Ctrl+C. `waveforms.csv` được xuất khi kết thúc hoặc dừng bằng Ctrl+C. Cột `evaluation` liên kết từng cá thể với waveform của lượt FEMM tương ứng.
- `progress.png` hiển thị topology có fitness cao nhất của thế hệ vừa hoàn thành, cùng trạng thái so với mốc torque OPT. Runner ghi đè ảnh sau mỗi thế hệ có kết quả giải hợp lệ và dọn ảnh khi hoàn tất. Nếu dừng giữa chừng, ảnh gần nhất vẫn xem được.
- `best_candidate.png` và `best_candidate.fem` chỉ được xuất cho cá thể cuối cùng đạt mốc. PNG ghi torque trung bình, PF, torque ripple, fitness và số vùng khí/thép theo từng stator. Số vùng được tính theo thành phần polygon của mỗi miền chóp răng độc lập trước khi lặp sáu lần. FEM ở vị trí rotor đầu 6,42°. Các model trung gian và nghiệm solver nằm trong thư mục tạm của từng ca.
- Nếu Windows còn khóa thư mục tạm, runner thử xóa lại và ghi cảnh báo riêng khi phải hoãn dọn dẹp. Kết quả FEMM hợp lệ vẫn được lưu. Các thư mục bị hoãn được thử dọn lại sau khi đóng worker hiển thị.

## Kết quả batch kiểm tra

Batch test lưu weights.json, results.csv, waveforms.csv, một PNG/mẫu, best_candidate.fem và 20 model trong models/candidate_01.fem đến candidate_20.fem. Các model kiểm tra ở góc rotor đầu 6,42°. preview.fem phục vụ cửa sổ theo dõi.

Mỗi case dùng thư mục tạm riêng cho 32 vị trí rotor. Thư mục tạm được dọn sau khi case kết thúc. Bấm Run lần nữa dùng cùng seed và ghi lại cùng thư mục kết quả.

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
- Đưa phần NGNet cần dùng từ archive vào code/V1/ngnet.py, giữ nguyên phép tính trường và contour.
- Kết quả 20 mẫu trước khi sửa thiếu nhãn thép đã được thay bằng lần chạy sau sửa. Sửa vật liệu dựa trên vùng kín thực tế sau cắt. Chi tiết và giới hạn kiểm tra nằm trong tài liệu thuật toán.

## Phạm vi đưa lên Git

Git lưu đủ DXF và JSON đầu vào cho GA V1. Trên máy khác, clone hoặc pull repo, cài thư viện Python và dùng bản FEMM 5 có cả `femm_headless.exe`, `femm_gui.exe` và binding `pyfemm/femm.py`.
