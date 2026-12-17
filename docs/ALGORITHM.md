# Thuật toán NGNet và pipeline FEMM 5

Tài liệu ghi lại batch kiểm tra FEMM 5 và các quyết định dẫn đến GA V1. Cách chạy GA, công thức fitness và checkpoint hiện tại được mô tả trong [README](../README.md#ga-v1-và-kết-quả).

## 1. Bài toán và phạm vi hiện tại

Thiết kế xuất phát từ OPT, design VM_6_28. Hai miền thiết kế là chóp răng của stator ngoài và trong. Mục tiêu kỹ thuật là nâng PF và tìm nghiệm có torque ít nhất bằng OPT. Mã test chấm điểm bằng tổng chuẩn hóa torque và PF với trọng số bằng nhau.

Runner hiện lấy 20 vector độc lập từ phân bố đều [-1, 1], seed 628. Mỗi vector gồm 56 biến. Sáu răng cùng loại dùng một pattern lặp lại mỗi 60°. Hai stator có mạng riêng.

| Đại lượng | Thiết lập |
| --- | --- |
| Gaussian stator ngoài | 8 tâm theo chu vi × 4 tâm theo bán kính |
| Gaussian stator trong | 6 × 4 |
| Trọng số | 32 ngoài, tiếp theo 24 trong |
| Ngưỡng vật liệu | Trường âm là khí, phần còn lại là thép |
| Vị trí rotor/case | 32 điểm đều trong một chu kỳ điện, bỏ điểm cuối trùng |
| Worker/case | 10 case song song, từng case quét tuần tự 32 điểm |
| Lưới batch NGNet | Min Angle 30°, Smart Mesh tắt |

Batch 20 mẫu hiện chưa có chọn lọc, crossover, mutation, elitism, cache hoặc resume. Cấu hình GA đã thống nhất là 60 cá thể, 40 thế hệ, crossover 0,9, mutation mỗi gene 1/56 và elitism 2. Mức 2.400 là số lượt đánh giá cá thể danh nghĩa. Với 32 vị trí/cá thể, số lượt solve vị trí danh nghĩa là 76.800 trước cache và loại lỗi.

## 2. Đầu vào và miền thiết kế

Nguồn hình học là data/opt.dxf. File được import trực tiếp vào FEMM 5, giữ các đường thẳng và cung ngoài miền thiết kế. File OPT.aedt được đọc như dữ liệu văn bản để lấy miền, cuộn dây, vật liệu và điều kiện làm việc.

Tooth.read_outer và Tooth.read_inner chọn đúng design VM_6_28 và kiểm tra một số dấu hiệu CAD history. Hai miền được mở phẳng sang tọa độ (u, d) với u theo chu vi và d theo chiều sâu chóp răng.

| Thông số | Ngoài | Trong |
| --- | ---: | ---: |
| Bán kính phía khe hở (mm) | 49,454617545 | 37,915850270 |
| Bán kính giới hạn sâu (mm) | 56,524950945 | 31,007048833 |
| Nửa góc miền (độ) | 26,923778150 | 17,140277200 |
| Chiều sâu (mm) | 7,070333400 | 6,908801437 |
| Dấu chiều bán kính | +1 | −1 |

Đặt α là nửa góc miền theo radian, r̄ là trung bình hai bán kính và W = αr̄. Tọa độ cục bộ có u ∈ [−W, W], d ∈ [0, D]. Với r_b là bán kính phía khe hở, s là dấu chiều bán kính và θ_k = kπ/3, phép ánh xạ là

$$
r = r_b + sd,\qquad
\theta = u/r̄ + \theta_k,\qquad
(x,y) = (r\cos\theta,\ r\sin\theta).
$$

Do đó việc kiểm tra và cắt trong hình chữ nhật (u, d) tương ứng với miền vành khăn ở từng răng. Trong miền, vật liệu có thể chuyển giữa khí và thép, kể cả ở các rãnh phụ gốc. Hình thép ngoài miền lấy từ DXF.

## 3. Trường Gaussian chuẩn hóa

Các tâm được xếp đều trên hình chữ nhật. Khoảng cách tâm là Δu = 2W/(n_u−1) và Δd = D/(n_d−1). Độ rộng Gaussian theo từng trục là 0,49 lần khoảng cách tâm.

$$
g_i(u,d)=\exp\left[-\frac12\left(
\frac{(u-u_i)^2}{\sigma_u^2}+
\frac{(d-d_i)^2}{\sigma_d^2}\right)\right],
\qquad
b_i = \frac{g_i}{\sum_j g_j},
\qquad
f(u,d)=\sum_i w_i b_i(u,d).
$$

Trường f < 0 được chuyển thành khí. Thép là phần bù của miền khí trong hình chữ nhật. Trường được đánh giá trên lưới thiết kế bước tối đa 0,35 mm rồi chia tam giác. Mỗi tam giác có phần âm được cắt bằng nội suy tuyến tính vị trí f = 0 trên cạnh.

Một hàng phụ ở d = −g/3 giúp contour đi xuyên biên khe hở, với giá trị trường sao chép từ d = 0. Khi tạo vật liệu FEMM, contour được cắt lại đúng hình chữ nhật của miền thiết kế.

Contour được hợp nhất và simplify 0,035 mm trong hệ mở phẳng. Mã NGNet ban đầu densify bước 0,45 mm trước khi ánh xạ. Domain.polygons mở phẳng và simplify thêm 0,035 mm để bỏ điểm thẳng hàng dư. Đây là các dung sai hình học, cần tính vào đánh giá độ nhạy của miền tối ưu.

Không có bước fit trọng số theo hình răng OPT trong batch hiện tại.

## 4. Tạo model FEMM và gán vật liệu

Luồng chính là

1. Import nguyên DXF gốc, thêm biên A = 0 bán kính 79 mm và các vật liệu, circuit, block label gốc.
2. Loại các cạnh nằm hoàn toàn trong miền thiết kế. Cạnh cắt ngang miền bất thường gây lỗi hình học.
3. Tạo contour khí và phần bù thép từ NGNet, lặp sáu lần cho mỗi stator.
4. Dùng cung FEMM cho cạnh bán kính không đổi và đoạn thẳng cho các cạnh khác. Tách cạnh tại các nút tiếp giáp với hình gốc.
5. Polygonize các vùng kín thực tế để đặt nhãn vật liệu.
6. Tạo model theo vị trí rotor rồi giải.

Tọa độ nút mới làm tròn đến 10⁻⁶ mm, dung sai kiểm tra biên là 2 × 10⁻⁶ mm. Với cạnh xiên dài trong hệ mở phẳng, mã chia đoạn theo bước u tối đa 2,8 mm trước ánh xạ. Cạnh cung mới có góc lưới tối đa 2°. Quy tắc deduplicate dùng cặp node đầu–cuối trong từng răng.

### Sửa lỗi thiếu nhãn thép

Đặt một nhãn cho mỗi polygon NGNet có thể bỏ sót các vùng thép bị chia thêm bởi cạnh gốc hoặc biên miền. FEMM có Air mặc định, vì vậy vùng thiếu nhãn có thể solve được nhưng dùng sai vật liệu.

assign_stator_materials dựng biểu diễn đường bao phục vụ tìm vùng kín. Cung được lấy mẫu tối đa 0,15° và noding ở lưới tọa độ 10⁻⁶ mm. Bước này chỉ dùng để tìm vị trí nhãn, không thay cung trong model FEMM.

Với mỗi face diện tích ít nhất 0,001 mm², mã kiểm tra nhãn cũ. Face chưa có nhãn được lấy điểm trong bằng polylabel, dung sai 0,025 mm. Trong miền TO, vật liệu lấy từ phân bố NGNet. Ngoài miền, face thuộc thép stator gốc được gán lại M235-35A.

Mẫu 01 có thêm 24 nhãn thép sau sửa. Lần kiểm tra mesh cho thấy diện tích được gán thép stator tăng khoảng 290 mm². Torque tại góc ban đầu đổi từ 0,512 lên 0,917 N·m. Các số trước sửa vật liệu cần được thay bằng lượt chạy sau sửa.

Các face nhỏ hơn ngưỡng diện tích và sai khác giữa polygonize xấp xỉ với lưới FEMM vẫn là điểm cần rà soát. Mã hiện không buộc mọi vùng thép phải nối với gông. Một ca solve thành công chưa xác nhận khả năng chế tạo hay độ bền của topology.

## 5. Vật liệu, cuộn dây và vận hành

M235-35A lấy đường B–H trong OPT, lamination 0,35 mm và stacking factor từ nguồn. Nam châm Y25 dùng đường khử từ trong nguồn, với H được dịch theo Hc để cung cấp dữ liệu tương ứng cho FEMM. Cuộn đồng giữ pha, dấu ampere-vòng và số vòng từ OPT. Số liệu vật liệu đầy đủ tiếp tục nằm trong dữ liệu cục bộ.

| Điều kiện OPT | Giá trị |
| --- | ---: |
| Chiều dài lõi | 60 mm |
| Tốc độ | 900 rpm |
| Tần số điện | 210 Hz |
| Dòng RMS | 8,9708456109 A |
| Góc dòng | 0° |
| Vị trí rotor ban đầu | 6,42° |
| Điện trở pha dùng khi tính PF | 0,2882046844 Ω |

Các điểm thời gian là t_j = j/(32 f_e). Góc rotor cơ khí tính bằng θ₀ + 6nt_j khi n tính theo rpm và góc theo độ. Dòng tức thời là √2 I_rms sin(2πf_e t_j + γ + δ), với δ lần lượt 0, +120°, −120° theo thứ tự pha trong model.

FEMM giải bài từ tĩnh tại từng vị trí rotor. Rotor và hướng từ hóa được quay trong miền chuyển động, cùng cập nhật dòng tức thời. Torque lấy từ weighted stress tensor block integral 22 trên group rotor 1. Phương pháp này dùng chuỗi nghiệm từ tĩnh để xây waveform.

## 6. Torque, PF và ripple

Torque trung bình lấy trung bình cộng 32 mẫu. Ripple dùng

$$
T_{\rm avg}=\frac1N\sum_jT_j,\qquad
R_T=100\frac{\max T_j-\min T_j}{|T_{\rm avg}|}.
$$

Khi torque trung bình gần 0, ripple có thể rất lớn. So sánh waveform Maxwell có điểm cuối chu kỳ được tích phân hình thang cho giá trị trung bình.

PF của FEMM được dựng từ từ thông móc vòng λ và dòng i của cả ba pha. DFT giữ các harmonic k = −7 đến +7, sau đó tái dựng trên 256 điểm/chu kỳ. Đạo hàm tính bằng nhân hệ số Fourier với j2πkf_e.

$$
v_p(t)=\frac{d\lambda_p}{dt}+R_pi_p(t),\qquad
P=\sum_p\langle v_pi_p\rangle,\qquad
S=\sum_pV_{p,\rm rms}I_{p,\rm rms},\qquad
PF=P/S.
$$

Điện trở pha được tính từ hình học rãnh gốc, số vòng, chiều dài lõi, phần đầu dây, kfill và điện trở suất đồng. Khi TO giữ nguyên cuộn dây và rãnh, batch dùng lại điện trở OPT trong dữ liệu tham chiếu.

PF dùng để đối chiếu với Ansys cũng được tính lại từ waveform λ và i bằng cùng phép đạo hàm Fourier. PF gốc từ induced voltage của Ansys vẫn được lưu riêng. Các giá trị khoảng 0,50 và 0,56 của OPT tương ứng với hai cách dựng điện áp khác nhau. Fitness hiện dùng PF từ FEMM và phép Fourier nêu trên.

Bảy harmonic và 32 điểm là lựa chọn hiện tại. Việc tăng mẫu hoặc tăng dải harmonic có thể thay đổi PF và ripple, cần khảo sát hội tụ trên các topology đại diện khi cải tiến phương pháp.

## 7. Fitness và mục tiêu chọn nghiệm

Batch hiện chấm điểm bằng

$$
F=\frac12\left(\frac{T_{\rm avg}}{T_{\rm OPT}}+
\frac{PF}{PF_{\rm OPT}}\right).
$$

Mốc đang đọc từ FEMM 4.2 Smart Off đã lưu là T_OPT = 11,3217663973 N·m và PF_OPT = 0,5004037162. Mốc FEMM 5 Smart Off mới là khoảng 11,314869 N·m và 0,502416. Việc dùng lại mốc cũ được giữ để các đợt test so sánh được. Nguồn chuẩn hóa cần được chốt lại trước GA đầy đủ.

Điểm F cho phép bù trừ giữa torque và PF. Điều kiện mong muốn T ≥ T_OPT chưa được thực thi như một bộ lọc trong batch. best_candidate.fem là mẫu có F cao nhất. Kết quả đạt mục tiêu kỹ thuật cần được chọn thêm theo torque tối thiểu trước khi ưu tiên PF.

Ca CAD/FEA lỗi được ghi status failed, các chỉ số để trống và batch tiếp tục. Batch hiện chưa thực hiện cách phạt lỗi trong chọn lọc GA. Torque ripple được ghi để đánh giá, chưa tham gia fitness.

## 8. Chạy song song, file và tái lập

### Lỗi fitness kế thừa trong GA CNN cũ

Đã tái hiện lỗi trong CNN_femm-main/ga_optimizer.py bằng cách ép bỏ crossover và ép mutation. Individual.copy giữ cả weights, fitness và best_adv. Nhánh không crossover sao chép cá thể cha mẹ. mutate tiếp tục sao chép rồi đổi weights nhưng giữ fitness. evaluate_population_parallel chỉ chọn cá thể có fitness bằng 0, nên cá thể con thay đổi hình học vẫn có thể bỏ qua FEA và dùng điểm của cha mẹ.

Khi triển khai GA trên FEMM Vernier, mọi thay đổi gene thực tế cần vô hiệu hóa kết quả đánh giá của cá thể con. Cần dùng trạng thái chưa đánh giá riêng, chẳng hạn fitness = None, vì 0 cũng có thể là kết quả hợp lệ. Chỉ tái sử dụng đánh giá khi thiết kế và điều kiện FEA khớp dữ liệu đã tính. Bản CNN ở Release V1 được giữ nguyên để truy vết. Runner 20 mẫu hiện đánh giá trực tiếp từng bộ trọng số nên không đi qua nhánh GA lỗi này.

V1 được giữ nguyên. Phép kiểm tra đã tái hiện lỗi fitness kế thừa trong mã CNN gốc. Cách vô hiệu hóa fitness bằng None nêu trên là yêu cầu cho GA FEMM Vernier sắp triển khai. Bản thử sửa GA CNN đã được hủy và file CNN cục bộ được khôi phục đúng nội dung Release V1.

ThreadPoolExecutor giới hạn 10 case đồng thời. Mỗi case tạo một thư mục tạm, 32 model vị trí và một tiến trình FEMM headless chạy lần lượt các model đó. Runner đối chiếu ba OPT chạy lần lượt từng design, mỗi design dùng bốn worker vị trí.

weights.json lưu seed, trọng số và điều kiện làm việc. results.csv lưu chỉ số/case. waveforms.csv lưu đủ 640 điểm khi cả 20 case thành công. PNG là biểu diễn hình học và giá trị tính được. models chứa 20 model ở góc đầu để kiểm tra trực tiếp vật liệu. best_candidate.fem cập nhật theo F cao nhất.

Preview dùng một GUI riêng đọc bản sao model. Batch có thể tiếp tục khi GUI đóng. Preview hiển thị model sau khi một case hoàn thành. Batch hiện chưa cache phân bố vật liệu trùng và chưa có checkpoint resume.

## 9. Đối chiếu và các bước cải tiến cần rà soát

Các ca opt, opt1 và opt2 đã được tính đủ 32 vị trí với Smart Mesh bật và tắt. Sai số torque trung bình và PF dưới 5% so với cùng waveform Ansys. Lưới Smart On làm ripple sát hơn ở opt1 và opt2, trong khi opt lệch hơn. Các số chi tiết nằm trong README và dữ liệu đối chiếu cục bộ.

Các điểm chuyên gia có thể rà soát theo thứ tự ảnh hưởng đến kết quả.

1. Kiểm tra nhãn vật liệu trên lưới FEMM, đặc biệt mặt thép nhỏ và vùng bị chia bởi biên miền.
2. Kiểm tra tính liên thông của thép và định nghĩa topology chấp nhận được về chế tạo.
3. Xác nhận miền thiết kế có đúng ý nghĩa chóp răng, kể cả ranh giới sâu và phần giao với thân răng.
4. Đánh giá hội tụ lưới, 32 vị trí rotor, dải harmonic PF và độ ổn định torque ripple.
5. Chốt nguồn baseline, fitness và cách chọn nghiệm đáp ứng torque tối thiểu.
6. Triển khai GA, cache theo phân bố vật liệu, checkpoint và resume theo cấu hình đã thống nhất.

Mã và công thức trong tài liệu được đối chiếu trực tiếp với implementation. Tài liệu chưa thay thế một kiểm định độc lập về mô hình vật lý hoặc khả năng chế tạo.

## 10. Vị trí mã để rà soát

| Thành phần | File và hàm |
| --- | --- |
| Đọc miền OPT | code/V1/ngnet.py · source_values, Tooth.read_outer, Tooth.read_inner |
| Trường Gaussian, contour | code/V1/ngnet.py · NGNet.__init__, NGNet.air |
| Giữ hình ngoài miền | code/V1/run_femm_to_test.py · Domain, prepare_template, apply_topology |
| Nhãn vật liệu từng vùng | code/V1/run_femm_to_test.py · assign_stator_materials |
| Import DXF và vật liệu | code/V1/run_femm_dxf_check.py · import_model, case_inputs |
| Rotor và solver | code/V1/femm_model.py · FemModel.position_models, solve_models |
| PF và ripple | code/V1/run_femm_dxf_check.py · cycle_metrics, compare_results |
| Smart Mesh và ba OPT | code/V1/run_femm_opt_checks.py · main |

## 11. Vernier V2 · Stage 1

### Miền thiết kế và biến độc lập

Miền dùng hai dải bán kính của OPT VM_6_28. Mỗi sector có bước 60°, bao gồm trọn hai nửa miệng rãnh tới đường giữa rãnh. NGNet có thể gán khí hoặc thép cho toàn bộ miệng rãnh, kể cả tiết diện kín hoàn toàn. Hai sector chia sẻ biên tại đường giữa rãnh. Vật liệu cùng loại có thể tiếp giáp qua biên. Khí và thép ở hai phía khác loại tạo thành giao diện vật liệu. Kiểm tra Python xác nhận miền vật liệu không lấn vào các mặt cuộn dây từ DXF và các bản sao phủ kín dải thiết kế trong dung sai diện tích 0,002 mm².

Mỗi stator có một NGNet riêng và lặp hình học sáu lần. Miền độc lập không áp đối xứng trái–phải. Số tâm theo chu vi tăng để giữ độ phân giải Gaussian, với bốn hàng theo bán kính và bước lưới trường tối đa 0,35 mm. Stator ngoài dùng 9 × 4 Gaussian và 21 gene PM, tổng 57 biến. Stator trong dùng 10 × 4 Gaussian và 21 gene PM, tổng 61 biến. Toàn máy dùng 118 biến độc lập.

Mỗi PM có bảy gene chuẩn hóa trong [-1, 1], gồm hiện diện, hai tọa độ tâm, chiều rộng, chiều dài, góc hình học và góc từ hóa. Gene hiện diện dương yêu cầu đặt PM. Tâm được ánh xạ vào khoảng khả thi từ đường bao và nửa đường chéo PM. Chiều rộng nằm từ 0,8 mm đến 48% chiều sâu dải. Chiều dài nằm từ 0,8 mm đến 78% chiều sâu dải. Khoảng hở danh nghĩa tới biên và PM khác là 0,2 mm. Khi hai PM quá gần, primitive sau theo thứ tự gene được bỏ và ghi vào thống kê. Hướng từ hóa dùng góc toàn cục đo ngược chiều kim đồng hồ từ +x, tăng 60° mỗi lần lặp cùng với phép quay hình học. PM được định nghĩa trong hệ Cartesian để giữ cạnh thẳng và góc vuông.

### Trình tự xác nhận

1. Stage 1 xuất bốn PNG và `geometry_report.json`. Kiểm tra các miền OPT/V2, khả năng gán khí hoặc thép cho toàn bộ các nửa miệng rãnh, nhãn vùng hình học, biên chung giữa sáu bản sao, PM hình chữ nhật, số lượng 0–3 PM và xử lý va chạm. Nhãn ở bước này là nhãn polygon CAD trong Python. Kiểm tra lưới và gán vật liệu FEMM thuộc Stage 2.
2. Stage 2 dùng 20 bộ gene từ phân bố đều [-1, 1] với seed 20628, 32 vị trí rotor mỗi bộ và checkpoint riêng. Người dùng chạy `code/V2/run_femm_v2_screening.py` sau khi V1 hoàn tất. Mã dựng chung biên ở giữa rãnh, giữ cung tại các biên tròn và kiểm tra nhãn từng PM trên mặt FEM dựng được. Với Smart Mesh tắt và Min Angle 30°, runner ghi số phần tử lưới nhỏ nhất/lớn nhất, thời gian chạy, worker, giai đoạn lỗi và mã thoát headless nếu có, kể cả mã 5. Đây là số liệu kiểm tra screening. Hội tụ lưới và độ phân giải torque ripple còn cần đánh giá từ kết quả thực tế. Ở 900 rpm và 210 Hz, một chu kỳ điện tương ứng 25,714° cơ khí, bằng hai bước của 28 cực rotor. Mã kiểm tra hình học và hướng từ hóa của rotor sau góc quay này. PM stator đứng yên.
3. Sau khi duyệt Stage 2, cấu hình đã chốt cho Stage 3 là GA trực tiếp qua FEMM, **120 cá thể × 60 thế hệ**, tương ứng 7.200 lượt đánh giá danh nghĩa. Nếu còn cải thiện, có thể nối đến 80 thế hệ với cùng kích thước quần thể từ checkpoint. Dùng 32 vị trí/cá thể, Min Angle 25°, Smart Mesh tắt và mặc định năm worker với một worker hiển thị. Dùng tournament 3, BLX-α với α = 0,5 và xác suất crossover 0,9, đột biến Gaussian σ = 0,2 với xác suất 1/118 mỗi gene và elitism 2. Fitness giữ công thức V1 với hệ số phạt 2,0, dùng torque và PF từ JSON baseline OPT đã đo với Min Angle 30°. Chỉ kết quả FEMM thành công được cache theo đúng vector gene và đưa vào so sánh. Chọn fitness cao nhất trong lịch sử thỏa T ≥ T_OPT. Người dùng khởi chạy `code/V2/run_femm_ga_v2.py` thủ công.

Thể tích PM trong mô hình 2D lấy diện tích nhân chiều sâu 60 mm. Chỉ số Nm/cm³ dùng tổng PM rotor và hai stator. Báo cáo Stage 1 có mốc OPT tính bằng cùng quy ước. Đối chiếu V1 cần ghi rõ thế hệ vì V1 có thể tiếp tục chạy.

### Hướng nghiên cứu tiếp theo

Khung so sánh gồm A là máy gốc của công ty, B là OPT tối ưu tham số, C là V1 khí–thép, và D là V2 khí–thép–PM. Có thể khảo sát PM hình thang, tròn và ellipse. V3 có thể dùng hai hoặc ba miền răng liên tiếp độc lập để nghiên cứu răng không đều, phân bố vật liệu không đồng nhất, bố trí PM, chu kỳ điện từ và lực từ. Các bước sau gồm tối ưu lượng PM và chi phí chế tạo, đơn giản hóa CAD, đánh giá khả năng chế tạo, phân tích đường từ thông và harmonic khe hở có ích, và kiểm chứng độc lập trong Maxwell.
