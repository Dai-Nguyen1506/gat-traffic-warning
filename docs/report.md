# Báo cáo Tổng hợp Nghiên cứu: Dự báo Đồ thị Không gian–Thời gian Phân vị Bất đối xứng với Ngưỡng Tự hiệu chuẩn cho Bài toán Cảnh báo sớm Mật độ cao Cao tốc

* **Tác giả:** Nguyễn Trọng Đại (`11247268` — Lớp `A166A`, Khoa Khoa học Dữ liệu và Trí tuệ Nhân tạo, Đại học Kinh tế Quốc dân)
* **Bài báo IEEE:** [`reports/paper/main.pdf`](../reports/paper/main.pdf) ([`main.tex`](../reports/paper/main.tex))
* **Slide thuyết trình:** [`reports/slides/slides.pdf`](../reports/slides/slides.pdf) ([`slides.tex`](../reports/slides/slides.tex))
* **Chuỗi Notebook thực nghiệm:** [`01`](../notebooks/01_Overview.ipynb) → [`02`](../notebooks/02_Data_Cleaning_and_Interpolation.ipynb) → [`03`](../notebooks/03_EDA_and_Bottleneck_Analysis.ipynb) → [`04`](../notebooks/04_Early_Warning_Modeling.ipynb) → [`05`](../notebooks/05_Cross_Map_Validation_PEMS04.ipynb)

---

## 1. Hai Câu hỏi Nghiên cứu & Thiết kế Tổng thể

1. **RQ1:** *Làm thế nào để xây dựng công thức tự hiệu chuẩn xác định trạng thái giao thông mật độ cao bền vững, có khả năng thích nghi giữa các mạng lưới cao tốc độc lập?*
2. **RQ2:** *Dự báo phân vị bất đối xứng trên đồ thị hai chiều kết hợp áp ngưỡng tự hiệu chuẩn có cải thiện cảnh báo sớm mật độ cao và chuyển giao xuyên thành phố không?*

Toàn bộ thí nghiệm được thực hiện trên hai bộ dữ liệu PeMS đã làm sạch `0` lỗi theo **Chen et al. (*TRR*, 2003)** là `PEMS08` (`170` trạm, `17.856` bước) và `PEMS04` (`307` trạm, `16.992` bước), chia tuần tự theo thời gian `60% Train / 20% Val / 20% Test` với `0%` rò rỉ dữ liệu tương lai (`SEED = 42`).

---

## 2. Kết quả `RQ1`: Công thức Ngưỡng Mật độ cao Bền vững Tự hiệu chuẩn

Dựa trên chuẩn **FHWA (23 CFR 490.705)** cho vận tốc (`Speed`), mật độ chiếm dụng (**Payne & Tignor, 1978**; **Persaud & Hall, 1989**) và đặc trưng *Capacity Drop* của lưu lượng (**Lorenz & Elefteriadou, 2001**; **Brilon & Zurlinden, 2003**), công thức tự hiệu chuẩn kết hợp $v_{\mathrm{hd}} = 0,60\,\operatorname{median}(v \mid o < 0,05)$, ngưỡng bão hòa $o_{\mathrm{sat}} = \min\{o \le o_{\mathrm{crit}} : \tilde{Q}(o) \ge 0,90\,\tilde{Q}(o_{\mathrm{crit}})\}$ và quy tắc bảo toàn $\ge 95\%$ khối lượng thời lượng $D_{\min}$ (kế thừa nguyên tắc lọc độ bền của **Chen et al., 2004** & **HCM**):

| Tập dữ liệu | $v_{\mathrm{ff}}$ (`mph`) | $v_{\mathrm{hd}}$ (`mph`) | $o_{\mathrm{crit}}$ | $o_{\mathrm{sat}}$ | $D_{\min}$ (bước / phút) | Tỷ lệ bền vững |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PEMS08`** (`170` trạm) | 67,10 | 40,26 | 0,2925 | 0,1425 | `2` (`10` phút) | `1,715%` |
| **`PEMS04`** (`307` trạm) | 67,20 | 40,32 | 0,1175 | 0,0975 | `3` (`15` phút) | `2,743%` |

* Quy tắc bảo toàn $\ge 95\%$ tự động lọc `32,61%` (`PEMS08`) và `33,48%` (`PEMS04`) xung nhiễu ngắn trong khi giữ lại `96,09%` và `95,87%` khối lượng thời lượng thực tế (rơi đúng dải `10–15 phút` chuẩn thực nghiệm); kiểm định độ nhạy duy trì mức trùng khớp `79,97%–98,70%`.
* Trực quan hóa đồ thị có hướng `PEMS08` (`170` nút, `277` cạnh, `1` thành phần liên thông; `106/170` trạm có phát sinh mật độ cao `>0%`) cho thấy tắc nghẽn tụ cụm mạnh dọc các hành lang cổ chai (`N22 – N4 – N14`, `N9 – N128`, `N65 – N47`) và lan rộng theo từng bước gần nhau (`45 phút/bước`: `1` $\rightarrow$ `7` $\rightarrow$ `14` trạm trong pha cao điểm sáng).

---

## 3. Kết quả `RQ2`: Ma trận 6 Mô hình Quy nạp, `Asymmetric Pinball` & Chuyển giao *Zero-Shot*

Đóng góp cốt lõi của `RQ2` là kiểm chứng tách đơn biến **hàm mất mát phân vị bất đối xứng** (*Asymmetric Pinball Loss*, $q_{\mathrm{Flow}}=0,50, q_{\mathrm{Occ}}=0,90, q_{\mathrm{Speed}}=0,10$, **Koenker & Bassett, 1978**) và **khuếch tán đồ thị hai chiều** ($\mathbf{P}_f, \mathbf{P}_b$, **Li et al., ICLR 2018**) trên hai họ kiến trúc hoàn toàn quy nạp: mạng học sâu **`BiDiff-GRU`** (`26.532` tham số) và chuẩn công nghiệp **`GBDT-2Way`** (`24` cây `HistGradientBoostingRegressor`), đối chứng cùng `Persistence` và `GRU-Only (Pinball)` (`12.420` tham số):

| Thành phố / Chế độ | Mô hình | Chân trời | `All F1` | `Episode DR%` | `FAR%` | `Lead-Time` (`p`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`PEMS08` (`Local`)** | `Persistence` | `15/30/60p` | 0,871 / 0,813 / 0,726 | 0,00 / 0,00 / 0,00 | 0,00 / 0,00 / 0,00 | 0,00 / 0,00 / 0,00 |
| **`PEMS08` (`Local`)** | `GRU-Only (Pinball)` | `15/30/60p` | 0,805 / 0,775 / 0,729 | 87,08 / 90,13 / 92,36 | 0,83 / 0,99 / 1,25 | 11,06 / 18,06 / 33,02 |
| **`PEMS08` (`Local`)** | `BiDiff-GRU (L1)` | `15/30/60p` | 0,862 / 0,809 / 0,726 | 15,28 / 19,16 / 19,93 | 0,05 / 0,05 / 0,04 | 10,41 / 16,17 / 23,71 |
| **`PEMS08` (`Local`)** | **`BiDiff-GRU (Pinball)`** | **`15/30/60p`** | 0,813 / 0,782 / 0,746 | 86,21 / 88,39 / 90,53 | 0,78 / 0,98 / 1,22 | **11,43 / 20,74 / 38,16** |
| **`PEMS08` (`Local`)** | `GBDT-2Way (L1)` | `15/30/60p` | 0,865 / 0,813 / 0,731 | 19,63 / 24,24 / 25,91 | 0,07 / 0,06 / 0,05 | 9,43 / 14,67 / 20,32 |
| **`PEMS08` (`Local`)** | **`GBDT-2Way (Pinball)`** | **`15/30/60p`** | **0,820 / 0,792 / 0,746** | **87,08 / 90,42 / 92,36** | **0,71 / 0,80 / 0,90** | 10,66 / 17,05 / 28,39 |
| **`PEMS04` (`Zero-Shot`)** | **`BiDiff-GRU (Pinball)`** | **`15/30/60p`** | **0,814** / 0,761 / 0,700 | 82,87 / 86,08 / 88,65 | **1,08** / 1,48 / 1,92 | 9,75 / 16,15 / 28,61 |
| **`PEMS04` (`Zero-Shot`)** | **`GBDT-2Way (Pinball)`** | **`15/30/60p`** | 0,812 / **0,776 / 0,725** | **86,95 / 90,14 / 92,06** | 1,12 / **1,31 / 1,54** | 9,51 / 15,27 / 26,93 |
| **`PEMS04` (`Local`)** | **`BiDiff-GRU (Pinball)`** | **`15/30/60p`** | **0,818 / 0,774 / 0,731** | **90,72 / 93,11 / 94,88** | 1,15 / 1,58 / 2,18 | **11,10 / 20,50 / 41,19** |
| **`PEMS04` (`Local`)** | **`GBDT-2Way (Pinball)`** | **`15/30/60p`** | 0,814 / 0,771 / 0,720 | 88,74 / 91,69 / 93,40 | **1,11 / 1,42 / 1,86** | 9,79 / 16,44 / 31,77 |

* **Hiệu lực phổ quát của `Asymmetric Pinball P10/P90`:** Trên cả 3 kịch bản (`PEMS08 Local`, `PEMS04 Zero-Shot`, `PEMS04 Local`) và cả hai họ kiến trúc (`BiDiff-GRU` lẫn `GBDT-2Way`), chuyển từ `L1` sang `Pinball` nâng `Episode DR%` từ `9%–39%` lên **`83%–95%`** (`+56` đến `+74` điểm phần trăm).
* **Vai trò tách đơn biến của khuếch tán đồ thị hai chiều (`GRU-Only` $\rightarrow$ `BiDiff-GRU`):** Kéo dài `Lead-Time` trên cả hai thành phố (`+2,68 / +5,14 phút` ở `30/60p` trên `PEMS08`; `+2,64 / +5,91 phút` trên `PEMS04`), đạt mức báo sớm dài nhất toàn bảng (`38,16 phút` trên `PEMS08` và `41,19 phút` trên `PEMS04`), đồng thời đạt `Episode DR%` và `All F1` cao nhất toàn bộ nhóm `Pinball` trên mạng lớn `PEMS04` (`90,72 / 93,11 / 94,88%`).
* **Tổng hợp hai thành phố & Chuyển giao *Zero-Shot*:** `GBDT-2Way (Pinball)` đạt cân bằng trung bình hai thành phố tốt nhất ở `30 phút` (`All F1 = 0,7814`, `Episode DR = 91,06%`, `FAR = 1,11%`) và giữ tới `98,3%` hiệu quả phát hiện ngay ở chế độ *Zero-Shot* (`90,14%` vs. `91,69%`), đồng thời bảo toàn quỹ đạo dự báo tốc độ và độ chiếm dụng vật lý bám sát dữ liệu thực tế suốt chu kỳ `24 giờ`.

---

## 4. Hạn chế & Hướng Phát triển

* Trong khung giờ cao điểm sát ngưỡng bão hòa, dự báo phân vị bất đối xứng còn tỷ lệ báo nhầm quanh `0,80%–1,42%` (chân trời `30 phút`), và các sự cố ngắn ngoài giờ cao điểm (`37,6–44,6 phút`) thiếu tiền triệu chu kỳ khó dự báo trước hoàn toàn.
* Trọng số đồ thị hiện sử dụng ma trận khuếch tán tĩnh theo khoảng cách vật lý nhằm tối ưu tốc độ CPU và ổn định chuyển giao *Zero-Shot*; các nghiên cứu mở rộng có thể kết hợp chú ý đồ thị động hoặc phân vị thích nghi theo khung giờ để tiếp tục siết chặt `FAR%`.
