# Báo cáo Bước 03: Khám phá Dữ liệu & Công thức Ngưỡng Mật độ cao Bền vững (`RQ1 — PEMS08`)

* **Tệp nguồn:** [`03_EDA_and_Bottleneck_Analysis.ipynb`](../notebooks/03_EDA_and_Bottleneck_Analysis.ipynb) · Mô-đun tái sử dụng: [`src/bottlenecks.py`](../src/bottlenecks.py), [`src/plots_nb03.py`](../src/plots_nb03.py).
* **Phạm vi dữ liệu:** Bộ `PEMS08` (`17.856` bước × `170` trạm, `277` cạnh có hướng); mọi phân tích khám phá và hiệu chuẩn ngưỡng chỉ thực hiện trên `60%` đầu chuỗi thời gian (`Train`: `10.714` bước = `1.821.380` quan trắc) để bảo đảm `0%` rò rỉ dữ liệu tương lai.
* **Đầu ra đã lưu:** [`nb03_threshold_summary.csv`](../outputs/nb03_threshold_summary.csv), [`nb03_sensitivity_pems08.csv`](../outputs/nb03_sensitivity_pems08.csv), cùng 7 biểu đồ tại `outputs/figures/nb03_*.png`.

---

## 1. Phân phối Ba Biến Cảm biến & Chu kỳ Ngày/Tuần (`STID`)

Thống kê mô tả trên `PEMS08` theo thứ tự `Flow` $\rightarrow$ `Speed` $\rightarrow$ `Occupancy`:

| Biến đo lường | Trung bình | Độ lệch chuẩn | `P10` | Trung vị | `P90` | `P99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lưu lượng (`Flow`, xe/5p)** | 229,81 | 145,54 | 52,00 | 214,00 | 435,00 | 590,21 |
| **Vận tốc (`Speed`, `mph`)** | 63,79 | 6,53 | 58,60 | 64,90 | 68,70 | 72,10 |
| **Độ chiếm dụng (`Occupancy`)** | 0,0643 | 0,0446 | 0,0167 | 0,0597 | 0,1065 | 0,2514 |

> **Nhận xét (Phân phối nền và nhịp thời gian):**
>
> * **Lưu lượng (`Flow`):** Dao động mạnh giữa đêm vắng và ban ngày (`P10 = 52` đến `P90 = 435 xe/5p`), phân tách rõ giữa ngày thường (`Weekday`) và cuối tuần (`Weekend`).
>
> * **Vận tốc (`Speed`):** Duy trì thông thoáng quanh trung vị `64,90 mph`, chỉ kéo đuôi trái xuống thấp vào khung giờ cao điểm chiều (`15h–18h`) các ngày trong tuần.
>
> * **Độ chiếm dụng (`Occupancy`):** Lệch phải rõ rệt (`P99 = 0,2514` gấp hơn `4 lần` trung vị `0,0597`), dao động hai đỉnh sáng/chiều đối xứng ngược với đường vận tốc (`STID`, **Shao et al., CIKM 2022**).

Biểu đồ phân phối và chu kỳ ngày/tuần: [`nb03_eda_and_cycles.png`](../outputs/figures/nb03_eda_and_cycles.png)

---

## 2. Nhận diện Trạng thái Mật độ cao & Công thức Tự hiệu chuẩn $(v_{\mathrm{hd}}, o_{\mathrm{sat}})$

### Cơ sở lý thuyết cho từng biến cảm biến
* **Vận tốc (`Speed`):** Quy chuẩn **FHWA (23 CFR 490.705, 2017)** xác định cao tốc bước vào vùng suy giảm khi vận tốc rơi xuống dưới `60%` vận tốc tự do ($v_{\mathrm{ff}}$).
* **Độ chiếm dụng (`Occupancy`):** **Payne & Tignor (TRR, 1978)** và **Persaud & Hall (TR-A, 1989)** chỉ ra độ chiếm dụng tỷ lệ trực tiếp với mật độ xe (không phụ thuộc số làn), giúp kết hợp cùng vận tốc để phân biệt ùn ứ thật sự với xe chạy chậm đơn lẻ.
* **Lưu lượng (`Flow`):** **Lorenz & Elefteriadou (TRR, 2001)** và **Brilon & Zurlinden (2003)** chứng minh hiện tượng *Capacity Drop* (lưu lượng đạt đỉnh năng lực rồi sụt giảm khi vỡ dòng). Vì tính không đơn điệu và phụ thuộc số làn, `Flow` không dùng làm ngưỡng cắt tĩnh trực tiếp mà đóng vai trò thước đo năng lực thông hành để xác định điểm bão hòa $o_{\mathrm{sat}}$ (và giữ lại làm đặc trưng chuỗi thời gian cho bước dự báo sau).

### Công thức tự hiệu chuẩn
$$v_{\mathrm{ff}} = \operatorname{median}(v \mid o < 0,05), \qquad v_{\mathrm{hd}} = 0,60\,v_{\mathrm{ff}}$$
$$o_{\mathrm{crit}} = \arg\max_{o} \tilde{Q}(o), \qquad o_{\mathrm{sat}} = \min\left\{o \le o_{\mathrm{crit}} : \tilde{Q}(o) \ge 0,90\,\tilde{Q}(o_{\mathrm{crit}})\right\}$$
$$H_i^{\mathrm{raw}}(t) = \mathbb{I}\!\left[\,(v_i(t) < v_{\mathrm{hd}}) \land (o_i(t) > o_{\mathrm{sat}})\,\right]$$

Trong đó: $v_i(t), o_i(t)$ là vận tốc (`mph`) và độ chiếm dụng (`ratio`) tại trạm $i$ ở bước $t$; $v_{\mathrm{ff}} = 67,10\text{ mph}$ là vận tốc tự do khi đường thoáng ($o < 0,05$); $v_{\mathrm{hd}} = 40,26\text{ mph}$ là ngưỡng tốc độ mật độ cao; $\tilde{Q}(o)$ là **lưu lượng trung vị** (`xe/5p`) trong từng giỏ độ chiếm dụng rộng `0,005` ($\ge 50$ mẫu); $o_{\mathrm{crit}} = 0,2925$ là điểm đạt lưu lượng đỉnh $\tilde{Q}_{\max} = 466,0\text{ xe/5p}$; và $o_{\mathrm{sat}} = 0,1425$ là mức độ chiếm dụng nhỏ nhất trên nhánh tăng đạt tối thiểu `90%` đỉnh $\tilde{Q}(o_{\mathrm{crit}})$. Nhờ dùng $\tilde{Q}(o)$ làm thước đo năng lực thông hành, công thức tự tìm đúng $o_{\mathrm{sat}}$ cho từng tuyến cao tốc mà không cần chọn tay.

| Tập hiệu chuẩn | $v_{\mathrm{ff}}$ (`mph`) | $v_{\mathrm{hd}}$ (`mph`) | $o_{\mathrm{crit}}$ | $o_{\mathrm{sat}}$ | $\tilde{Q}_{\max}$ (`xe/5p`) | Tỷ lệ mật độ cao tức thời |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PEMS08`** | 67,10 | 40,26 | 0,2925 | 0,1425 | 466,0 | `1,79%` |

> **Nhận xét (Phân vùng trên Biểu đồ Cơ bản):**
>
> * Đường trung vị $\tilde{Q}(o)$ trên biểu đồ `Flow – Occupancy` thể hiện rõ pha tăng tới $o_{\mathrm{sat}} = 0,1425$ và vùng đi ngang/giảm sau đỉnh $o_{\mathrm{crit}} = 0,2925$.
>
> * Đường vận tốc trung bình $\bar{v}(o)$ trên biểu đồ `Speed – Occupancy` giảm đơn điệu theo độ chiếm dụng, giúp cặp ngưỡng $(v < 40,26\text{ mph}) \land (o > 0,1425)$ tách gọn góc phần tư mật độ cao (`1,79%`).

Biểu đồ cơ bản và phân vùng ngưỡng: [`nb03_fundamental_thresholds.png`](../outputs/figures/nb03_fundamental_thresholds.png)

---

## 3. Lọc Độ bền Tối thiểu $D_{\min}$ & Kiểm định Độ nhạy Tham số

Trong văn học giao thông, **Lorenz & Elefteriadou (TRR, 2001)**, **Brilon & Zurlinden (2003)** và **HCM** sử dụng cửa sổ duy trì cố định `5–15 phút` để lọc nhiễu tức thời, còn **Chen, Skabardonis & Varaiya (TRR, 2004)** trên dữ liệu **PeMS `5 phút`** dùng bộ lọc cửa sổ trượt `5/7` bước (`25/35 phút`) cho nút cổ chai kéo dài. Để không chọn tay cứng và không làm mờ điểm khởi phát ở tầm cảnh báo `15 phút`, nghiên cứu tự động hóa tham số độ bền bằng **Quy tắc bảo toàn $\ge 95\%$ khối lượng thời lượng** trên `3.894` đợt vượt ngưỡng tức thời:

| $d$ (bước 5p) | Thời lượng (`phút`) | Số đợt giữ lại | Tỷ lệ xung nhiễu bị lọc (`%`) | Khối lượng thời lượng bảo toàn (`%`) |
| :---: | :---: | :---: | :---: | :---: |
| `1` | 5 | 3.894 | 0,00% | 100,00% |
| **`2` *(Chọn)*** | **10** | **2.624** | **32,61%** | **96,09%** |
| `3` | 15 | 2.036 | 47,71% | 92,48% |
| `4` | 20 | 1.667 | 57,19% | 89,07% |

Kiểm định độ nhạy đơn biến quanh cấu hình chuẩn (`0,60 / 0,90 / D_min = 2`, tỷ lệ bền vững `1,715%`):

| Yếu tố nhiễu loạn | `Speed Ratio` | `Cap Ratio` | $D_{\min}$ | Tỷ lệ bền vững (`%`) | Số đợt | Thời lượng TB (`phút`) | Trùng khớp vs. Chuẩn (`%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Speed Ratio` | 0,55 | 0,90 | 2 | 1,372% | 2.258 | 55,33 | 79,97% |
| **Chuẩn (`Baseline`)** | **0,60** | **0,90** | **2** | **1,715%** | **2.624** | **59,54** | **100,00%** |
| `Speed Ratio` | 0,65 | 0,90 | 2 | 2,024% | 3.119 | 59,11 | 84,74% |
| `Capacity Ratio` | 0,60 | 0,85 | 2 | 1,803% | 2.729 | 60,16 | 95,16% |
| `Capacity Ratio` | 0,60 | 0,95 | 2 | 1,688% | 2.597 | 59,20 | 98,42% |
| `Persistence D_min` | 0,60 | 0,90 | 1 | 1,785% | 3.894 | 41,75 | 96,09% |
| `Persistence D_min` | 0,60 | 0,90 | 3 | 1,651% | 2.036 | 73,84 | 96,24% |

Biểu đồ quy tắc $D_{\min}$ và độ nhạy: [`nb03_persistence_sensitivity.png`](../outputs/figures/nb03_persistence_sensitivity.png)

---

## 4. Kiểm chứng Trực quan Công thức & Lan truyền trên Đồ thị

* **Phân bố liên tục toàn mạng (`Top 20`, bỏ mốc cắt phụ `1%`):** Trong `170` trạm cảm biến trên `PEMS08`, có `106` trạm ghi nhận trạng thái mật độ cao bền vững (`>0%`) và `64` trạm luôn thông thoáng (`0%`), dẫn đầu là `N22` (`31,14%`), `N13` (`20,42%`), `N14` (`19,63%`), `N4` (`18,74%`) và `N9` (`17,96%`). Bản đồ đồ thị có hướng tô màu liên tục (`170` nút, `277` cạnh, `1` thành phần liên thông) cho thấy phổ mật độ đậm dần tại các cụm hành lang (`N22 – N4 – N14`, `N9 – N128`, `N65 – N47`) rồi nhạt dần ra các nhánh lân cận.
* **Kiểm chứng trực quan công thức tại trạm `Top 1` (`N22`, `Day 8` — `24 giờ`):** Các giai đoạn vận tốc rơi sâu (`~65` $\rightarrow$ `~20 mph`) kết hợp độ chiếm dụng tăng vọt vượt `0,1425` được vùng nhãn đỏ ($H=1$) khóa khớp hoàn toàn, trong khi các điểm chỉ vượt đơn biến đều bị loại sạch. Khe tạm hồi phục ngắn `10 phút` lúc `16:45–16:50` (`41,5–42,0 mph` rồi lập tức tụt lại `36,4 mph`) phản ánh hiện tượng dao động biên (*hysteresis*) của ngưỡng cứng đơn điểm, đồng thời gợi mở việc cảnh báo theo cửa sổ tương lai (`15 / 30 / 60 phút`) ở bước tiếp theo để tránh tắt cảnh báo quá sớm.
* **Tiến triển mật độ đậm dần trên đồ thị theo các bước gần nhau (`Day 21`, cách đều `45 phút`):** Ba lát cắt ngay trong pha khởi phát cao điểm sáng thể hiện rõ quá trình hình thành tắc nghẽn: `06:20` (tiền khởi phát: `Mean Occ = 0,077`, `1` trạm tại `N128`) $\rightarrow$ `07:05` (bùng phát cụm: `Mean Occ = 0,088`, `7` trạm tại `N22`, `N14`, `N13`, `N117`, `N128`) $\rightarrow$ `07:50` (cao điểm lan rộng: `Mean Occ = 0,099`, `14` trạm dọc các nhánh nối tiếp).

Biểu đồ minh họa Phần 4: [`nb03_top_bottlenecks.png`](../outputs/figures/nb03_top_bottlenecks.png) · [`nb03_bottleneck_graph.png`](../outputs/figures/nb03_bottleneck_graph.png) · [`nb03_n22_formula_check.png`](../outputs/figures/nb03_n22_formula_check.png) · [`nb03_graph_spatiotemporal_evolution.png`](../outputs/figures/nb03_graph_spatiotemporal_evolution.png)

* **Mốc bàn giao sang Bước 04:** Nhãn mật độ cao bền vững $H_i(t) = \mathbb{I}[\operatorname{Filter}_{\ge 2}((v_i(t) < 40,26) \land (o_i(t) > 0,1425))]$ cùng các tệp CSV tại `outputs/nb03_*.csv`.
* **Câu hỏi chuyển tiếp:** Sau khi đã xác định tiêu chí nhận diện mật độ cao bền vững và quan sát trực tiếp quá trình mật độ đậm dần rồi lan truyền trên đồ thị cao tốc, làm thế nào để tận dụng chuỗi quan sát quá khứ (`Flow`, `Speed`, `Occupancy`, chu kỳ thời gian) kết hợp cấu trúc đồ thị nhằm dự báo và phát cảnh báo sớm (`15`, `30` và `60 phút`) trước khi trạng thái này xảy ra?
