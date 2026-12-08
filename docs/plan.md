# Kế hoạch Nghiên cứu (`docs/plan.md`)

Tài liệu này định nghĩa khung bài toán, hai câu hỏi nghiên cứu và lộ trình thực nghiệm trên hai mạng lưới cảm biến cao tốc Caltrans PeMS (`PEMS08` làm tập nghiên cứu chính và `PEMS04` giữ độc lập hoàn toàn cho bước kiểm chứng xuyên thành phố và chuyển giao *Zero-Shot* ở `NB05`). Tổng quan tài liệu tham khảo chuẩn IEEE xem tại [`literature_review.md`](./literature_review.md).

* **Ràng buộc cốt lõi:** Bài báo cuối kỳ chuẩn IEEE ($\approx 3.000$ từ), thuyết trình `10 phút`, trọng số trực quan hóa cao (`30%`), đảm bảo không rò rỉ dữ liệu (`0% leakage`) và đối chứng tách đơn biến công bằng (*ceteris paribus*).
* **Ngăn xếp kỹ thuật:** **PyTorch** (`Python 3.12`, `.venv`, cố định `SEED = 42`), `Scikit-learn` (`HistGradientBoostingRegressor`), `NumPy`, `Pandas`, `SciPy`, `NetworkX`, `Matplotlib`, `Seaborn`.

---

## 1. Vấn đề Cốt lõi & Khoảng trống Nghiên cứu

### Tiêu đề Đề tài
* **EN:** *Asymmetric Quantile Spatio-Temporal Graph Forecasting with Self-Calibrated Thresholding for Freeway High-Density Early Warning*
* **VI:** *Dự báo Đồ thị Không gian–Thời gian Phân vị Bất đối xứng với Ngưỡng Tự hiệu chuẩn cho Bài toán Cảnh báo sớm Mật độ cao Cao tốc*

### Phát biểu Vấn đề (Problem Statement)
Tắc nghẽn trên đường cao tốc đô thị thường khởi phát tại các nút cổ chai lặp lại rồi lan truyền ngược dòng thành sóng dừng–chạy. Tuy nhiên, các hệ thống giám sát giao thông hiện nay chủ yếu vẫn mang tính **thụ động** (chỉ phát hiện khi vận tốc đã sụp đổ và năng lực thông hành đã suy giảm), trong khi việc cảnh báo sớm trước `15–60 phút` đòi hỏi hai năng lực gắn kết: (1) xác định được trạng thái mật độ cao bền vững bằng công thức tự thích nghi giữa các thành phố, và (2) khắc phục hiện tượng làm mượt về trung vị của các mô hình hồi quy đa bước khi áp ngưỡng cảnh báo nhị phân.

### Hai Khoảng trống Nghiên cứu (Research Gaps)
1. **Thiếu công thức tự hiệu chuẩn trạng thái mật độ cao bền vững xuyên thành phố:** Các nghiên cứu trên PeMS thường dùng ngưỡng tốc độ cố định, đặt ngưỡng theo lưu lượng (`Flow`) vốn bị sai lệch bởi *Capacity Drop*, hoặc không lọc các dao động thoáng qua một bước `5 phút` khiến nhãn bị nhiễu.
2. **Nghịch lý giữa hồi quy điểm đối xứng và phân loại nhị phân trực tiếp trong bài toán cảnh báo sớm:** Đa số mô hình dự báo trên `PEMS04/08` tối ưu hồi quy điểm đối xứng (`L1`/`L2`) nên đường dự báo ở chân trời `30–60 phút` bị kéo mượt về trung vị, dẫn đến tỷ lệ bắt sớm đợt tắc mới (`Episode DR%`) rất thấp khi áp ngưỡng vật lý; ngược lại, các mô hình **phân loại nhị phân trực tiếp** tuy học trực tiếp nhãn tắc nhưng đánh mất quỹ đạo vật lý diễn giải được $(\hat{v}, \hat{o})$ và bị khóa cứng vào tỷ lệ lớp cùng ngưỡng xác suất cục bộ của thành phố huấn luyện, gây suy giảm mạnh khi chuyển giao sang thành phố khác. Điều này đặt ra nhu cầu xây dựng **khung dự báo hồi quy phân vị bất đối xứng kết hợp áp ngưỡng tự hiệu chuẩn** và kiểm chứng tính phổ quát trên cả họ mạng học sâu đồ thị lẫn chuẩn công nghiệp cây tăng cường.

---

## 2. Hai Câu hỏi Nghiên cứu

### Tầng Tiền xử lý Bắt buộc (Pre-RQ)
* **Làm sạch dữ liệu thuần theo Chen et al. (*Transportation Research Record*, 2003)** (`src/cleaning.py`, `NB02`): Chẩn đoán 4 chỉ số ngày ($S_1 \dots S_4$) tách bạch đường vắng ban đêm khỏi lỗi cảm biến (`0.0` và đóng băng dương), phục hồi bằng hồi quy tuyến tính cặp trạm lân cận ($K = 5$, trọng số $R^2$) $\rightarrow$ đạt `0` lỗi tồn đọng trên cả `PEMS08` và `PEMS04`.

---

### RQ1 — Công thức Tự hiệu chuẩn Ngưỡng Mật độ cao Bền vững (`NB03` — thuần `PEMS08`)
* **EN:** *How can a self-calibrated criterion be formulated to identify sustained high-density traffic states across independent freeway networks?*
* **VI:** *Làm thế nào để xây dựng công thức tự hiệu chuẩn xác định trạng thái giao thông mật độ cao bền vững, có khả năng thích nghi giữa các mạng lưới cao tốc độc lập?*

**Mạch triển khai giải quyết `RQ1` (tuyến tính EDA trước $\rightarrow$ Công thức sau):**
1. **Bước 1 — Khám phá dữ liệu (EDA) & Chu kỳ thời gian:** Phân tích phân phối 3 biến `[Flow, Speed, Occupancy]` và chu kỳ ngày/tuần (`STID`, Shao et al., 2022) trên `PEMS08`.
2. **Bước 2 — Loại trừ `Flow` & Công thức tự hiệu chuẩn toàn mạng:** Chứng minh `Flow` phi đơn điệu do *Capacity Drop* (Lorenz & Elefteriadou, 2001; Brilon & Zurlinden, 2003). Kế thừa **FHWA 23 CFR 490.705** (`< 60%` FFS), **Payne & Tignor (1978)**, **Persaud & Hall (1989)**, **Chen et al. (2004)** và **Choe et al. (2002)**, hiệu chuẩn thuần trên `Train (60%)`:
   * $v_{\mathrm{ff}} = \operatorname{median}(v \mid o < 0{,}05)$, $v_{\mathrm{hd}} = 0{,}60\,v_{\mathrm{ff}}$.
   * $o_{\mathrm{crit}} = \arg\max_{o \in [0, 0{,}45]} \tilde{Q}(o)$ và $o_{\mathrm{sat}} = \min\{o \le o_{\mathrm{crit}} : \tilde{Q}(o) \ge 0{,}90\,\tilde{Q}(o_{\mathrm{crit}})\}$.
3. **Bước 3 — Công thức tự hiệu chuẩn độ bền tối thiểu $D_{\min}$, Phân tích độ nhạy & Graph EDA:**
   * Áp dụng quy tắc bảo toàn $\ge 95\%$ tổng thời lượng mật độ cao (*95% Mass-Preserving Persistence Rule*):
     $$D_{\min} = \max\left\{\, d \in \mathbb{N}^+ \;:\; \frac{\sum_{e \in \mathcal{E}_{\mathrm{train}},\, L(e) \ge d} L(e)}{\sum_{e \in \mathcal{E}_{\mathrm{train}}} L(e)} \;\ge\; 0{,}95 \,\right\}$$
   * Trạng thái mật độ cao bền vững $H_i(t) \in \{0, 1\}$ chỉ giữ các chuỗi liên tiếp có độ dài $\ge D_{\min}$ bước thỏa $(v_i(t) < v_{\mathrm{hd}} \land o_i(t) \ge o_{\mathrm{sat}})$.
   * Thực hiện **Sensitivity Analysis** cho `cong_speed_ratio` $\in \{0{,}55, 0{,}60, 0{,}65\}$, `cap_ratio` $\in \{0{,}85, 0{,}90, 0{,}95\}$ và $D_{\min} \in \{1, 2, 3\}$; trực quan hóa phân bố không–thời gian trên đồ thị cảm biến có hướng.

---

### RQ2 — Dự báo Phân vị Bất đối xứng trên Đồ thị & Áp ngưỡng Tự hiệu chuẩn (`NB04` trên `PEMS08`, kiểm chứng & Zero-Shot trên `PEMS04` ở `NB05`)
* **EN:** *Does asymmetric quantile graph forecasting with self-calibrated thresholding improve early warning and cross-city transfer?*
* **VI:** *Dự báo phân vị bất đối xứng trên đồ thị hai chiều kết hợp áp ngưỡng tự hiệu chuẩn có cải thiện cảnh báo sớm mật độ cao và chuyển giao xuyên thành phố không?*

**Mạch triển khai giải quyết `RQ2`:**
1. **Bước 1 — Thiết lập bài toán Cảnh báo sớm Nhị phân & Hàm Mất mát Phân vị Bất đối xứng:**
   * Đầu vào tối giản **`Base (7)`**: `[Flow, Occupancy, Speed, tod_sin, tod_cos, dow_sin, dow_cos]` (chuẩn hóa z-score thuần `Train 60%` cho 3 biến cảm biến).
   * **Hàm mất mát đề xuất (`Asymmetric Pinball Loss`, Koenker & Bassett, 1978):** Huấn luyện mô hình dự báo cận dưới tốc độ ($q_v = 0{,}10$, `P10`) và cận trên độ chiếm dụng ($q_o = 0{,}90$, `P90`), sau đó **áp thẳng** ngưỡng tự hiệu chuẩn $(v_{\mathrm{hd}}, o_{\mathrm{sat}})$ lên $(\hat{v}, \hat{o})$ để bật cảnh báo nhị phân cửa sổ $W \in \{15, 30, 60\}$ phút ($k \in \{3, 6, 12\}$ bước):
     $$\text{Alert}_i(t;\,W) = \max_{1 \le h \le k} \mathbb{I}\!\left[\hat{v}_i(t+h) < v_{\mathrm{hd}} \;\land\; \hat{o}_i(t+h) \ge o_{\mathrm{sat}}\right] \in \{0, 1\}$$
2. **Bước 2 — Ma trận Đối chứng Tách đơn biến 6 Mô hình Quy nạp (`SEED = 42`, `60/20/20`, `12 -> 12`):**
   * `1. Persistence` ($H_i(t)$, mốc sàn `Episode DR = 0,0%`)
   * `2. GRU-Only (Pinball)` (mạng `GRU` 1 tầng dùng chung, `d_model = 48`, không đồ thị, đối chứng vai trò lan truyền không gian)
   * `3. BiDiff-GRU (L1)` (`GRU` 1 tầng giống hệt + 2 tầng khuếch tán hai chiều $\mathbf{P}_f, \mathbf{P}_b$ theo **Li et al., ICLR 2018**, huấn luyện bằng `L1` trung vị)
   * `4. BiDiff-GRU (Pinball)` (cùng kiến trúc `BiDiff-GRU` nhưng dùng `Asymmetric Pinball P10/P90`)
   * `5. GBDT-2Way (L1)` (chuẩn công nghiệp `HistGradientBoostingRegressor` với `loss='absolute_error'` trên `37` đặc trưng bảng không–thời gian hai chiều $\mathbf{P}_f, \mathbf{P}_b$)
   * `6. GBDT-2Way (Pinball)` (cùng đặc trưng `GBDT-2Way` nhưng dùng `loss='quantile'`, `Occ q=0,90` & `Speed q=0,10`)
   * **Thước đo đánh giá chuẩn ITS:** `All Acc%`, `All F1`, `Episode DR%` (`clean_gap = W` để `Persistence = 0,0%`), `FAR%`, `Mean Lead-Time (phút)`, và `MAE (Speed / Occ)`. Kèm **Error Analysis** (phân tích ca `Missed FN` và `False Alarm FP` trên chân trời `30 phút`).
3. **Bước 3 — Kiểm chứng độc lập, Chuyển giao *Zero-Shot*, Phân tích Quỹ đạo Dự báo & Tổng kết (`NB05`):**
   * Tái lập công thức ngưỡng bền vững ($v_{\mathrm{hd}}, o_{\mathrm{sat}}, D_{\min}$) + *Sensitivity Analysis* trên `Train (60%)` của `PEMS04` (`307` trạm).
   * Đánh giá **Zero-Shot Transfer (`0` epoch: `PEMS08` $\rightarrow$ `PEMS04`)** và huấn luyện cục bộ đối xứng cho cả 6 mô hình trên `PEMS04`.
   * Trực quan hóa quỹ đạo dự báo vật lý (`Speed`, `Occupancy`) & thời điểm kích hoạt cảnh báo sớm (`Zero-Shot` vs. `Local`) trên nút cổ chai `PEMS04`, sau đó tách riêng phần **Tổng kết Toàn dự án**.

---

## 3. Lộ trình 5 Notebook & Báo cáo

| Bước | Notebook (`notebooks/`) | Báo cáo (`docs/`) | Mục tiêu cốt lõi |
| :---: | :--- | :--- | :--- |
| **01** | [`01_Overview.ipynb`](../notebooks/01_Overview.ipynb) | [`01_Overview_Report.md`](./01_Overview_Report.md) | Tổng quan đề tài, 2 RQ & kiểm toán 4 tập PeMS (`PEMS08` chính, `PEMS04` kiểm chứng). |
| **02** | [`02_Data_Cleaning_and_Interpolation.ipynb`](../notebooks/02_Data_Cleaning_and_Interpolation.ipynb) | [`02_Data_Cleaning_Report.md`](./02_Data_Cleaning_Report.md) | Làm sạch thuần **Chen et al. (2003)** (`0` lỗi tồn đọng trên `PEMS08` & `PEMS04`). |
| **03** | [`03_EDA_and_Bottleneck_Analysis.ipynb`](../notebooks/03_EDA_and_Bottleneck_Analysis.ipynb) | [`03_EDA_and_Bottleneck_Report.md`](./03_EDA_and_Bottleneck_Report.md) | **RQ1 (`PEMS08`):** EDA 3 biến & `STID` $\rightarrow$ Loại `Flow` & tự hiệu chuẩn $(v_{\mathrm{hd}}, o_{\mathrm{sat}})$ $\rightarrow$ Tự tính $D_{\min}$, *Sensitivity Analysis* & Graph EDA. |
| **04** | [`04_Early_Warning_Modeling.ipynb`](../notebooks/04_Early_Warning_Modeling.ipynb) | [`04_Modeling_Report.md`](./04_Modeling_Report.md) | **RQ2 (`PEMS08`):** Đối chứng tách đơn biến 6 mô hình quy nạp (`Persistence`, `GRU-Only`, `BiDiff-GRU L1/Pinball`, `GBDT-2Way L1/Pinball`) theo chuẩn ITS nhị phân + *Error Analysis*. |
| **05** | [`05_Cross_Map_Validation_PEMS04.ipynb`](../notebooks/05_Cross_Map_Validation_PEMS04.ipynb) | [`05_Cross_Map_Validation_Report.md`](./05_Cross_Map_Validation_Report.md) | **Kiểm chứng (`PEMS04`) & Tổng kết:** Tự hiệu chuẩn ngưỡng & $D_{\min}$, *Zero-Shot* (`PEMS08` $\rightarrow$ `PEMS04`), đối chứng cục bộ 6 mô hình, trực quan quỹ đạo dự báo & cảnh báo sớm, và Tổng kết toàn dự án. |
