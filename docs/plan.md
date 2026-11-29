# Kế hoạch Nghiên cứu & Nhật ký Thay đổi (`docs/plan.md`)

Tài liệu này chốt toàn bộ khung bài toán, khoảng trống nghiên cứu, hai câu hỏi nghiên cứu và lộ trình thực nghiệm (`v8`) trên hai mạng lưới cảm biến cao tốc Caltrans PeMS (`PEMS08` làm tập nghiên cứu chính và `PEMS04` giữ độc lập hoàn toàn cho bước kiểm chứng chéo `NB05`). Tổng quan tài liệu tham khảo chuẩn IEEE xem tại [`literature_review.md`](./literature_review.md).

* **Ràng buộc cốt lõi:** Bài báo cuối kỳ chuẩn IEEE ($\approx 3.000$ từ), thuyết trình `10 phút`, trọng số trực quan hóa cao (`30%`), đảm bảo không rò rỉ dữ liệu (`0% leakage`) và đối chứng công bằng (*ceteris paribus*).
* **Ngăn xếp kỹ thuật (ĐÃ CHỐT):** **PyTorch** (`Python 3.12`, `.venv`, cố định `SEED = 42`), `NumPy`, `Pandas`, `SciPy`, `Scikit-learn`, `NetworkX`, `Matplotlib`, `Seaborn`.

---

## 1. Vấn đề Cốt lõi & Khoảng trống Nghiên cứu (`v8`)

### Tiêu đề Đề tài
* **EN:** *Physics-Informed Pre-Congestion Signals for Freeway Bottleneck Forecasting and Early Warning with Graph Attention*
* **VI:** *Tín hiệu Tiền tắc nghẽn Hướng Vật lý cho Bài toán Dự báo và Cảnh báo sớm Tắc nghẽn Cao tốc bằng Mạng Chú ý Đồ thị*

### Phát biểu Vấn đề (Problem Statement)
Tắc nghẽn trên đường cao tốc đô thị hiếm khi xuất hiện đồng loạt trên toàn tuyến; thay vào đó, sự cố vỡ dòng khởi phát tại một số ít nút cổ chai lặp lại rồi lan truyền ngược dòng thành sóng dừng–chạy. Tuy nhiên, các hệ thống giám sát giao thông hiện nay chủ yếu vẫn mang tính **thụ động** (chỉ phát hiện khi vận tốc đã sụp đổ và năng lực thông hành đã suy giảm), trong khi việc cảnh báo sớm trước `15–60 phút` đòi hỏi phải nhận diện được các tín hiệu bất ổn trước thời điểm vỡ dòng và chuyển hóa dự báo vật lý thành tín hiệu cảnh báo nhị phân tin cậy ngay tại thời điểm hiện tại $t$.

### Ba Khoảng trống Nghiên cứu (Research Gaps)
1. **Chưa có công thức chuẩn thống nhất để xác định trạng thái tắc nghẽn mật độ cao:** Các nghiên cứu trên PeMS (`Chen et al., 2004`; `Choe et al., 2002`; `FHWA 23 CFR 490.705`) sử dụng các ngưỡng tốc độ hoặc hằng số độ chiếm dụng khác nhau, hoặc đặt ngưỡng theo lưu lượng (`Flow`) vốn bị sai lệch bởi *Capacity Drop*; hiện chưa có công thức tự hiệu chuẩn thống nhất để nhận diện trạng thái mật độ cao (nguy cơ tắc nghẽn) ổn định khi chuyển giữa các thành phố khác nhau.
2. **Thiếu hệ tín hiệu tiền tắc nghẽn tường minh theo cả thời gian và không gian:** Các mô hình dự báo chuỗi thời gian đồ thị (STGNN) hiện nay chủ yếu dùng cảm biến thô, thiếu các tín hiệu chuyển pha tường minh theo **thời gian** (biến động khử dốc, tách cặp đa biến, độ dốc có dấu phân biệt vỡ dòng với phục hồi) và theo **không gian** (các chỉ số hình học tĩnh như *Betweenness Centrality* không định vị được điểm nghẽn thực tế, trong khi lan truyền ngược dòng mang tính động).
3. **Phần lớn nghiên cứu chỉ dự báo đơn biến `Flow`, thiếu bài toán cảnh báo sớm mật độ cao:** Đa số các công trình chuẩn hóa trên `PEMS04/08` (`ASTGCN`, `STSGCN`, `DCRNN`, `PDFormer`, `LibCity`, `BasicTS`) chỉ dừng ở hồi quy đơn biến lưu lượng `Flow`, hầu như chưa xây dựng bài toán **cảnh báo sớm trạng thái tắc nghẽn mật độ cao** (nhị phân `Bình thường / Cảnh báo` ngay tại thời điểm vận hành $t$).

---

## 2. Hai Câu hỏi Nghiên cứu (`v8` — Gọn, Trực diện, Mỗi Câu 1 Trọng tâm)

### Tầng Tiền xử lý Bắt buộc (Pre-RQ — ĐÃ HOÀN THÀNH)
* **Làm sạch dữ liệu thuần theo Chen et al. (*Transportation Research Record*, 2003)** (`src/cleaning.py`, `NB02`): Chẩn đoán 4 chỉ số ngày ($S_1 \dots S_4$) tách bạch đường vắng ban đêm khỏi lỗi cảm biến (`0.0` và đóng băng dương), phục hồi bằng hồi quy tuyến tính cặp trạm lân cận ($K = 5$, trọng số $R^2$) $\rightarrow$ đạt `0` lỗi tồn đọng trên cả `PEMS08` (`Flow r = 0,9711`) và `PEMS04` (`Flow r = 0,9671`).

---

### RQ1 — Tín hiệu Tiền tắc nghẽn theo Thời gian & Không gian (`NB03` — thuần `PEMS08`)
* **EN:** *What are the clearest temporal and spatial pre-congestion signals that emerge prior to freeway traffic breakdown?*
* **VI:** *Trước khi sự kiện tắc nghẽn cao tốc bùng phát, đâu là những tín hiệu tiền tắc nghẽn rõ ràng nhất theo cả chiều thời gian và lan truyền không gian?*

**Mạch triển khai giải quyết `RQ1`:**
1. **Bước 1 — Xác định điều kiện sự kiện tắc nghẽn tự hiệu chuẩn:** Để tìm tín hiệu *trước khi tắc*, trước hết phải định nghĩa rõ *khi nào là tắc*. Kế thừa các nguyên lý đã chứng minh từ văn học (**FHWA 23 CFR 490.705** `< 60%` vận tốc giới hạn, mốc kinh nghiệm `~40 mph` của **Chen et al., 2004**, kết hợp vận tốc–độ chiếm dụng của **Choe et al., 2002**, **Persaud & Hall, 1989**, **Kerner, 2004** và *Capacity Drop* của **Cassidy & Bertini, 1999**), dự án tổng hợp công thức tự hiệu chuẩn trực tiếp từ Biểu đồ Cơ bản (chỉ trên `Train 60%` khi mô hình hóa):
   * $v_{\mathrm{ff}} = \mathrm{median}(v \mid o < 0{,}05)$, $v_{\mathrm{cong}} = 0{,}60\,v_{\mathrm{ff}}$, $v_{\mathrm{sync}} = 0{,}80\,v_{\mathrm{ff}}$.
   * $o_{\mathrm{crit}} = \arg\max_{o \in [0, 0{,}45]} \tilde{Q}(o)$ và $o_{\mathrm{sat}} = \min\{o \le o_{\mathrm{crit}} : \tilde{Q}(o) \ge 0{,}90\,\tilde{Q}(o_{\mathrm{crit}})\}$.
   * **Điều kiện tắc thực:** $C_i(t) = \mathbb{I}[v_i(t) < v_{\mathrm{cong}} \land o_i(t) \ge o_{\mathrm{sat}}]$. Áp dụng trực tiếp cho `PEMS08` (`40,26 mph`, $o_{\mathrm{sat}} = 0{,}1375$) và `PEMS04` (`40,32 mph`, $o_{\mathrm{sat}} = 0{,}1025$), đồng thời chứng minh loại trừ ngưỡng `Flow` do *Capacity Drop* (`-13,7%`).
2. **Bước 2 — Trích xuất và chứng minh bộ `14` tín hiệu cục bộ thống nhất theo thời gian (`H = 12` = `60 phút`):** Kết hợp `3` biến cảm biến thô `[Flow, Occ, Speed]` với `4` nhóm tín hiệu nhân quả:
   * **Nhóm 1 — Dao động khử xu hướng (`3` kênh — *Kerner, 2004*):** `occ_rstd`, `spd_rstd`, `flow_rstd` (độ lệch chuẩn phần dư OLS, loại nhiễu sườn tăng giờ cao điểm).
   * **Nhóm 2 — Liên kết đa biến CSD (`2` kênh — *Chattopadhyay & Gupta, RSOS 2026*):** `occ_spd_corr` ($-\mathrm{corr}(o, v)$) và `flow_occ_decouple` ($-\mathrm{corr}(q, o)$).
   * **Nhóm 3 — Độ dốc có dấu (`2` kênh — *California / McMaster*):** `occ_slope`, `spd_slope` (phân tách rạch ròi pha vỡ dòng với pha phục hồi thoát tắc để chống báo động giả).
   * **Nhóm 4 — Chu kỳ thời gian đồng pha (`4` kênh — *STID, Shao et al., CIKM 2022*):** `tod_sin`, `tod_cos`, `dow_sin`, `dow_cos` (đồng bộ đúng pha lịch dương thực giữa `PEMS08` và `PEMS04`, tương quan lưu lượng 24 giờ đạt cực đại tại độ lệch `0h` với `r = 0,9949`).
   * Chứng minh trực quan trên quỹ đạo đầy đủ `−60 → +90 phút` (`n = 3.199` sự kiện tắc sạch) và kiểm định `ROC-AUC` / `PR-AUC` (`+22,51%` đến `+31,66%`).
3. **Bước 3 — Chứng minh tín hiệu lan truyền không gian động:** Phản bác giả thuyết hình học tĩnh (`Betweenness` — *Li et al., PNAS 2015*, `ρ = 0,0654`, `p = 0,3966`) và chứng minh tương tác động hai chiều `In + Out` (*DCRNN, 2018*; *PDFormer, 2023*) nâng tiếp `Val PR-AUC` từ `+1,88%` (`5p`) đến `+5,48%` (`30p`, `p = 2,98 × 10^-85`), với chiều lan truyền ngược hạ lưu (`Out`) trội ở chân trời xa.

---

### RQ2 — Hiệu quả trong Cảnh báo sớm Trạng thái Tắc nghẽn Mật độ cao (`NB04` trên `PEMS08`, kiểm chứng độc lập trên `PEMS04` ở `NB05`)
* **EN:** *Does incorporating these pre-congestion signals improve early warning of high-density congestion across independent freeway networks?*
* **VI:** *Việc tích hợp các tín hiệu tiền tắc nghẽn này có giúp mô hình cảnh báo sớm trạng thái tắc nghẽn mật độ cao tốt hơn trên các mạng lưới cao tốc độc lập hay không?*

**Mạch triển khai giải quyết `RQ2`:**
1. **Bước 1 — Định nghĩa bài toán Dự báo kết hợp Cảnh báo sớm nhị phân tại thời điểm $t$ (`Any-step`):**
   * **Tầng 1 (Dự báo vật lý đa biến — Hồi quy `MAE`):** Tại thời điểm hiện tại $t$, từ cửa sổ quá khứ `60 phút` ($t-11 \dots t$), dự báo liên tục `[Flow, Occupancy, Speed]` cho cả `12` bước tương lai ($h = 1 \dots 12$, tương ứng $t+5 \to t+60$ phút).
   * **Tầng 2 (Cảnh báo sớm nhị phân ngay tại thời điểm $t$ — `0: Bình thường` / `1: Cảnh báo`):** Áp đối xứng quy tắc `Any-step` trên cửa sổ liên tục $h \in \{1, \dots, W\}$ ($W \in \{3, 6, 12\}$ tương ứng `15 / 30 / 60 phút`) cho cả nhãn thực tế lẫn dự báo (ngưỡng $C_i$ hiệu chuẩn thuần trên `Train 60%`, không làm biến đầu vào):
     $$\text{Alert}_i(t;\,W) = \max_{h \in \{1,\dots,W\}} \mathbb{I}\!\left[\hat{v}_i(t+h) < v_{\mathrm{cong}} \;\land\; \hat{o}_i(t+h) \ge o_{\mathrm{sat}}\right] \in \{0, 1\}$$
     Chỉ cần ít nhất một bước trong $W$ phút tới rơi vào trạng thái mật độ cao $\rightarrow$ hiển thị ngay tại thời điểm $t$ trạng thái **`1` (Cảnh báo)**, ngược lại là **`0` (Bình thường)**; đánh giá đồng thời `F1`, `Precision`, `Recall`, `Accuracy` (tránh thiên lệch do mất cân bằng lớp) song song với `MAE` hồi quy.
2. **Bước 2 — Kiểm định *ceteris paribus* trên kiến trúc đóng băng (`ST-GATv2`) xuyên hai thành phố độc lập:**
   * Sử dụng duy nhất một khung mạng quy nạp nhẹ đóng băng kế thừa **ST-GAT** (*Zhang et al., 2019*) nâng cấp **GATv2** (*Brody et al., 2022*): `Shared LSTM (d = 32)` $\rightarrow$ `2-layer Multi-Head GATv2 (4 heads, Self / In / Out)` $\rightarrow$ `Residual Multi-Step Head`, huấn luyện theo chuẩn `60 / 20 / 20` (`12 → 12`, `L1Loss`, `SEED = 42`, *LibCity 2021 / BasicTS 2025*).
   * Đánh giá đối xứng trên cả `PEMS08` (`170` trạm) và `PEMS04` (`307` trạm, kèm chuyển giao *Zero-Shot* `0` epoch) ở cả **chỉ số hồi quy** (`Std-MAE`, `MAE` từng biến và tại các nút cổ chai) lẫn **chỉ số cảnh báo sớm nhị phân** (`Accuracy`, `F1`, `Precision`, `Recall` ở cửa sổ `15 / 30 / 60 phút`).
3. **Bước 3 — Kiểm chứng ngược bổ trợ cho `RQ1` (Diagnostic Verification):**
   * So sánh loại trừ từng nhóm (`Raw 3`, `Base 7`, `+G1`, `+G2`, `+G3`, `Full 14`), phân tích độ quan trọng hoán vị `Test PFI` (`14/14` kênh dương, `Spearman ρ = 0,9956` giữa hai thành phố) và trích xuất trọng số chú ý cạnh `GATv2` (`Out` tăng `+22,5%` trên `PEMS04` và `+66,7%` tại nút cổ chai `N22` của `PEMS08`) nhằm xác nhận các tín hiệu thời gian–không gian ở `RQ1` thực sự được mô hình khai thác đúng bản chất vật lý.

---

## 3. Lộ trình 5 Notebook & Báo cáo

| Bước | Notebook (`notebooks/`) | Báo cáo (`docs/`) | Trạng thái | Mục tiêu cốt lõi |
| :---: | :--- | :--- | :---: | :--- |
| **01** | [`01_Overview.ipynb`](../notebooks/01_Overview.ipynb) | [`01_Overview_Report.md`](./01_Overview_Report.md) | Hoàn thành | Tổng quan bài toán (`v8`: `RQ1–RQ2`) & kiểm toán 4 tập PeMS (`PEMS08` chính, `PEMS04` kiểm chứng). |
| **02** | [`02_Data_Cleaning_and_Interpolation.ipynb`](../notebooks/02_Data_Cleaning_and_Interpolation.ipynb) | [`02_Data_Cleaning_Report.md`](./02_Data_Cleaning_Report.md) | Hoàn thành | Làm sạch thuần **Chen et al. (2003)** (`0` lỗi tồn đọng trên `PEMS08` & `PEMS04`). |
| **03** | [`03_EDA_and_Bottleneck_Analysis.ipynb`](../notebooks/03_EDA_and_Bottleneck_Analysis.ipynb) | [`03_EDA_and_Bottleneck_Report.md`](./03_EDA_and_Bottleneck_Report.md) | Hoàn thành | **RQ1 (`PEMS08`):** Công thức tắc nghẽn tự hiệu chuẩn & loại trừ `Flow` $\rightarrow$ Bộ `14` tín hiệu tiền tắc nghẽn theo thời gian (`+22,51%` đến `+31,66% PR-AUC`) $\rightarrow$ Đồ thị động `In + Out` (`+1,88%` đến `+5,48%`) vs. `Betweenness` tĩnh (`p = 0,3966`). |
| **04** | [`04_Modeling_and_Feature_Contribution.ipynb`](../notebooks/04_Modeling_and_Feature_Contribution.ipynb) | [`04_Modeling_Report.md`](./04_Modeling_Report.md) | Hoàn thành *(sẽ bổ sung bảng cảnh báo cửa sổ)* | **RQ2 (`PEMS08`):** Đối chứng `6` cấu hình trên `ST-GATv2` đóng băng (`Std-MAE -8,19%` vs Raw, `-2,17%` vs Base), cảnh báo sớm nhị phân `15/30/60p` tại thời điểm $t$, kèm kiểm chứng ngược `PFI` (`14/14` dương) & chú ý `GATv2`. |
| **05** | [`05_Cross_Map_Validation_PEMS04.ipynb`](../notebooks/05_Cross_Map_Validation_PEMS04.ipynb) | [`05_Cross_Map_Validation_Report.md`](./05_Cross_Map_Validation_Report.md) | Hoàn thành *(sẽ bổ sung bảng cảnh báo cửa sổ)* | **RQ2 (`PEMS04` độc lập) & Kết luận:** Đối chứng đối xứng `6` cấu hình (`Std-MAE -6,25%` vs Raw, `-1,38%` vs Base, kèm *Zero-Shot*), cảnh báo sớm nhị phân `15/30/60p`, nhất quán `PFI` (`ρ = 0,9956`), chú ý `GATv2` (`Out +22,5%`) & Kết luận. |

---

## 4. Nhật ký Thay đổi (Change Log)

| Ngày | Phiên bản | Chi tiết cập nhật | Trạng thái |
| :--- | :---: | :--- | :---: |
| 2026-11-28 | v1–v6 | Rà soát văn học PeMS, chuyển sang PyTorch, hoàn tất làm sạch **Chen et al. (2003)** (`0` lỗi), tách `PEMS04` độc lập, nâng cấp dao động khử dốc + độ dốc có dấu. | Hoàn thành |
| 2026-11-28 | v7–v7.2 | Hoàn tất toàn bộ `NB01–NB05` và mã nguồn `src/` (`ST-GATv2` quy nạp, đối chứng đối xứng 6 cấu hình trên `PEMS08` & `PEMS04`, `PFI ρ = 0,9956`, chú ý `GATv2`). | Hoàn thành |
| 2026-11-29 | **v8** | **CHỐT LẠI BÀI TOÁN & 2 CÂU HỎI NGHIÊN CỨU TỐI GIẢN:** Tinh gọn mỗi RQ còn đúng `1` câu hỏi trực diện (`RQ1`: tín hiệu tiền tắc nghẽn theo thời gian & không gian; `RQ2`: hiệu quả dự báo & cảnh báo sớm tắc nghẽn nhị phân trên mạng lưới độc lập); chuyển `Ablation / PFI / Attention` làm bước kiểm chứng ngược cho `RQ1`; chuẩn hóa đầu ra vận hành thành **Cảnh báo sớm nhị phân ngay tại thời điểm $t$** (`0 = Bình thường`, `1 = Cảnh báo` cho cửa sổ `15 / 30 / 60 phút`); chuẩn hóa trích dẫn **FHWA 23 CFR 490.705** và **Choe et al. (*TRR* 1811, 2002)**. | Chặng 1 hoàn tất |
