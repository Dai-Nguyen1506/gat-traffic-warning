# Physics-Informed Pre-Congestion Signals for Freeway Bottleneck Forecasting and Early Warning with Graph Attention

**Tín hiệu Tiền tắc nghẽn Hướng Vật lý cho Bài toán Dự báo và Cảnh báo sớm Tắc nghẽn Cao tốc bằng Mạng Chú ý Đồ thị**

Dự án nghiên cứu cuối kỳ môn *Data Visualization & Analytics* (bài báo chuẩn IEEE $\approx 3.000$ từ, slide `10 phút`) trên hai mạng lưới cảm biến cao tốc Caltrans PeMS (`PEMS08` làm tập nghiên cứu chính và `PEMS04` giữ độc lập hoàn toàn cho bước kiểm chứng chéo `NB05`). Chi tiết định hướng (`v8`) xem tại [`docs/plan.md`](./docs/plan.md) và tổng quan tài liệu tham khảo chuẩn IEEE tại [`docs/literature_review.md`](./docs/literature_review.md).

---

## 1. Vấn đề Cốt lõi & 2 Câu hỏi Nghiên cứu (`v8`)

Giám sát giao thông cao tốc hiện nay vẫn mang tính thụ động (chỉ phát hiện khi vận tốc đã sụp đổ), trong khi các mô hình dự báo chuỗi thời gian thường chỉ dùng dữ liệu cảm biến thô mà thiếu các tín hiệu tiền tắc nghẽn tường minh và thiếu quy tắc chuyển đổi sang cảnh báo sớm tự thích nghi giữa các thành phố. Dự án giải quyết hai câu hỏi nghiên cứu trực diện:

* **RQ1:** *Trước khi sự kiện tắc nghẽn cao tốc bùng phát, đâu là những tín hiệu tiền tắc nghẽn rõ ràng nhất theo cả chiều thời gian và lan truyền không gian?*
* **RQ2:** *Việc tích hợp các tín hiệu tiền tắc nghẽn này có giúp mô hình cảnh báo sớm trạng thái tắc nghẽn mật độ cao tốt hơn trên các mạng lưới cao tốc độc lập hay không?*

---

## 2. Lộ trình 5 Notebook & Báo cáo

| Bước | Notebook (`notebooks/`) | Báo cáo (`docs/`) | Trạng thái | Mục tiêu chính |
| :---: | :--- | :--- | :---: | :--- |
| **01** | [`01_Overview.ipynb`](./notebooks/01_Overview.ipynb) | [`01_Overview_Report.md`](./docs/01_Overview_Report.md) | Hoàn thành | Kiểm toán 4 tập PeMS; chọn `PEMS08` (chính) và `PEMS04` (kiểm chứng độc lập). |
| **02** | [`02_Data_Cleaning_and_Interpolation.ipynb`](./notebooks/02_Data_Cleaning_and_Interpolation.ipynb) | [`02_Data_Cleaning_Report.md`](./docs/02_Data_Cleaning_Report.md) | Hoàn thành | Chẩn đoán 4 chỉ số $S_1 \dots S_4$ & hồi quy cặp lân cận thuần **Chen et al. (2003)** (`0` lỗi tồn đọng). |
| **03** | [`03_EDA_and_Bottleneck_Analysis.ipynb`](./notebooks/03_EDA_and_Bottleneck_Analysis.ipynb) | [`03_EDA_and_Bottleneck_Report.md`](./docs/03_EDA_and_Bottleneck_Report.md) | Hoàn thành | **RQ1 (`PEMS08`):** Công thức tắc nghẽn tự hiệu chuẩn (FHWA `< 60%` FFS + Biểu đồ Cơ bản) & loại trừ `Flow`; chứng minh bộ `14` tín hiệu cục bộ (`+22,51%` đến `+31,66% PR-AUC`) và đồ thị động `In + Out` (`+1,88%` đến `+5,48%`) vs. `Betweenness` tĩnh (`p = 0,3966`). |
| **04** | [`04_Modeling_and_Feature_Contribution.ipynb`](./notebooks/04_Modeling_and_Feature_Contribution.ipynb) | [`04_Modeling_Report.md`](./docs/04_Modeling_Report.md) | Hoàn thành | **RQ2 (`PyTorch`, `PEMS08`):** Đóng băng kiến trúc `ST-GATv2` đối chứng `6` cấu hình (`Std-MAE -8,19%` vs `Raw`, `-2,17%` vs `Base`), cảnh báo sớm nhị phân ngay tại $t$ (`15/30/60p`: `Acc 99,2%/98,8%/98,1%`, `Prec 94,3%–96,1%`), kèm kiểm chứng ngược `PFI` (`14/14` dương) & chú ý `GATv2`. |
| **05** | [`05_Cross_Map_Validation_PEMS04.ipynb`](./notebooks/05_Cross_Map_Validation_PEMS04.ipynb) | [`05_Cross_Map_Validation_Report.md`](./docs/05_Cross_Map_Validation_Report.md) | Hoàn thành | **RQ2 (`PEMS04` độc lập) & Kết luận:** Tự hiệu chuẩn ngưỡng thuần `Train` ($o_{\text{sat}} = 0{,}1025$), đối chứng đối xứng `6` cấu hình (`Std-MAE -6,25%` vs `Raw`, `-1,38%` vs `Base`, kèm *Zero-Shot*), cảnh báo sớm nhị phân (`Acc 99,1%/98,6%/97,6%`, `Prec 95,2%–96,5%`), nhất quán `PFI` (`ρ = 0,9956`) & chú ý `GATv2` (`Out +22,5%`). |

---

## 3. Công thức Tắc nghẽn, Bộ Tín hiệu & Đầu ra Cảnh báo sớm

* **Tiền xử lý chuẩn:** Thuần **Chen et al. (*TRR*, 2003)** (`src/cleaning.py`) — đạt `0` lỗi tồn đọng trên `PEMS08` & `PEMS04`.
* **Công thức điều kiện tắc nghẽn tự hiệu chuẩn (`src/bottlenecks.py` — thuần `Train 60%` khi mô hình hóa):**
  * Kế thừa **FHWA 23 CFR 490.705** (`< 60%` FFS), **Chen et al. (2004)**, **Choe et al. (2002)**, **Cassidy & Bertini (1999)**, **Persaud & Hall (1989)** và **Kerner (2004)**: $v_{\text{ff}} = \text{median}(v \mid o < 0{,}05)$, $v_{\text{cong}} = 0{,}60\,v_{\text{ff}}$, $o_{\text{sat}}$ là mốc sớm nhất trên nhánh đi lên đạt $90\%\,Q_{\max}$.
  * **Điều kiện tắc thực:** $C_i(t) = \mathbb{I}[v_i(t) < v_{\text{cong}} \land o_i(t) \ge o_{\text{sat}}]$ (không bao giờ dùng làm biến đầu vào).
* **Bộ `14` tín hiệu cục bộ thống nhất (`H = 12` = `60 phút`):** `3` biến cảm biến thô (`Flow, Occ, Speed`) + `4` nhóm tín hiệu nhân quả: Dao động khử dốc (`occ_rstd, spd_rstd, flow_rstd`), Liên kết đa biến CSD (`occ_spd_corr, flow_occ_decouple`), Độ dốc có dấu (`occ_slope, spd_slope`) và Chu kỳ thời gian đồng pha (`tod_sin, tod_cos, dow_sin, dow_cos`).
* **Cảnh báo sớm nhị phân ngay tại thời điểm $t$:** Từ dự báo đa bước $(\hat{v}, \hat{o})$ trong cửa sổ $W \in \{15, 30, 60\}$ phút sắp tới, bật cờ **`1` (Cảnh báo)** ngay tại thời điểm $t$ nếu có ít nhất một bước thỏa điều kiện $C_i$, ngược lại là **`0` (Bình thường)**.

---

## 4. Cấu trúc Thư mục & Môi trường

```text
gat-traffic-warning/
├── datasets/              # Dữ liệu thô (data/) và dữ liệu sạch (cleaned/) — không đẩy lên Git
├── docs/                  # Kế hoạch (plan.md), tổng quan văn học (literature_review.md), báo cáo notebook & report.md
├── notebooks/             # 5 Notebook thực nghiệm (01–05)
├── outputs/               # Biểu đồ 300 DPI (figures/), bảng kết quả (.csv), đồ thị (.gexf); checkpoint (models/) lưu cục bộ
├── reports/               # Bài báo IEEE LaTeX (paper/), bộ slide Beamer (slides/) và 5 hình tiếng Anh (figures/)
└── src/                   # Mã nguồn tái sử dụng (cleaning.py, bottlenecks.py, data.py, models.py, train.py, explain.py, plots_nb03–05.py)
```

* **Môi trường khuyến nghị:** Python `3.12` (`.venv`), **PyTorch** (`torch 2.15.0+cpu`), `NumPy`, `Pandas`, `SciPy`, `Scikit-learn`, `NetworkX`, `Matplotlib`, `Seaborn`, cố định `SEED = 42`.
* **Quy chuẩn vận hành dự án:** Xem chi tiết tại [`docs/rules.md`](./docs/rules.md) và [`docs/notebook-template.md`](./docs/notebook-template.md).
