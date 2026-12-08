# Asymmetric Quantile Spatio-Temporal Graph Forecasting with Self-Calibrated Thresholding for Freeway High-Density Early Warning

**Dự báo Đồ thị Không gian–Thời gian Phân vị Bất đối xứng với Ngưỡng Tự hiệu chuẩn cho Bài toán Cảnh báo sớm Mật độ cao Cao tốc**

Dự án nghiên cứu cuối kỳ môn *Data Visualization & Analytics* (bài báo chuẩn IEEE 5 trang, bộ slide Beamer 20 trang) trên hai mạng lưới cảm biến cao tốc Caltrans PeMS (`PEMS08` làm tập nghiên cứu chính và `PEMS04` giữ độc lập hoàn toàn cho bước kiểm chứng xuyên thành phố và chuyển giao *Zero-Shot* ở `NB05`). Chi tiết kế hoạch xem tại [`docs/plan.md`](./docs/plan.md) và tổng quan tài liệu tham khảo chuẩn IEEE tại [`docs/literature_review.md`](./docs/literature_review.md).

---

## 1. Vấn đề Cốt lõi & 2 Câu hỏi Nghiên cứu

Giám sát giao thông cao tốc hiện nay vẫn mang tính thụ động (chỉ phát hiện khi vận tốc đã sụp đổ). Trong học máy dự báo, các mô hình hồi quy điểm đối xứng (`L1`/`L2`) bị kéo mượt về trung vị nên bỏ sót phần lớn các đợt tắc mới khi áp ngưỡng, còn các mô hình phân loại nhị phân trực tiếp lại đánh mất quỹ đạo vật lý $(\hat{v}, \hat{o})$ và bị khóa cứng vào tỷ lệ lớp của thành phố huấn luyện nên khó chuyển giao sang mạng lưới khác. Dự án giải quyết hai câu hỏi nghiên cứu:

* **RQ1:** *Làm thế nào để xây dựng công thức tự hiệu chuẩn xác định trạng thái giao thông mật độ cao bền vững, có khả năng thích nghi giữa các mạng lưới cao tốc độc lập?*
* **RQ2:** *Dự báo phân vị bất đối xứng trên đồ thị hai chiều kết hợp áp ngưỡng tự hiệu chuẩn có cải thiện cảnh báo sớm mật độ cao và chuyển giao xuyên thành phố không?*

---

## 2. Lộ trình 5 Notebook & Báo cáo

| Bước | Notebook (`notebooks/`) | Báo cáo (`docs/`) | Mục tiêu chính |
| :---: | :--- | :--- | :--- |
| **01** | [`01_Overview.ipynb`](./notebooks/01_Overview.ipynb) | [`01_Overview_Report.md`](./docs/01_Overview_Report.md) | Kiểm toán 4 tập PeMS; chọn `PEMS08` (chính) và `PEMS04` (kiểm chứng độc lập). |
| **02** | [`02_Data_Cleaning_and_Interpolation.ipynb`](./notebooks/02_Data_Cleaning_and_Interpolation.ipynb) | [`02_Data_Cleaning_Report.md`](./docs/02_Data_Cleaning_Report.md) | Chẩn đoán 4 chỉ số $S_1 \dots S_4$ & hồi quy cặp lân cận thuần **Chen et al. (2003)** (`0` lỗi tồn đọng). |
| **03** | [`03_EDA_and_Bottleneck_Analysis.ipynb`](./notebooks/03_EDA_and_Bottleneck_Analysis.ipynb) | [`03_EDA_and_Bottleneck_Report.md`](./docs/03_EDA_and_Bottleneck_Report.md) | **RQ1 (`PEMS08`):** EDA 3 biến & chu kỳ `STID`, loại `Flow` do *Capacity Drop*, công thức tự hiệu chuẩn $(v_{\mathrm{hd}}, o_{\mathrm{sat}})$, tự tính độ bền $D_{\min}$, *Sensitivity Analysis* & Graph EDA. |
| **04** | [`04_Early_Warning_Modeling.ipynb`](./notebooks/04_Early_Warning_Modeling.ipynb) | [`04_Modeling_Report.md`](./docs/04_Modeling_Report.md) | **RQ2 (`PyTorch` & `Scikit-learn`, `PEMS08`):** Đầu vào `Base (7)`, hàm mất mát `Asymmetric Pinball Loss (P10/P90)`, ma trận tách đơn biến 6 mô hình quy nạp (`Persistence`, `GRU-Only`, `BiDiff-GRU L1/Pinball`, `GBDT-2Way L1/Pinball`) có lưu đệm checkpoint, đánh giá chuẩn ITS (`15 / 30 / 60p`) & trực quan quỹ đạo khởi phát tắc nghẽn. |
| **05** | [`05_Cross_Map_Validation_PEMS04.ipynb`](./notebooks/05_Cross_Map_Validation_PEMS04.ipynb) | [`05_Cross_Map_Validation_Report.md`](./docs/05_Cross_Map_Validation_Report.md) | **Kiểm chứng (`PEMS04`) & Tổng kết:** Tự hiệu chuẩn ngưỡng & $D_{\min}$ thuần `Train`, đánh giá *Zero-Shot* (`PEMS08` $\rightarrow$ `PEMS04`) & huấn luyện cục bộ 6 mô hình, trực quan quỹ đạo dự báo & cảnh báo sớm, và Tổng kết toàn dự án. |

---

## 3. Cấu trúc Thư mục & Môi trường

```text
gat-traffic-warning/
├── datasets/              # Dữ liệu thô (data/) và dữ liệu sạch (cleaned/) — không đẩy lên Git
├── docs/                  # Kế hoạch (plan.md), tổng quan văn học (literature_review.md), báo cáo notebook & report.md
├── notebooks/             # 5 Notebook thực nghiệm (01–05)
├── outputs/               # Biểu đồ 300 DPI (figures/), bảng kết quả (.csv); checkpoint (models/) lưu cục bộ
├── reports/               # Bài báo IEEE LaTeX (paper/), bộ slide Beamer (slides/) và 6 hình tiếng Anh (figures/)
└── src/                   # Mã nguồn tái sử dụng (cleaning.py, bottlenecks.py, data.py, models.py, train.py, plots_nb03–05.py)
```

* **Môi trường khuyến nghị:** Python `3.12` (`.venv`), **PyTorch**, `NumPy`, `Pandas`, `SciPy`, `Scikit-learn`, `NetworkX`, `Matplotlib`, `Seaborn`, cố định `SEED = 42`.
* **Quy chuẩn vận hành dự án:** Xem chi tiết tại [`docs/rules.md`](./docs/rules.md) và [`docs/notebook-template.md`](./docs/notebook-template.md).
