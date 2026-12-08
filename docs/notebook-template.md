# Quy chuẩn Template cho Jupyter Notebook

Tài liệu này gợi ý cấu trúc gọn nhẹ, chuẩn mực cho các notebook và báo cáo trong dự án. Trước khi biên soạn hoặc chỉnh sửa notebook mới, **bắt buộc đọc và tuân thủ toàn bộ quy tắc tại [`rules.md`](./rules.md)**.

---

## 1. Quy ước đặt tên file & Quản lý thư mục

| Số thứ tự | Tệp Notebook (`notebooks/`) | Tệp Báo cáo (`docs/`) | Nội dung chính |
| :---: | :--- | :--- | :--- |
| **00** | `00_Notebook_Template.ipynb` | — | File mẫu chuẩn hóa cấu trúc dùng để nhân bản khi tạo notebook mới. |
| **01** | `01_Overview.ipynb` | [`01_Overview_Report.md`](./01_Overview_Report.md) | Tổng quan đề tài, kiểm toán 4 bộ dữ liệu gốc và chọn `PEMS08` (Primary) / `PEMS04` (Held-out Validation). |
| **02** | `02_Data_Cleaning_and_Interpolation.ipynb` | [`02_Data_Cleaning_Report.md`](./02_Data_Cleaning_Report.md) | Chẩn đoán lỗi cảm biến $S_1 \dots S_4$ và hồi quy cặp lân cận thuần **Chen et al. (2003)**. |
| **03** | `03_EDA_and_Bottleneck_Analysis.ipynb` | [`03_EDA_and_Bottleneck_Report.md`](./03_EDA_and_Bottleneck_Report.md) | **RQ1 (thuần `PEMS08`):** EDA 3 biến & chu kỳ `STID`, loại trừ `Flow` do *Capacity Drop*, công thức tự hiệu chuẩn $(v_{\mathrm{hd}}, o_{\mathrm{sat}})$, tự tính độ bền $D_{\min}$, *Sensitivity Analysis* & Graph EDA. |
| **04** | `04_Early_Warning_Modeling.ipynb` | [`04_Modeling_Report.md`](./04_Modeling_Report.md) | **RQ2 (`PyTorch` & `Scikit-learn`, `PEMS08`):** Đầu vào `Base (7)`, ma trận tách đơn biến 6 mô hình quy nạp (`Persistence`, `GRU-Only`, `BiDiff-GRU L1/Pinball`, `GBDT-2Way L1/Pinball`) với lưu đệm trọng số (`FORCE_RETRAIN = False`), đánh giá chuẩn ITS và *Error Analysis*. |
| **05** | `05_Cross_Map_Validation_PEMS04.ipynb` | [`05_Cross_Map_Validation_Report.md`](./05_Cross_Map_Validation_Report.md) | **Kiểm chứng đối xứng (`PEMS04`) & Tổng kết:** Tự hiệu chuẩn ngưỡng & $D_{\min}$ thuần `Train`, đánh giá *Zero-Shot* (`PEMS08` $\rightarrow$ `PEMS04`) và huấn luyện cục bộ 6 mô hình, trực quan quỹ đạo dự báo & cảnh báo sớm, và Tổng kết toàn dự án. |

### Quy ước thư mục lưu trữ
* **Dữ liệu không đẩy lên GitHub (nằm trong `.gitignore`):** Dữ liệu thô tại `datasets/data/` và dữ liệu đã làm sạch tại `datasets/cleaned/`.
* **Đầu ra phục vụ báo cáo & trực quan hóa:** Biểu đồ `300 DPI` lưu tại `outputs/figures/nbXX_*.png`; bảng kết quả lưu tại `outputs/*.csv`; checkpoint lưu đệm tại `outputs/models/`.

---

## 2. Cấu trúc chuẩn bên trong mỗi Notebook

Không tách riêng mục trực quan hóa — **biểu đồ và bảng số liệu được đặt xen kẽ tự nhiên ngay tại mục phân tích tương ứng** theo mạch hỏi – đáp liên tục:

1. **Phần mở đầu:**
   * `# [Số]. Tiêu đề Notebook`
   * Một khối tóm tắt 4 gạch đầu dòng (*Bối cảnh*, *Phạm vi dữ liệu*, *Mục tiêu*, *Đầu ra*) nêu duy nhất một lần nguyên tắc không rò rỉ dữ liệu.
2. **`## 1. Thiết lập bài toán / Nạp dữ liệu`:** Khai báo thư viện, đặt `SEED = 42`, `FORCE_RETRAIN = False` (nếu có huấn luyện), và nạp dữ liệu đầu vào.
3. **`## 2..N. Các mục phân tích chính`:** Chia theo chủ đề thực tế; mỗi mục mở bằng một câu hỏi mở (không tiết lộ trước kết quả/tên công thức), chạy tính toán/vẽ biểu đồ nhúng trực tiếp (`plt.show()`) và kết thúc bằng khối nhận xét thông thoáng:
   * Dòng tiêu đề `> **Nhận xét (...):**` đứng riêng 1 dòng, theo sau là **1 dòng `>` trống** trước khi vào các gạch đầu dòng.
   * Chốt khối nhận xét bằng `> **Câu hỏi nghi vấn tiếp theo:**` dẫn mượt sang mục kế tiếp.
4. **`## Tổng kết & Bước tiếp theo`:** Tóm lược định lượng toàn bộ các tham số/mô hình đã chốt, tệp đầu ra đã bàn giao và dòng liên kết `**Tiếp theo:** [...]`.

---

## 3. Lưu ý kỹ thuật bắt buộc
* Cố định `SEED = 42` và chạy trong môi trường `.venv` (`Python 3.12`, `PyTorch`, `Scikit-learn`).
* **Hiển thị bảng `DataFrame` bằng `display(df)`** và nhúng hình bằng `plt.show()` trước `plt.close(fig)`.
* Mọi con số ghi trong Markdown và báo cáo `.md` bắt buộc phải khớp `100%` với `stdout` sau lần chạy cuối cùng (chi tiết xem [`rules.md`](./rules.md)).
