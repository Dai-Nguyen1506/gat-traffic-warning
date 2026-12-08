# Báo cáo Bước 04: Mô hình hóa Cảnh báo sớm Mật độ cao (`RQ2 — PEMS08`)

* **Tệp nguồn:** [`04_Early_Warning_Modeling.ipynb`](../notebooks/04_Early_Warning_Modeling.ipynb) · Mô-đun tái sử dụng: [`src/data.py`](../src/data.py), [`src/models.py`](../src/models.py), [`src/train.py`](../src/train.py).
* **Dữ liệu đầu ra đã lưu:** [`nb04_pems08_benchmark.csv`](../outputs/nb04_pems08_benchmark.csv), [`nb04_pems08_errors.csv`](../outputs/nb04_pems08_errors.csv), 5 tệp trọng số lưu đệm tại `outputs/models/pems08_*.pt` và `*.joblib` (`FORCE_RETRAIN = False`), cùng 3 biểu đồ chuẩn tại `outputs/figures/nb04_*.png` (`nb04_benchmark_tradeoff.png`, `nb04_forecast_accuracy.png`, `nb04_early_warning_onset.png`).
* **Mục tiêu (`RQ2`):** Đánh giá định lượng hiệu quả cảnh báo sớm mật độ cao nhị phân trên tập `Test (20%)` của `PEMS08` (`3.548` cửa sổ) giữa ma trận đối chứng tách đơn biến **6 mô hình quy nạp**, sử dụng cùng đầu vào gọn `Base (7)` và áp thẳng cặp ngưỡng tự hiệu chuẩn $(v_{\mathrm{hd}} = 40,26\text{ mph},\, o_{\mathrm{sat}} = 0,1425)$ từ `NB03`.

---

## 1. Thiết lập Ma trận 6 Mô hình Quy nạp & Bộ Chỉ số Chuẩn ITS

* **Đầu vào `Base (7)`:** `[Flow, Occupancy, Speed, tod_sin, tod_cos, dow_sin, dow_cos]` trên cửa sổ lịch sử `12` bước (`60 phút`), chuẩn hóa z-score khóa chặt trên `Train (60%)` (`10.691` mẫu). Tỷ lệ nhãn dương trên tập `Test` lần lượt là `2,44%` (`15p`), `2,82%` (`30p`) và `3,45%` (`60p`).
* **Hàm mất mát đề xuất:** *Asymmetric Pinball Loss* (**Koenker & Bassett, 1978**) với $q_{\mathrm{Flow}} = 0,50$, $q_{\mathrm{Occ}} = 0,90$ (cận trên rủi ro tích tụ mật độ) và $q_{\mathrm{Speed}} = 0,10$ (cận dưới rủi ro sụp giảm vận tốc), sau đó áp trực tiếp ngưỡng $(v_{\mathrm{hd}}, o_{\mathrm{sat}})$ không dịch hậu kỳ.
* **Ma trận đối chứng tách đơn biến 6 mô hình (100% quy nạp, hỗ trợ chuyển giao *Zero-Shot*):**
  1. `Persistence`: mốc quán tính (`Episode DR = 0,0%`).
  2. `GRU-Only (Pinball)`: mạng `GRU` 1 tầng dùng chung (`d_model = 48`, `12.420` tham số, không dùng đồ thị) + `Pinball P10/P90`.
  3. `BiDiff-GRU (L1)`: giữ nguyên bộ mã hóa `GRU` trên, thêm 2 tầng khuếch tán hai chiều tách biệt luồng tới $\mathbf{P}_f$ và dồn ứ hạ nguồn $\mathbf{P}_b$ (**Li et al., ICLR 2018**; `26.532` tham số), huấn luyện bằng `L1` trung vị.
  4. `BiDiff-GRU (Pinball)`: kiến trúc `BiDiff-GRU` giống hệt trên nhưng đổi sang `Asymmetric Pinball P10/P90`.
  5. `GBDT-2Way (L1)`: chuẩn công nghiệp ITS `HistGradientBoostingRegressor` (`loss='absolute_error'`, 24 cây trên `12` chân trời $\times$ `[Occ, Speed]`) dùng `37` đặc trưng bảng không–thời gian hai chiều ($\mathbf{P}_f, \mathbf{P}_b$).
  6. `GBDT-2Way (Pinball)`: kiến trúc `GBDT-2Way` giống hệt trên nhưng dùng `loss='quantile'` (`Occ q=0,90`, `Speed q=0,10`).
* **Cơ chế lưu đệm & tái lập:** Cố định `SEED = 42` (`epochs = 15, patience = 4, batch_size = 256, lr = 5e-3, weight_decay = 1e-4`); bật `FORCE_RETRAIN = False` để tái sử dụng trọng số đã huấn luyện trên đĩa khi chạy lại notebook.

---

## 2. Kết quả Đối chứng 6 Mô hình trên `PEMS08 Test`

| Mô hình | Chân trời | `All Acc%` | `All F1` | `Episode DR%` | `FAR%` | `Lead-Time` (`p`) | `MAE Speed` (`mph`) | `MAE Occ` (`%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Persistence`** | `15p / 30p / 60p` | 99,41 / 99,07 / 98,47 | 0,8709 / 0,8126 / 0,7257 | **0,00 / 0,00 / 0,00** | 0,00 / 0,00 / 0,00 | 0,00 / 0,00 / 0,00 | — | — |
| **`GRU-Only (Pinball)`** | `15p` | 98,89 | 0,8049 | 87,08 | 0,83 | 11,06 | 1,72 | 1,073 |
| **`GRU-Only (Pinball)`** | `30p` | 98,57 | 0,7750 | 90,13 | 0,99 | 18,06 | 2,04 | 1,176 |
| **`GRU-Only (Pinball)`** | `60p` | 97,97 | 0,7286 | 92,36 | 1,25 | 33,02 | 2,46 | 1,342 |
| **`BiDiff-GRU (L1)`** | `15p` | 99,37 | 0,8619 | 15,28 | 0,05 | 10,41 | **0,96** | **0,582** |
| **`BiDiff-GRU (L1)`** | `30p` | 99,05 | 0,8086 | 19,16 | 0,05 | 16,17 | **1,15** | **0,640** |
| **`BiDiff-GRU (L1)`** | `60p` | 98,47 | 0,7258 | 19,93 | 0,04 | 23,71 | **1,39** | **0,721** |
| **`BiDiff-GRU (Pinball)`** | **`15p`** | 98,95 | 0,8127 | 86,21 | 0,78 | **11,43** | 1,74 | 1,028 |
| **`BiDiff-GRU (Pinball)`** | **`30p`** | 98,61 | 0,7824 | 88,39 | 0,98 | **20,74** | 2,05 | 1,118 |
| **`BiDiff-GRU (Pinball)`** | **`60p`** | 98,08 | 0,7459 | 90,53 | 1,22 | **38,16** | 2,45 | 1,254 |
| **`GBDT-2Way (L1)`** | `15p` | 99,37 | 0,8649 | 19,63 | 0,07 | 9,43 | 0,98 | 0,602 |
| **`GBDT-2Way (L1)`** | `30p` | 99,06 | 0,8132 | 24,24 | 0,06 | 14,67 | 1,18 | 0,665 |
| **`GBDT-2Way (L1)`** | `60p` | 98,48 | 0,7312 | 25,91 | 0,05 | 20,32 | 1,43 | 0,760 |
| **`GBDT-2Way (Pinball)`** | **`15p`** | 99,00 | **0,8195** | **87,08** | **0,71** | 10,66 | 1,69 | 1,061 |
| **`GBDT-2Way (Pinball)`** | **`30p`** | 98,72 | **0,7916** | **90,42** | **0,80** | 17,05 | 2,00 | 1,149 |
| **`GBDT-2Way (Pinball)`** | **`60p`** | 98,21 | **0,7464** | **92,36** | **0,90** | 28,39 | 2,40 | 1,294 |

> **Nhận xét (So sánh 6 mô hình trên `PEMS08 Test`):**
>
> * **Hiệu lực phổ quát của `Asymmetric Pinball P10/P90`:** Trên cả hai họ kiến trúc khác nhau, chuyển từ `L1` sang `Pinball` nâng `Episode DR%` tăng vượt trội hơn `66–70` điểm phần trăm (`BiDiff-GRU`: `15,28/19,16/19,93%` $\rightarrow$ `86,21/88,39/90,53%`; `GBDT-2Way`: `19,63/24,24/25,91%` $\rightarrow$ `87,08/90,42/92,36%`).
>
> * **Đóng góp tách đơn biến của khuếch tán đồ thị hai chiều (`GRU-Only` $\rightarrow$ `BiDiff-GRU`):** Thêm hai tầng khuếch tán $\mathbf{P}_f, \mathbf{P}_b$ kéo dài `Mean Lead-Time` thêm `+2,68 phút` ở chân trời `30 phút` (`18,06` $\rightarrow$ `20,74 phút`) và `+5,14 phút` ở chân trời `60 phút` (`33,02` $\rightarrow$ `38,16 phút`), đồng thời giảm `FAR%` và tăng `All F1` trên cả ba chân trời.
>
> * **Ưu thế bổ trợ giữa hai ứng viên dẫn đầu:** `GBDT-2Way (Pinball)` đạt `Episode DR%` cao nhất (`87,08 / 90,42 / 92,36%`), `FAR%` thấp nhất nhóm `Pinball` (`0,71 / 0,80 / 0,90%`) và `All F1` cao nhất nhóm `Pinball` (`0,8195 / 0,7916 / 0,7464`); trong khi `BiDiff-GRU (Pinball)` dẫn đầu về thời gian cảnh báo trước `Mean Lead-Time` (`11,43 / 20,74 / 38,16 phút`).

Biểu đồ đối chứng xu hướng đa chân trời, đường biên Pareto (`30p`) và chất lượng dự báo vật lý + `All F1`: [`nb04_benchmark_tradeoff.png`](../outputs/figures/nb04_benchmark_tradeoff.png) · [`nb04_forecast_accuracy.png`](../outputs/figures/nb04_forecast_accuracy.png) · [`nb04_early_warning_onset.png`](../outputs/figures/nb04_early_warning_onset.png) (`N100`: `BiDiff-GRU` báo sớm `60p`, `GBDT-2Way / GRU-Only` báo sớm `30p`, `L1` bỏ sót).

---

## 3. Quỹ đạo Vật lý & Phân tích Lỗi (`Error Analysis` — Chân trời `30 phút`)

| Mô hình | Nhóm kết quả | Số lượng | Tỷ lệ (`%`) | Thời lượng TB (`phút`) | Tỷ lệ giờ cao điểm (`%`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`BiDiff-GRU (L1)`** | Phát hiện (`Detected`) | 132 | 19,16% | 66,89 | 78,79% |
| **`BiDiff-GRU (L1)`** | Bỏ sót (`Missed FN`) | 557 | 80,84% | 65,66 | 63,02% |
| **`BiDiff-GRU (L1)`** | Báo nhầm (`FP`) | 278 | 0,05% | — | 70,14% |
| **`GRU-Only (Pinball)`** | Phát hiện (`Detected`) | 621 | 90,13% | 68,33 | 68,44% |
| **`GRU-Only (Pinball)`** | Bỏ sót (`Missed FN`) | 68 | 9,87% | 43,68 | 44,12% |
| **`GRU-Only (Pinball)`** | Báo nhầm (`FP`) | 5.773 | 0,99% | — | 69,24% |
| **`BiDiff-GRU (Pinball)`** | Phát hiện (`Detected`) | 609 | 88,39% | 69,62 | 68,64% |
| **`BiDiff-GRU (Pinball)`** | Bỏ sót (`Missed FN`) | 80 | 11,61% | **37,56** | **46,25%** |
| **`BiDiff-GRU (Pinball)`** | Báo nhầm (`FP`) | 5.746 | 0,98% | — | 64,83% |
| **`GBDT-2Way (L1)`** | Phát hiện (`Detected`) | 167 | 24,24% | 58,38 | 76,65% |
| **`GBDT-2Way (L1)`** | Bỏ sót (`Missed FN`) | 522 | 75,76% | 68,30 | 62,64% |
| **`GBDT-2Way (L1)`** | Báo nhầm (`FP`) | 356 | 0,06% | — | 75,56% |
| **`GBDT-2Way (Pinball)`** | Phát hiện (`Detected`) | **623** | **90,42%** | 68,15 | 69,02% |
| **`GBDT-2Way (Pinball)`** | Bỏ sót (`Missed FN`) | **66** | **9,58%** | **44,62** | **37,88%** |
| **`GBDT-2Way (Pinball)`** | Báo nhầm (`FP`) | 4.672 | 0,80% | — | 71,30% |

> **Nhận xét (Cơ chế lỗi còn sót lại):**
>
> * `80` đợt bị `BiDiff-GRU (Pinball)` bỏ sót và `66` đợt bị `GBDT-2Way (Pinball)` bỏ sót ở chân trời `30 phút` đều có thời lượng trung bình ngắn hơn rõ rệt (`37,56–44,62 phút` so với `68,15–69,62 phút` ở nhóm phát hiện được) và chủ yếu xảy ra ngoài giờ cao điểm (`Peak-Hour Share` chỉ còn `46,25%` và `37,88%`), gợi ý đây thường là các sự cố đột ngột thiếu tiền triệu chu kỳ.
>
> * Ngược lại, báo động nhầm (`0,80%–0,98%`) tập trung trong giờ cao điểm (`64,83%–71,30%`) khi dòng xe tiệm cận sát ngưỡng bão hòa nhưng chưa vỡ dòng bền vững.

*(Chi tiết bảng tóm tắt các ca `Missed FN` và `False Alarm FP` được lưu tại [`nb04_pems08_errors.csv`](../outputs/nb04_pems08_errors.csv).)*

* **Câu hỏi chuyển tiếp sang Bước 05:** Công thức ngưỡng `RQ1` và 5 bộ trọng số quy nạp đã huấn luyện trên `PEMS08` (`170` trạm) hoạt động ra sao khi chuyển giao *Zero-Shot* (`0` epoch) và huấn luyện cục bộ trên mạng lưới độc lập `PEMS04` (`307` trạm)?
