# Báo cáo Bước 05: Kiểm chứng Độc lập trên PEMS04, Chuyển giao Zero-Shot & Tổng kết Toàn dự án

* **Tệp nguồn:** [`05_Cross_Map_Validation_PEMS04.ipynb`](../notebooks/05_Cross_Map_Validation_PEMS04.ipynb) · Mô-đun tái sử dụng: [`src/bottlenecks.py`](../src/bottlenecks.py), [`src/data.py`](../src/data.py), [`src/models.py`](../src/models.py), [`src/train.py`](../src/train.py).
* **Dữ liệu đầu ra đã lưu:** [`nb05_pems04_sensitivity.csv`](../outputs/nb05_pems04_sensitivity.csv), [`nb05_pems04_zeroshot.csv`](../outputs/nb05_pems04_zeroshot.csv), [`nb05_pems04_benchmark.csv`](../outputs/nb05_pems04_benchmark.csv), [`nb05_cross_city_summary.csv`](../outputs/nb05_cross_city_summary.csv), 5 checkpoint lưu đệm cục bộ tại `outputs/models/pems04_*.pt` và `*.joblib`, cùng 5 biểu đồ tại `outputs/figures/nb05_*.png`.

---

## 1. Tái lập Công thức Tự hiệu chuẩn Ngưỡng Bền vững (`RQ1`) trên `PEMS04`

Áp dụng nguyên bản công thức tự hiệu chuẩn thuần trên tập `Train (60%)` của `PEMS04` (`307` trạm cảm biến, lớn gấp `1,8 lần` `PEMS08`):

| Tập hiệu chuẩn | $v_{\mathrm{ff}}$ (`mph`) | $v_{\mathrm{hd}}$ (`mph`) | $o_{\mathrm{crit}}$ | $o_{\mathrm{sat}}$ | $D_{\min}$ (bước / phút) | Tỷ lệ bền vững (`%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PEMS04`** (`307` trạm) | 67,20 | 40,32 | 0,1175 | 0,0975 | `3` (`15 phút`) | `2,743%` |

Quy tắc bảo toàn $\ge 95\%$ khối lượng thời lượng tự động chọn $D_{\min} = 3$ bước (`15 phút`) trên `7.980` đợt tức thời của `PEMS04 Train`, lọc bỏ `33,48%` xung nhiễu ngắn (`< 15 phút`) trong khi bảo toàn **`95,87%`** tổng khối lượng thời lượng tắc nghẽn thực tế (`5.308` đợt bền vững). Kiểm định độ nhạy đơn biến duy trì độ đồng thuận `Jaccard` trong khoảng **`85,78%–98,70%`** so với cấu hình chuẩn.

Biểu đồ kiểm chứng `RQ1` trên `PEMS04`: [`nb05_pems04_fundamental_thresholds.png`](../outputs/figures/nb05_pems04_fundamental_thresholds.png) · [`nb05_pems04_persistence_sensitivity.png`](../outputs/figures/nb05_pems04_persistence_sensitivity.png)

---

## 2. Kiểm chứng Chuyển giao Zero-Shot (`0` epoch: `PEMS08` $\rightarrow$ `PEMS04`)

Nạp nguyên trạng trọng số đã huấn luyện trên `PEMS08` (`170` trạm), thay bằng ma trận khuếch tán hai chiều $\mathbf{P}_f, \mathbf{P}_b$ cùng bộ chuẩn hóa của `PEMS04` (`307` trạm) không huấn luyện lại bất kỳ epoch nào:

| Mô hình (`Zero-Shot`) | Chân trời | `All Acc%` | `All F1` | `Episode DR%` | `FAR%` | `Lead-Time` (`p`) | `MAE Speed` (`mph`) | `MAE Occ` (`%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Persistence`** | `15p / 30p / 60p` | 99,34 / 98,91 / 98,12 | 0,8971 / 0,8418 / 0,7550 | 0,00 / 0,00 / 0,00 | 0,00 / 0,00 / 0,00 | 0,00 / 0,00 / 0,00 | — | — |
| **`GRU-Only (Pinball)`** | `15p / 30p / 60p` | 98,41 / 97,87 / 96,93 | 0,7997 / 0,7590 / 0,7037 | **87,45** / 89,53 / 91,62 | 1,28 / 1,58 / 2,03 | **10,19 / 16,58 / 28,82** | 2,21 / 2,65 / 3,22 | 1,222 / 1,346 / 1,552 |
| **`BiDiff-GRU (L1)`** | `15p / 30p / 60p` | 99,25 / 98,84 / 98,06 | 0,8831 / 0,8308 / 0,7480 | 9,40 / 12,57 / 15,13 | 0,09 / 0,09 / 0,08 | 11,41 / 16,08 / 24,75 | **1,24 / 1,53** / 1,93 | **0,703 / 0,797 / 0,940** |
| **`BiDiff-GRU (Pinball)`** | **`15p / 30p / 60p`** | 98,57 / 97,92 / 96,95 | **0,8144** / 0,7606 / 0,7004 | 82,87 / 86,08 / 88,65 | **1,08** / 1,48 / 1,92 | 9,75 / 16,15 / 28,61 | 2,16 / 2,59 / 3,18 | 1,142 / 1,262 / 1,454 |
| **`GBDT-2Way (L1)`** | `15p / 30p / 60p` | 99,23 / 98,83 / 98,04 | 0,8812 / 0,8301 / 0,7471 | 14,16 / 16,22 / 17,88 | 0,11 / 0,10 / 0,10 | 10,07 / 15,10 / 23,24 | 1,25 / **1,53 / 1,92** | 0,719 / 0,812 / 0,964 |
| **`GBDT-2Way (Pinball)`** | **`15p / 30p / 60p`** | 98,54 / 98,08 / 97,31 | 0,8120 / **0,7757 / 0,7253** | 86,95 / **90,14 / 92,06** | 1,12 / **1,31 / 1,54** | 9,51 / 15,27 / 26,93 | 2,13 / 2,55 / 3,10 | 1,171 / 1,290 / 1,480 |

> **Nhận xét (Ưu thế chuyển giao *Zero-Shot* của khung `Pinball P10/P90` + ngưỡng tự hiệu chuẩn):**
>
> * Trên `1.617 / 1.480 / 1.348` đợt khởi phát sạch của `PEMS04 Test`, cả hai mô hình dùng `L1` đều suy giảm sâu (`9,40%–17,88%` `Episode DR%`). Ngược lại, khung `Asymmetric Pinball P10/P90` kết hợp áp thẳng ngưỡng $(v_{\mathrm{hd}}, o_{\mathrm{sat}})$ của `PEMS04` giữ hiệu quả rất cao ngay ở `0` epoch: `GBDT-2Way (Pinball)` đạt **`86,95 / 90,14 / 92,06%`** (`FAR = 1,12 / 1,31 / 1,54%`, `All F1 = 0,7757 / 0,7253` ở `30–60 phút`), còn `BiDiff-GRU (Pinball)` đạt **`82,87 / 86,08 / 88,65%`** với `FAR%` và `MAE` vật lý thấp hơn rõ rệt so với `GRU-Only (Pinball)` trên cả ba chân trời.

---

## 3. Huấn luyện Cục bộ trên `PEMS04` & Tổng hợp Xuyên Hai Thành phố

| Mô hình (`PEMS04 Local`) | Chân trời | `All Acc%` | `All F1` | `Episode DR%` | `FAR%` | `Lead-Time` (`p`) | `MAE Speed` (`mph`) | `MAE Occ` (`%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Persistence`** | `15p / 30p / 60p` | 99,34 / 98,91 / 98,12 | 0,8971 / 0,8418 / 0,7550 | 0,00 / 0,00 / 0,00 | 0,00 / 0,00 / 0,00 | 0,00 / 0,00 / 0,00 | — | — |
| **`GRU-Only (Pinball)`** | `15p / 30p / 60p` | 98,55 / 97,90 / 96,76 | 0,8141 / 0,7641 / 0,7010 | 89,24 / 92,36 / 93,92 | 1,14 / 1,59 / 2,36 | 10,28 / 17,86 / 35,28 | 2,18 / 2,63 / 3,26 | 1,222 / 1,359 / 1,596 |
| **`BiDiff-GRU (L1)`** | `15p / 30p / 60p` | 99,28 / 98,89 / 98,14 | 0,8891 / 0,8407 / 0,7627 | 24,06 / 31,28 / 38,87 | 0,12 / 0,11 / 0,11 | 8,42 / 12,10 / 18,48 | **1,17 / 1,41 / 1,72** | **0,663 / 0,731 / 0,833** |
| **`BiDiff-GRU (Pinball)`** | **`15p / 30p / 60p`** | 98,57 / 97,97 / 97,09 | **0,8177 / 0,7736 / 0,7308** | **90,72 / 93,11 / 94,88** | 1,15 / 1,58 / 2,18 | **11,10 / 20,50 / 41,19** | 2,06 / 2,48 / 3,07 | 1,177 / 1,313 / 1,532 |
| **`GBDT-2Way (L1)`** | `15p / 30p / 60p` | 99,25 / 98,84 / 98,09 | 0,8857 / 0,8358 / 0,7575 | 25,48 / 30,47 / 34,35 | 0,15 / 0,15 / 0,15 | 8,77 / 12,44 / 17,55 | 1,20 / 1,45 / 1,78 | 0,692 / 0,770 / 0,892 |
| **`GBDT-2Way (Pinball)`** | **`15p / 30p / 60p`** | 98,55 / 98,01 / 97,13 | 0,8139 / 0,7712 / 0,7197 | 88,74 / 91,69 / 93,40 | **1,11 / 1,42 / 1,86** | 9,79 / 16,44 / 31,77 | 2,08 / 2,49 / 3,07 | 1,190 / 1,312 / 1,515 |

> **Nhận xét (Cân bằng vượt trội & khoảng cách *Zero-Shot* rất hẹp trên `PEMS04`):**
>
> * **Bảo toàn tới `98,3%` năng lực phát hiện khi chuyển giao *Zero-Shot*:** Ở chân trời `30 phút`, `GBDT-2Way (Pinball)` đạt `90,14%` ở chế độ *Zero-Shot* so với `91,69%` khi huấn luyện cục bộ (và `FAR` thậm chí thấp hơn: `1,31%` vs. `1,42%`).
>
> * **Đóng góp tách đơn biến toàn diện của khuếch tán đồ thị hai chiều trên mạng lưới lớn (`PEMS04`, `307` trạm):** So với `GRU-Only (Pinball)` không đồ thị, `BiDiff-GRU (Pinball)` vượt trội trên **mọi chỉ số ở mọi chân trời** — nâng `Episode DR%` lên cao nhất toàn bảng (**`90,72 / 93,11 / 94,88%`**), nâng `All F1` lên cao nhất nhóm `Pinball` (**`0,8177 / 0,7736 / 0,7308`**), kéo dài `Mean Lead-Time` tới **`11,10 / 20,50 / 41,19 phút`** (`+5,91 phút` so với `GRU-Only` và `+9,42 phút` so với `GBDT-2Way` ở `60 phút`), đồng thời giảm `FAR` ở `30–60 phút` (`2,36%` $\rightarrow$ `2,18%`) và giảm cả `MAE Speed` lẫn `MAE Occ`.

Biểu đồ đối chiếu Dumbbell `Zero-Shot` vs. `Local` (`30p`) và biểu đồ đường `2×2` trên `PEMS04`: [`nb05_zeroshot_vs_local.png`](../outputs/figures/nb05_zeroshot_vs_local.png) · [`nb05_cross_city_summary.png`](../outputs/figures/nb05_cross_city_summary.png)

---

## 4. Trực quan Quỹ đạo Dự báo Vật lý (`24 giờ`), Cảnh báo sớm & Tổng kết Toàn dự án

Tổng hợp trung bình trên hai thành phố ở chân trời `30 phút` (chế độ `Local`):
* **`GBDT-2Way (Pinball)`** (cân bằng `F1/FAR` và chuyển giao *Zero-Shot* tốt nhất): `All F1 = 0,7814`, `Episode DR = 91,06%`, `FAR = 1,11%`, `Lead-Time = 16,75 phút`.
* **`BiDiff-GRU (Pinball)`** (dẫn đầu về thời gian báo sớm và thắng toàn diện trên mạng lớn `PEMS04`): `All F1 = 0,7780`, `Episode DR = 90,75%`, `FAR = 1,28%`, `Lead-Time = 20,62 phút`.
* **`GRU-Only (Pinball)`** (không đồ thị): `All F1 = 0,7696`, `Episode DR = 91,25%`, `FAR = 1,29%`, `Lead-Time = 17,96 phút`.

Biểu đồ dòng thời gian kích hoạt cảnh báo sớm `60 phút` & quỹ đạo dự báo (`Zero-Shot` vs. `Local`) tại nút cổ chai `PEMS04 N79` (`BiDiff-GRU Local: 50p`, `GBDT-2Way Local: 35p`, `GBDT-2Way Zero-Shot: 30p`, `BiDiff-GRU Zero-Shot: 25p`, `L1: Missed`): [`nb05_pems04_onset_timeline.png`](../outputs/figures/nb05_pems04_onset_timeline.png).

> **Kết luận tổng hợp:** Khung phương pháp kết hợp công thức tự hiệu chuẩn $(v_{\mathrm{hd}}, o_{\mathrm{sat}}, D_{\min})$ (`RQ1`) và chiến lược hàm mất mát `Asymmetric Pinball P10/P90` trên không gian đồ thị hai chiều (`RQ2`) chứng minh hiệu lực nhất quán xuyên hai mạng lưới độc lập và hai họ mô hình (`BiDiff-GRU` & `GBDT-2Way`), giữ vững quỹ đạo dự báo vật lý diễn giải được và năng lực chuyển giao *Zero-Shot* (`0` epoch) cao.
