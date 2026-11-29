# Báo cáo Bước 04: Dự báo Đa biến & Cảnh báo sớm Tắc nghẽn Mật độ cao trên `PEMS08` (`RQ2`)

* **Câu hỏi Nghiên cứu (`RQ2`, `v8`):** *Việc tích hợp các tín hiệu tiền tắc nghẽn này có giúp mô hình cảnh báo sớm trạng thái tắc nghẽn mật độ cao tốt hơn trên các mạng lưới cao tốc độc lập hay không?*
* **Tệp nguồn:** [`04_Modeling_and_Feature_Contribution.ipynb`](../notebooks/04_Modeling_and_Feature_Contribution.ipynb) · Mã nguồn `PyTorch`: [`src/data.py`](../src/data.py), [`src/models.py`](../src/models.py), [`src/train.py`](../src/train.py), [`src/explain.py`](../src/explain.py), [`src/plots_nb04.py`](../src/plots_nb04.py).
* **Dữ liệu đầu vào:** `datasets/cleaned/PEMS08_clean.npz` (`17.856 × 170 × 3`, `62` ngày, `0` lỗi tồn đọng) cùng đồ thị có hướng 2 chiều `718` cạnh (`170 Self + 277 In thượng nguồn + 271 Out hạ nguồn`). Tập `PEMS04` giữ độc lập hoàn toàn cho Bước 05 (`NB05`).
* **Tệp đầu ra bàn giao:** `6` checkpoint PyTorch (`outputs/models/stgatv2_pems08_*.pt`), `4` bảng định lượng ([`nb04_ablation_summary.csv`](../outputs/nb04_ablation_summary.csv), [`nb04_horizon_results.csv`](../outputs/nb04_horizon_results.csv), [`nb04_window_warning.csv`](../outputs/nb04_window_warning.csv), [`nb04_permutation_importance.csv`](../outputs/nb04_permutation_importance.csv)) và `4` biểu đồ `300 DPI` tại `outputs/figures/nb04_*.png`.

---

## 1. Thiết lập Chống rò rỉ `60 / 20 / 20` và Ngưỡng Hiệu chuẩn Thuần `Train`

Áp dụng chuẩn chia thời gian **`60 / 20 / 20`** và cửa sổ **`12 → 12` bước** (`60p` quá khứ → `60p` tương lai — **LibCity, 2021**; **BasicTS, 2025**), toàn bộ `StandardScaler`, tập **`43 / 170` trạm điểm nghẽn** (`tần suất tắc >= 1%`, Top 5: `[22, 13, 14, 4, 9]`), và **ngưỡng điều kiện tắc nghẽn** đều được hiệu chuẩn **duy nhất trên tập `Train (60%)`** trước khi áp lên `Validation` và `Test`:

* **Ngưỡng tắc nghẽn thuần `Train (60%)`:** $v_{\text{ff}} = 67{,}10\text{ mph}$, $v_{\text{cong}} = \mathbf{40{,}26\text{ mph}}$ (trùng khớp tuyệt đối với `NB03`), và $o_{\text{sat}} = \mathbf{0{,}1375}$ (nằm gọn trong dải `11%–15%` của **Choe et al., 2002 / HCM**).
* **Cách ly biên nhân quả:** Dịch vào `22` bước (`2H − 2`) tại đầu mỗi phân đoạn để `7` chỉ báo tiền tắc nghẽn nhân quả không bao giờ chạm dữ liệu phân đoạn trước.

| Phân đoạn (`60 / 20 / 20`) | Khoảng chỉ số thời gian | Số ngày (`~`) | Số mẫu cửa sổ (`12 → 12`) | Tỷ lệ Tắc thực (`%`, ngưỡng Train) |
| :--- | :---: | :---: | :---: | :---: |
| **`Train (60%)`** | `[0, 10712]` | 37,2 | 10.679 | 1,81% |
| **`Validation (20%)`** | `[10713, 14283]` | 12,4 | 3.537 | 1,97% |
| **`Test (20%)`** | `[14284, 17855]` | 12,4 | 3.538 | 2,24% |

---

## 2. Đối chứng `6` Cấu hình Tập Đặc trưng trên Kiến trúc Cố định `ST-GAT (LSTM → GATv2)`

Kế thừa khung **`ST-GAT`** (**Zhang et al., *IEEE Access* 2019** — đã chứng minh vượt `HA / ARIMA / VAR`, `FC-LSTM` cục bộ và `STGCN` tĩnh), kiến trúc duy nhất được đóng băng `100%` qua mọi cấu hình đầu vào: **`LSTM` (`hidden = 32`) nén chuỗi quá khứ `H = 12` bước trước → `2-layer Multi-Head GATv2` (`4` heads, phân loại cạnh `Self / In / Out` — Brody et al., *ICLR* 2022) → Đầu ra hồi quy phần dư `12` bước (`L1Loss / MAE`, `AdamW lr = 5e-3`, `20` epochs, `SEED = 42`)**:

| Cấu hình đầu vào | Số kênh | Tham số | `Val L1` | `Test Std-MAE` | `MAE Speed` (`mph`) | `RMSE Speed` | `MAE Occ` | `MAE Flow` (`xe/5p`) | `MAE Speed Điểm nghẽn` | So với `Raw` | So với `Base` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Raw (3)`** *(ST-GAT gốc)* | 3 | 11.524 | 0,1806 | 0,1771 | 1,469 | 3,432 | 0,00777 | 19,21 | 2,681 | `+0,00%` | `+6,56%` |
| **`Base (7)`** *(`+Nhóm 4 STID`)* | 7 | 12.036 | 0,1693 | 0,1662 | 1,397 | 3,327 | 0,00727 | 17,66 | 2,589 | `-6,15%` | `+0,00%` |
| **`Base + Nhóm 1 (10)`** *(Dao động)* | 10 | 12.420 | 0,1675 | 0,1652 | 1,393 | 3,298 | 0,00722 | 17,51 | 2,572 | `-6,72%` | `-0,60%` |
| **`Base + Nhóm 2 (9)`** *(Liên kết)* | 9 | 12.292 | 0,1682 | 0,1656 | 1,400 | 3,330 | 0,00723 | 17,48 | 2,591 | `-6,49%` | `-0,36%` |
| **`Base + Nhóm 3 (9)`** *(Độ dốc)* | 9 | 12.292 | 0,1685 | 0,1659 | 1,395 | 3,326 | 0,00726 | 17,63 | 2,589 | `-6,32%` | `-0,18%` |
| **`Full (14)`** *(Gộp cả 4 nhóm)* | **14** | 12.932 | **0,1647** | **0,1626** | **1,371** | **3,304** | **0,00712** | **17,20** | **2,550** | **`-8,19%`** | **`-2,17%`** |

* **Phát hiện chính:**
  1. **Nhóm 4 `STID` bứt phá trên mô hình phi tuyến:** Giải đáp trọn vẹn câu hỏi mở từ `NB03` — khi chuyển từ hồi quy tuyến tính sang `ST-GAT` phi tuyến, `Raw (3) → Base (7)` giảm mạnh `Std-MAE` **`-6,15%`** (`MAE Flow -8,07%`, `MAE Occ -6,44%`, `MAE Speed -4,90%`).
  2. **Thứ hạng độc lập của `3` nhóm tín hiệu trùng khớp `100%` với `NB03`:** **Nhóm 1 Dao động (`0,1652`) > Nhóm 2 Liên kết (`0,1656`) > Nhóm 3 Độ dốc (`0,1659`)** trên cả `Val L1` lẫn `Test Std-MAE`.
  3. **Hiệu ứng cộng hưởng khi gộp đủ `14` đặc trưng (`Full 14`):** Mức giảm `Std-MAE` của `Full (14)` so với `Base (7)` đạt **`-0,0036` (`-2,17%`)**, gần **gấp đôi** tổng mức giảm của `3` nhóm chạy lẻ cộng lại (`0,0010 + 0,0006 + 0,0003 = 0,0019`), và giảm **`-8,19%`** so với `Raw (3)`.
* **Biểu đồ minh họa:** [`nb04_feature_ablation_mae.png`](../outputs/figures/nb04_feature_ablation_mae.png)

---

## 3. Độ nhạy Tầm Dự báo (`15p / 30p / 60p`) & Cảnh báo sớm Nhị phân `Any-step` tại Thời điểm $t$

### 3.1. Chi tiết Tầng 1 (`MAE`) & Đánh dấu Đơn điểm theo từng mốc thời gian

| Tầm dự báo | Cấu hình | `Std-MAE` | `MAE Speed` (`mph`) | `MAE Occ` | `MAE Flow` (`xe/5p`) | `MAE Speed Điểm nghẽn` | `F1 Đơn điểm` | `Prec Đơn điểm` | `Rec Đơn điểm` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`15 phút`** | `Raw (3)` | 0,1467 | 1,173 | 0,00655 | 16,55 | 2,050 | 0,7835 | 0,8382 | 0,7356 |
| **`15 phút`** | `Base (7)` | 0,1428 | 1,152 | 0,00637 | 15,90 | 2,035 | 0,7835 | 0,8360 | 0,7373 |
| **`15 phút`** | **`Full (14)`** | **0,1409** | **1,141** | **0,00627** | **15,62** | **2,019** | 0,7786 | **0,8473** | 0,7202 |
| **`30 phút`** | `Raw (3)` | 0,1771 | 1,494 | 0,00771 | 18,83 | 2,723 | 0,6799 | 0,7688 | 0,6095 |
| **`30 phút`** | `Base (7)` | 0,1676 | 1,428 | 0,00728 | 17,55 | 2,648 | 0,6806 | 0,7857 | 0,6004 |
| **`30 phút`** | **`Full (14)`** | **0,1639** | **1,401** | **0,00714** | **17,02** | **2,613** | 0,6785 | **0,8038** | 0,5871 |
| **`60 phút`** | `Raw (3)` | 0,2255 | 1,911 | 0,00975 | 24,01 | 3,605 | 0,5280 | 0,6763 | 0,4331 |
| **`60 phút`** | `Base (7)` | 0,2035 | 1,775 | 0,00872 | 20,81 | 3,406 | 0,5381 | 0,7248 | 0,4279 |
| **`60 phút`** | **`Full (14)`** | **0,1980** | **1,729** | **0,00849** | **20,17** | **3,334** | **0,5511** | **0,7427** | **0,4381** |

### 3.2. Tầng 2 — Cảnh báo sớm Nhị phân `Any-step` ngay tại thời điểm $t$ (`0: Bình thường` / `1: Cảnh báo`)

Áp đối xứng quy tắc `Any-step` trên cửa sổ liên tục $h \in \{1 \dots W\}$ (`15 / 30 / 60 phút`, dùng đúng ngưỡng thuần `Train`: $v < 40{,}26\text{ mph} \land o \ge 0{,}1375$):

| Cấu hình (`PEMS08 Test`) | Cửa sổ **15 phút** (`Acc / F1 / Prec / Rec`) | Cửa sổ **30 phút** (`Acc / F1 / Prec / Rec`) | Cửa sổ **60 phút** (`Acc / F1 / Prec / Rec`) |
| :--- | :---: | :---: | :---: |
| **`Raw (3)`** | 99,22% / 0,8345 / 94,13% / 74,95% | 98,82% / 0,7711 / 95,25% / 64,78% | 98,13% / 0,6808 / 96,01% / 52,74% |
| **`Base (7)`** | 99,23% / 0,8377 / 93,69% / 75,75% | 98,84% / 0,7753 / 94,78% / 65,59% | 98,14% / 0,6860 / 95,63% / 53,48% |
| **`Base + Nhóm 1 (10)`** | 99,24% / 0,8381 / 94,09% / 75,56% | 98,84% / 0,7762 / 95,18% / 65,53% | 98,15% / 0,6864 / 95,85% / 53,47% |
| **`Base + Nhóm 2 (9)`** | **99,24% / 0,8392** / 93,43% / **76,17%** | **98,85% / 0,7781** / 94,64% / **66,06%** | **98,16% / 0,6890** / 95,53% / **53,89%** |
| **`Base + Nhóm 3 (9)`** | 99,24% / 0,8379 / 94,03% / 75,56% | 98,84% / 0,7757 / 95,14% / 65,47% | 98,15% / 0,6861 / 95,92% / 53,40% |
| **`Full (14)`** | 99,22% / 0,8343 / **94,26%** / 74,84% | 98,83% / 0,7725 / **95,33%** / 64,94% | 98,14% / 0,6835 / **96,09%** / 53,03% |

* **Nhận định hai tầng:** Ở Tầng 1, `Full (14)` dẫn đầu toàn diện (`60p`: `MAE Speed -9,52%`, `MAE Flow -15,99%` vs `Raw`). Ở Tầng 2 (`Any-step`), chất lượng cảnh báo nhị phân tại $t$ đạt **`F1 = 0,834–0,839` (`15p`), `0,773–0,778` (`30p`), `0,684–0,689` (`60p`)** và `Accuracy = 98,1%–99,2%`; trong đó **`Full (14)` giữ `Precision` cao nhất tuyệt đối trên cả 3 cửa sổ (`94,26% / 95,33% / 96,09%`)** (ít báo động giả nhất), còn `Base + Nhóm 2 (9)` đạt đỉnh `F1` cửa sổ do sự đánh đổi `Precision–Recall` tự nhiên của hàm hồi quy `L1Loss`.
* **Biểu đồ minh họa:** [`nb04_horizon_and_congestion_check.png`](../outputs/figures/nb04_horizon_and_congestion_check.png)

---

## 4. Kiểm chứng Ngược cho `RQ1`: Độ quan trọng Đặc trưng (`Test PFI`) & Chú ý Cạnh `GATv2`

### 4.1. Xếp hạng Đóng góp theo Nhóm và Từng Đặc trưng (`Test PFI`, `5` lần lặp trên `ST-GAT Full 14`)

| Nhóm đặc trưng | Số biến | `ΔStd-MAE` | `±SD` | `ΔMAE Speed` (`mph`) | `ΔMAE Occ` | `ΔMAE Flow` | Đặc trưng dẫn đầu nhóm (`ΔStd-MAE`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Raw (3 biến gốc)` *(Mốc neo)* | 3 | `+0,57183` | `0,00406` | `+2,8916` | `+0,02852` | `+92,13` | `Flow (+0,2446)`, `Occupancy (+0,2293)`, `Speed (+0,1477)` |
| **Nhóm 4 — `STID` (Chu kỳ thời gian)** | 4 | **`+0,06865`** | `0,00181` | `+0,2910` | `+0,00343` | `+12,31` | **`tod_cos (+0,0567)`**, **`tod_sin (+0,0342)`**, `dow_sin (+0,0055)` |
| **Nhóm 3 — Độ dốc có dấu** | 2 | **`+0,02478`** | `0,00068` | `+0,1200` | `+0,00111` | `+4,51` | **`occ_slope (+0,0222)`**, **`spd_slope (+0,0067)`** |
| **Nhóm 1 — Dao động khử dốc** | 3 | **`+0,00514`** | `0,00011` | `+0,0377` | `+0,00023` | `+0,65` | **`occ_rstd (+0,0042)`**, `flow_rstd (+0,0023)`, `spd_rstd (+0,0018)` |
| **Nhóm 2 — Liên kết đa biến** | 2 | **`+0,00423`** | `0,00007` | `+0,0321` | `+0,00019` | `+0,51` | **`flow_occ_decouple (+0,0032)`**, `occ_spd_corr (+0,0013)` |

* **Điểm sâu sắc về cơ chế cộng hưởng:** Toàn bộ **`14 / 14` đặc trưng** đều có `ΔStd-MAE > 0` (không có biến thừa). Khi gộp đủ `14` biến, cặp **độ dốc có dấu (`occ_slope`, `spd_slope`)** trở thành bộ tín hiệu tiền tắc nghẽn được mô hình khai thác mạnh nhất để định hướng xu thế tăng/giảm, kết hợp với mức bất ổn mật độ (`occ_rstd`) và tín hiệu đứt gãy Biểu đồ cơ bản (`flow_occ_decouple`).
* **Biểu đồ minh họa:** [`nb04_permutation_importance.png`](../outputs/figures/nb04_permutation_importance.png)

### 4.2. Phân bổ Trọng số Chú ý Động `GATv2` ($\alpha_{ij}$) theo Hướng Cạnh

| Hướng cạnh `GATv2` (TB `40` trạm điểm nghẽn trên `Test`) | Bình thường ($\sum \alpha_{ij}$) | Tiền tắc nghẽn ($\sum \alpha_{ij}$) | Dịch chuyển ($\Delta \alpha$) |
| :--- | :---: | :---: | :---: |
| **`Self` (Bản thân)** | `0,3385` | **`0,4296`** | **`+0,0911`** |
| **`In` (Thượng nguồn đổ vào)** | `0,4214` | `0,3193` | `-0,1021` |
| **`Out` (Hạ nguồn dội ngược)** | `0,2401` | **`0,2511`** | **`+0,0110`** |

* Riêng tại **điểm nghẽn số 1 `N22`**, toàn bộ **`4 / 4` cạnh hạ nguồn `Out`** đều tăng mạnh chú ý trước khi tắc (`N149 → N22: +0,0588`, `N30 → N22: +0,0496`, `N52 → N22: +0,0402`, `N4 → N22: +0,0098`), đẩy tổng chú ý chiều `Out` từ **`0,2376` (`23,8%`) → `0,3961` (`39,6%`, tăng `+66,7%` tương đối)** — nhất quán hoàn toàn với cơ chế lan truyền ngược dòng (**DCRNN, 2018**; **PDFormer, 2023**).
* **Biểu đồ minh họa:** [`nb04_gatv2_attention_and_case.png`](../outputs/figures/nb04_gatv2_attention_and_case.png)

---

## 5. Kiểm thử Tính Quy nạp & Bàn giao sang Bước 05 (`PEMS04`)

* Nạp trọng số `stgatv2_pems08_full14.pt` và hoán đổi sang đồ thị **`PEMS04` (`307` trạm, `987` cạnh = `307 Self + 340 In + 340 Out`)** cho đầu ra hợp lệ `output = (2, 307, 12, 3)`, `attention = (2, 987)` — sẵn sàng cho kiểm chứng độc lập trên `PEMS04` ở `NB05`.
* **Tiếp theo:** [`05_Cross_Map_Validation_PEMS04.ipynb`](../notebooks/05_Cross_Map_Validation_PEMS04.ipynb) · Báo cáo: [`05_Cross_Map_Validation_Report.md`](./05_Cross_Map_Validation_Report.md).
