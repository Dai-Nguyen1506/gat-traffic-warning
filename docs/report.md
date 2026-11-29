# Tín hiệu Tiền Mật độ cao dựa trên Vật lý Giao thông cho Dự báo Điểm nghẽn và Cảnh báo sớm trên Cao tốc bằng Mạng Chú ý Đồ thị

**Tác giả:** Nguyễn Trọng Đại  
**Mã sinh viên:** `11247268` — **Lớp:** `A166A`  
**Môn học:** Trực quan hóa và Phân tích Dữ liệu (*Data Visualization and Analytics*) — Đồ án Nghiên cứu Cuối kỳ  
**Kho mã nguồn:** [https://github.com/Dai-Nguyen1506/gat-traffic-warning](https://github.com/Dai-Nguyen1506/gat-traffic-warning)  
**Bản bài báo tiếng Anh (IEEE LaTeX):** [`reports/paper/main.pdf`](../reports/paper/main.pdf) · [`reports/paper/main.tex`](../reports/paper/main.tex)

---

## Tóm tắt (Abstract)

Các đợt suy giảm vận tốc nghiêm trọng trên cao tốc thường khởi phát từ một số ít điểm nghẽn mật độ cao lặp lại rồi lan truyền ngược dòng thành sóng xung kích, nhưng hệ thống giám sát vận hành vẫn chủ yếu phản ứng bị động và phần lớn bài toán chuẩn chỉ tập trung dự báo lưu lượng đơn biến thay vì cảnh báo sớm trạng thái mật độ cao. Nghiên cứu này đề xuất một khung cảnh báo hai tầng minh bạch, không rò rỉ dữ liệu: tổng hợp tiêu chuẩn tự hiệu chuẩn nhận diện trạng thái mật độ cao từ Biểu đồ Cơ bản, trích xuất hệ thống tín hiệu tiền mật độ cao nhân quả theo thời gian và không gian, đồng thời chuyển đổi dự báo vật lý đa bước thành cờ cảnh báo sớm nhị phân tức thời tại thời điểm vận hành $t$. Được triển khai trên `PyTorch` và đánh giá theo quy chuẩn kiểm soát chặt *ceteris paribus* trên kiến trúc chú ý đồ thị không-thời gian quy nạp đóng băng (`ST-GATv2`) qua hai mạng lưới cao tốc Caltrans PeMS độc lập (`PEMS08` và tập giữ độc lập hoàn toàn `PEMS04`), hệ tín hiệu tiền mật độ cao thống nhất giúp giảm nhất quán sai số dự báo trên mọi biến và tầm dự báo, đồng thời đạt độ chính xác cảnh báo nhị phân cao, `F1` mạnh và độ tin cậy cảnh báo (`Precision`) cao nhất trên mọi cửa sổ `15–60` phút. Kiểm chứng chéo độc lập trên `PEMS04` và kiểm toán chẩn đoán tiếp tục xác nhận độ nhất quán thứ hạng tầm quan trọng gần như tuyệt đối xuyên thành phố và chứng minh trực quan cơ chế chú ý đồ thị động tập trung vào các nhánh hạ nguồn dội ngược trước thời điểm khởi phát mật độ cao.

**Từ khóa:** Cảnh báo sớm mật độ cao, trạng thái giao thông mật độ cao, biểu đồ cơ bản, tín hiệu tiền mật độ cao, *critical slowing down*, mạng chú ý đồ thị, Caltrans PeMS.

---

## I. Giới thiệu (Introduction)

Các đợt sụt giảm vận tốc nặng trên cao tốc đô thị hiếm khi xuất hiện đồng đều trên toàn tuyến; thay vào đó, trạng thái giao thông mật độ cao khởi phát tại một số ít điểm nghẽn lặp lại rồi lan truyền ngược dòng thành sóng xung kích dừng–chạy [6], [9]. Các trung tâm điều hành giao thông hiện nay phần lớn chỉ phát hiện sau khi vận tốc cục bộ đã sụp đổ và công suất thoát dòng đã suy giảm [8]. Để phát cảnh báo sớm đáng tin cậy trước `15–60` phút, cần xác định rõ các tín hiệu chuyển pha tiền mật độ cao theo cả thời gian lẫn không gian mạng lưới và kết nối chúng vào mô hình dự báo đa bước có khả năng phát cờ cảnh báo kịp thời trước khi trạng thái mật độ cao hình thành.

Mặc dù các mạng nơ-ron đồ thị không-thời gian (`STGNN`) đã thúc đẩy mạnh mẽ bài toán dự báo trên bộ chuẩn Caltrans PeMS [1], [2], [3], [15], vẫn tồn tại ba khoảng trống nghiên cứu then chốt:
1. **Chưa có công thức chuẩn hóa, tự hiệu chuẩn để nhận diện trạng thái giao thông mật độ cao xuyên thành phố:** Các nghiên cứu trước dùng ngưỡng vận tốc rời rạc, hằng số chiếm dụng cố định hoặc ngưỡng lưu lượng bị bóp méo bởi hiện tượng suy giảm công suất (*Capacity Drop*) [6], [7], [8].
2. **Thiếu trích xuất tường minh các tín hiệu tiền mật độ cao theo cả thời gian và không gian:** Nhiều quy trình dự báo chỉ đưa trực tiếp mức cảm biến thô, trong khi các chỉ số hình học đồ thị tĩnh như `Betweenness Centrality` không định vị được điểm nghẽn thực tế theo nhu cầu lưu lượng [14].
3. **Phần lớn chuẩn PeMS chỉ dự báo đơn biến `Flow`, chưa chuẩn hóa bài toán cảnh báo sớm trạng thái mật độ cao tại thời điểm vận hành $t$:** Các khung chuẩn phổ biến như `ASTGCN`, `STSGCN`, `LibCity` và `BasicTS` [2], [3], [17], [18] tập trung chủ yếu vào hồi quy lưu lượng đơn biến thay vì kết nối dự báo đa biến sang cờ cảnh báo nhị phân tức thời.

Để giải quyết trọn vẹn ba khoảng trống này, nghiên cứu đặt ra hai câu hỏi nghiên cứu tập trung:
* **RQ1 (Tín hiệu Tiền Mật độ cao theo Thời gian & Không gian):** *Trước khi xảy ra trạng thái giao thông mật độ cao trên cao tốc, đâu là những tín hiệu rõ ràng nhất theo chiều thời gian và không gian?*
* **RQ2 (Hiệu quả Cảnh báo sớm Xuyên Thành phố):** *Việc đưa hệ tín hiệu tiền mật độ cao đó vào mô hình có giúp nâng cao chất lượng cảnh báo sớm trạng thái mật độ cao trên các mạng lưới cao tốc độc lập hay không?*

Theo mạch lập luận nhất quán, **Mục III** tổng hợp tiêu chuẩn tự hiệu chuẩn nhận diện trạng thái mật độ cao ($H_i(t) \in \{0, 1\}$), thiết kế hệ tín hiệu thời gian/không gian, quy trình kiểm định thống kê và kiến trúc hai tầng `ST-GATv2` đóng băng. **Mục IV** trình bày kết quả thực nghiệm tách bạch thành bốn giai đoạn: kiểm chứng trực quan tiêu chuẩn mật độ cao, chứng minh `RQ1` trên `PEMS08`, đánh giá cảnh báo sớm `RQ2` trên `PEMS08`, và kiểm chứng chéo độc lập kèm chẩn đoán ngược trên `PEMS04`.

---

## II. Tổng quan Nghiên cứu Liên quan (Related Work)

### A. Hệ thống Giám sát PeMS và Vật lý Dòng giao thông
Caltrans PeMS tổng hợp dữ liệu vòng từ chu kỳ 5 phút gồm lưu lượng (*Flow*), độ chiếm dụng (*Occupancy*) và vận tốc (*Speed*) [1], làm nền tảng cho các bộ chuẩn đồ thị `PEMS03/04/07/08` [2], [3]. Chen và cộng sự [4] xây dựng bốn chỉ số chẩn đoán ngày ($S_1$–$S_4$) kết hợp hồi quy tuyến tính cặp trạm lân cận để phát hiện và phục hồi triệt để cả lỗi mất xung `0.0` lẫn cảm biến đóng băng. Về vật lý dòng xe, quy chuẩn liên bang FHWA (`23 CFR Part 490` [5]) định nghĩa suy giảm vận tốc nặng theo tỷ lệ vận tốc tự do (`< 60% FFS`), khớp với ngưỡng thực nghiệm `~40 mph` tại California [6] khi kết hợp độ chiếm dụng tiệm cận đỉnh công suất [7], trong khi Cassidy và Bertini [8] chứng minh việc hình thành hàng đợi gây suy giảm công suất (*Capacity Drop*) kéo dài.

### B. Tín hiệu Chuyển pha và Mô hình Đồ thị Không-Thời gian
Thuyết ba pha giao thông của Kerner [9] mô tả pha chuyển tiếp *dòng đồng bộ* (*Synchronized Flow*) trước khi mật độ cao bùng phát với biên độ dao động vi mô tăng mạnh. Mở rộng kiểm định độ dốc có hướng từ thuật toán California [11] và McMaster [12], Chattopadhyay và Gupta [10] chứng minh các chỉ báo *Critical Slowing Down* (`CSD`) đa biến trên cửa sổ trượt dự báo sớm chuyển pha tốt hơn phương sai đơn biến, còn Shao và cộng sự [13] qua `STID` chỉ ra mã hóa chu kỳ thời gian nắm bắt tốt tính tuần hoàn của nhu cầu đi lại. Trên đồ thị đường bộ, Li và cộng sự [14] cho thấy điểm nghẽn tiến hóa động thay vì bám theo hình học trung tâm tĩnh, thúc đẩy các mô hình khuếch tán có hướng (`DCRNN` [15]), chú ý có độ trễ lan truyền (`PDFormer` [16]) và chú ý đồ thị quy nạp (`GraphSAGE` [19], `GAT` [20], `ST-GAT` [21], `GATv2` [22]). Chuẩn chia `60 / 20 / 20` (`12 → 12`) được chuẩn hóa trong `LibCity` [17] và `BasicTS` [18]. Khác với cách lồng ghép hộp đen như `FD-Informed STGCN` [23], nghiên cứu này tách bạch hệ tín hiệu tiền mật độ cao minh bạch về toán học và kiểm toán trực quan cả quỹ đạo vật lý lẫn hiệu quả cảnh báo sớm xuyên thành phố.

---

## III. Phương pháp luận (Methodology)

### A. Lựa chọn Bộ dữ liệu và Làm sạch Cảm biến Gọn nhẹ
Trong bốn bộ dữ liệu PeMS chuẩn, `PEMS03` và `PEMS07` chỉ cung cấp lưu lượng đơn biến ($C = 1$) nên bị loại. Chỉ **`PEMS08`** (San Bernardino; `170` trạm, `62` ngày, `277` cạnh có hướng duy nhất, bậc TB `3,47`) và **`PEMS04`** (Vịnh San Francisco; `307` trạm, `59` ngày, `340` cạnh, bậc TB `2,21`) có đầy đủ bộ ba $[\text{Flow}, \text{Occupancy}, \text{Speed}]$. Tập `PEMS08` kết nối dày và sạch hơn được chọn làm mạng lưới khám phá chính, còn `PEMS04` giữ độc lập hoàn toàn đến giai đoạn kiểm chứng chéo. Áp dụng thẳng bốn chỉ số ngày $S_1$–$S_4$ cùng hồi quy tuyến tính $K = 5$ trạm lân cận có trọng số $R^2$ của Chen và cộng sự [4] giúp loại bỏ toàn bộ lỗi mất xung `0.0` và lỗi đóng băng dương trong khi bảo toàn giai đoạn đường vắng ban đêm hợp lệ, đạt **`0` lỗi tồn đọng** trên cả hai tập và độ trung thực cao ở phép thử che khuất `6` giờ (`Flow` Pearson $r = 0{,}9711$ trên `PEMS08`; $0{,}9671$ trên `PEMS04`). Trên toàn bộ `3.035.520` điểm đo sạch của `PEMS08`, `Occupancy` tương quan chặt với `Speed` ($r = -0{,}7531$) trong khi `Flow` tương quan yếu ($r = -0{,}2968$), xác nhận phải neo tiêu chuẩn nhận diện mật độ cao vào vận tốc và độ chiếm dụng thay vì lưu lượng.

### B. Tiêu chuẩn Tự hiệu chuẩn Nhận diện Trạng thái Giao thông Mật độ cao
Do cảm biến vòng từ 5 phút không đi kèm nhật ký tai nạn hay hình ảnh camera để khẳng định tắc cứng tuyệt đối, chúng tôi thiết lập tiêu chuẩn khách quan xuyên thành phố cho **trạng thái giao thông mật độ cao** ($H_i(t) = 1$). Tổng hợp các nguyên lý đã chứng minh — quy chuẩn `< 60%` vận tốc của FHWA (`23 CFR 490.705` [5]), mốc thực nghiệm `~40 mph` tại California [6], nhận diện kết hợp vận tốc thấp–chiếm dụng cao trên Biểu đồ Cơ bản [7], [9], [12] và tính phi đơn điệu do *Capacity Drop* [8] — bốn ranh giới được hiệu chuẩn trực tiếp từ tập **`Train (60%)`** khi mô hình hóa (và toàn `PEMS08` trong bước khám phá `RQ1`). Gọi $q_i(t), o_i(t), v_i(t)$ lần lượt là lưu lượng, độ chiếm dụng và vận tốc 5 phút tại trạm $i$ và bước $t$:

$$v_{\text{ff}} = \operatorname{median}\!\left(v \mid o < 0{,}05\right), \quad v_{\text{hd}} = 0{,}60\,v_{\text{ff}},$$

$$v_{\text{sync}} = 0{,}80\,v_{\text{ff}}, \quad o_{\text{crit}} = \arg\max_{o \in [0,\,0{,}45]} \tilde{Q}(o),$$

$$o_{\text{sat}} = \min\left\{\,o \le o_{\text{crit}} : \tilde{Q}(o) \ge 0{,}90\,\tilde{Q}(o_{\text{crit}})\,\right\},$$

trong đó $\tilde{Q}(o)$ là đường cong lưu lượng trung bình làm mượt 3 khoảng với độ rộng $0{,}005$ ($\ge 300$ mẫu/khoảng). Trạng thái **mật độ cao nhị phân (Pha 2)** yêu cầu đồng thời sụt giảm vận tốc và bão hòa độ chiếm dụng trên nhánh đi lên công suất:

$$H_i(t) = \mathbb{I}\!\left[\,v_i(t) < v_{\text{hd}} \;\land\; o_i(t) \ge o_{\text{sat}}\,\right].$$

Pha chuyển tiếp *Synchronized* (Pha 1) gồm các trạng thái chưa mật độ cao thỏa $(v_i(t) < v_{\text{sync}}) \lor (o_i(t) \ge o_{\text{sat}})$, còn Pha Thông thoáng (Pha 0) là phần còn lại. **Bảng I** tóm tắt các tham số hiệu chuẩn thuần `Train (60%)` trên hai thành phố: ngưỡng vận tốc gần như đồng nhất (`40,26` vs. `40,32 mph`) trong khi ngưỡng chiếm dụng tự điều chỉnh từ $o_{\text{sat}} = 0{,}1375$ (`PEMS08`) xuống $0{,}1025$ (`PEMS04`) khớp với mật độ nền thấp hơn của `PEMS04` (`0,053` vs. `0,065`).

**Vai trò của $H_i(t)$ không rò rỉ nhãn:** Điều kiện $H_i(t)$ tuyệt đối không được dùng để tính bất kỳ kênh nào trong `14` đặc trưng đầu vào; thay vào đó, nó đóng vai trò thước đo vật lý ở bốn chức năng: (1) xác định mốc khởi phát $t = 0$ trong `RQ1` để căn chỉnh quỹ đạo `-60 → +90p` và kiểm định `ROC-AUC / PR-AUC`; (2) nhận diện trạm điểm nghẽn thuần trên `Train` (`43/170` ở `PEMS08`, `155/307` ở `PEMS04`); (3) tách trạng thái Bình thường ($H = 0$) vs. Tiền mật độ cao ($H = 1$) để kiểm toán chú ý `GATv2`; và (4) trực tiếp vận hành cờ cảnh báo nhị phân `Any-step` Tầng 2 tại thời điểm $t$.

**Bảng I — Cấu trúc Đồ thị và Ngưỡng Mật độ cao Tự hiệu chuẩn Thuần `Train (60%)`**

| Thuộc tính / Tham số hiệu chuẩn | `PEMS08` (Nghiên cứu chính) | `PEMS04` (Kiểm chứng độc lập) |
| :--- | :---: | :---: |
| Số trạm $N$ / Số bước $T$ (5 phút) | 170 / 17.856 (62 ngày) | 307 / 16.992 (59 ngày) |
| Cạnh phân loại hướng (`Self / In / Out`) | 718 (170 / 277 / 271) | 987 (307 / 340 / 340) |
| Mẫu cửa sổ thời gian (`Train / Val / Test`) | 10.679 / 3.537 / 3.538 | 10.161 / 3.364 / 3.365 |
| Vận tốc tự do / Ngưỡng $v_{\text{hd}}$ (`mph`) | 67,10 / **40,26** | 67,20 / **40,32** |
| $o_{\text{crit}}$ / $o_{\text{sat}}$ (`90% Q_max`) | 0,2875 / **0,1375** | 0,1525 / **0,1025** |
| Tỷ lệ mật độ cao (`Train / Val / Test`, `%`) | 1,81 / 1,97 / 2,24 | 2,84 / 4,05 / 3,12 |
| Trạm điểm nghẽn thuần `Train` ($\ge 1\%$ $H=1$) | 43 / 170 | 155 / 307 |

### C. Hệ Tín hiệu Thời gian/Không gian Nhân quả và Quy trình Kiểm định (RQ1)
Trên cửa sổ trượt nhân quả $\mathcal{W}_t = \{t-H+1, \dots, t\}$ dài $H = 12$ bước (`60` phút), chúng tôi kết hợp `3` cảm biến gốc $[\text{Flow}, \text{Occ}, \text{Speed}]$ với `11` tín hiệu tiền mật độ cao chia thành `4` nhóm có ý nghĩa vật lý tường minh:
1. **Nhóm 1 — Dao động khử dốc (`3` kênh [9]):** Khớp đường xu hướng OLS $\hat{x}(\tau) = a_x(t) + b_x(t)\tau$ trên $\mathcal{W}_t$ cho từng chuỗi $x \in \{o, v, q\}$ và tính độ lệch chuẩn phần dư:
   $$\mathrm{rstd}_x(t) = \sqrt{\frac{1}{H}\sum_{\tau=0}^{H-1}\!\left(x_{t-H+1+\tau} - \hat{x}(\tau)\right)^2},$$
   tạo ra `occ_rstd`, `spd_rstd` và `flow_rstd`.
2. **Nhóm 2 — Liên kết Đa biến CSD (`2` kênh [10]):** Đo mức khóa ngược chiều vận tốc–chiếm dụng và mức tách cặp lưu lượng–chiếm dụng qua tương quan Pearson trượt đảo dấu trong $\mathcal{W}_t$:
   $$\texttt{occ\_spd\_corr}(t) = -\operatorname{corr}_{\mathcal{W}_t}(o, v), \qquad \texttt{flow\_occ\_decouple}(t) = -\operatorname{corr}_{\mathcal{W}_t}(q, o).$$
3. **Nhóm 3 — Độ dốc Có dấu (`2` kênh [11], [12]):** Giữ lại hệ số góc OLS $b_o(t)$ (`occ_slope`) và $b_v(t)$ (`spd_slope`) để tách biệt dứt khoát pha dồn ứ suy giảm ($b_v < 0, b_o > 0$) với pha thoát dòng hồi phục ($b_v > 0, b_o < 0$), chặn báo động giả sau sự kiện.
4. **Nhóm 4 — Bối cảnh Chu kỳ Thời gian `STID` (`4` kênh [13]):** Mã hóa trơn không chuẩn hóa trên $[-1, 1]$ gồm $\sin/\cos(2\pi \cdot \text{tod}/288)$ và $\sin/\cos(2\pi \cdot \text{dow}/7)$, đồng bộ pha chính xác theo lịch thực hai thành phố (`2016-07-01` Thứ Sáu ở `PEMS08`; `2018-01-01` Thứ Hai ở `PEMS04`; tương quan chéo 24h đạt đỉnh `r = 0,9949` tại `Shift = 0h`).

**Tín hiệu Không gian & Quy trình Kiểm định Ba Bước cho RQ1:** Song song với chuỗi cục bộ, chúng tôi đối chiếu *hình học đồ thị tĩnh* (`Weighted Betweenness Centrality`) với *lan truyền động có hướng* (trạng thái lân cận thượng nguồn `In` và hạ nguồn `Out`). Trước khi huấn luyện mạng sâu, giá trị của toàn bộ tín hiệu được kiểm chứng không rò rỉ trên `PEMS08` bằng ba phép thử: (i) quỹ đạo sự kiện trọn chu kỳ `-60 → +90` phút trên các ca khởi phát sạch; (ii) `ROC-AUC` đơn biến tầm `15` phút trên cả tập thông thoáng sạch lẫn tập đang chạy nhanh ($\text{Speed} \ge 55\text{ mph}$); và (iii) mô hình tuyến tính chia `60/20/20` đo `Validation PR-AUC` kèm kiểm định tỷ số hợp lý `LRT` (`df = 11` cho `4` nhóm thời gian, `df = 6` cho cạnh có hướng `In / Out`).

### D. Bài toán Cảnh báo sớm Hai Tầng và Kiến trúc Đóng băng `ST-GATv2` (RQ2)
Để trả lời **RQ2** không nhiễu bởi kiến trúc, bài toán cảnh báo sớm tại thời điểm vận hành $t$ được chuẩn hóa theo quy trình hai tầng trên duy nhất một mô hình `PyTorch` quy nạp nhẹ đóng băng — nâng cấp `ST-GAT` [21] bằng `GATv2` động phân loại hướng cạnh [22] (`11.524–12.932` tham số; **Hình 1**):
* **Tầng 1 — Dự báo Vật lý Đa bước (`ST-GATv2`):** Tầng `LSTM` chia sẻ ($d = 32$, kèm `LayerNorm`) mã hóa lịch sử nhân quả $12 \times C_{\text{in}}$ thành $\mathbf{h}_i^{(0)} \in \mathbb{R}^{32}$. Hai tầng `GATv2` đa đầu ($K = 4$ heads, kết nối phần dư, `LayerNorm`, `dropout = 0,10`) truyền tin trên đồ thị phân loại hướng cạnh $e_{ij} \in \{\text{Self}, \text{In}, \text{Out}\}$:
  $$e_{ij}^{(k)} = \mathbf{a}_k^\top \operatorname{LeakyReLU}(\mathbf{W}_{\ell}^{(k)}\mathbf{h}_i + \mathbf{W}_{r}^{(k)}\mathbf{h}_j + \mathbf{r}_{ij}^{(k)}),$$
  chuẩn hóa thành trọng số chú ý động $\alpha_{ij}^{(k)} = \operatorname{softmax}_j(e_{ij}^{(k)})$ (**Hình 1b**), trước khi đầu hồi quy phần dư dự báo đủ $P = 12$ bước liên tục (`5–60` phút) cho $[\text{Flow}, \text{Occ}, \text{Speed}]$. Chia sẻ trọng số trên cạnh bảo đảm tính quy nạp 100% sang đồ thị mới [19].
* **Tầng 2 — Cảnh báo sớm Nhị phân `Any-step` tại Thời điểm $t$:** Áp đối xứng tiêu chuẩn mật độ cao thuần `Train` trên từng cửa sổ liên tục $h \in \{1, \dots, W\}$ ($W \in \{3, 6, 12\}$ tương ứng `15 / 30 / 60` phút), hệ thống lập tức phát cờ cảnh báo tại $t$ (`1: Cảnh báo` / `0: Bình thường`) nếu ít nhất một bước dự báo trong $[t+1, t+W]$ chạm miền mật độ cao:
  $$A_i(t; W) = \max_{1 \le h \le W} \mathbb{I}\!\left[\hat{v}_{i,t+h} < v_{\text{hd}} \;\land\; \hat{o}_{i,t+h} \ge o_{\text{sat}}\right],$$
  đối chiếu đối xứng với nhãn thực $Y_i(t; W) = \max_{1 \le h \le W} H_i(t+h)$ qua `Accuracy`, `F1`, `Precision` và `Recall` song song với `Std-MAE` / `MAE` Tầng 1.

*Hình 1 (Kiến trúc 2 tầng ST-GATv2 & cơ chế chú ý động Self/In/Out):* [`col_fig01_stgatv2_architecture.png`](../reports/figures/col_fig01_stgatv2_architecture.png)

Theo chuẩn `LibCity` [17] và `BasicTS` [18], cả hai mạng dùng chuẩn chia thời gian `60 / 20 / 20`, biên cách ly nhân quả `22` bước và chuẩn hóa z-score thuần `Train` (`0%` rò rỉ). Toàn bộ `6` cấu hình đầu vào (`Raw 3`, `Base 7`, `Base+G1`, `Base+G2`, `Base+G3`, `Full 14`) được huấn luyện độc lập trên `PEMS08` và độc lập trên `PEMS04` (`L1Loss`, `AdamW lr = 5e-3`, `weight_decay = 1e-4`, `batch = 128`, `20` epochs, `patience = 5`, `SEED = 42`). Đóng vai trò kiểm chứng chẩn đoán ngược cho `RQ1`, chúng tôi kiểm toán thêm `Test PFI` (`5` lần lặp, `1.024` mẫu) và trọng số chú ý `GATv2` tầng 2 ($\alpha_{ij}$) trên cả hai thành phố.

---

## IV. Kết quả Thực nghiệm và Phân tích Trực quan (Experimental Results)

### A. Kiểm chứng Trực quan Tiêu chuẩn Nhận diện Mật độ cao (`PEMS08`)
Hiệu chuẩn công thức tự hiệu chuẩn trên `PEMS08` sạch cho $v_{\text{hd}} = 40{,}26\text{ mph}$ và $o_{\text{sat}} = 0{,}1325$ ($o_{\text{crit}} = 0{,}1675$, $Q_{\max} = 438{,}6\text{ xe/5p}$), xác định `59.003` điểm mật độ cao (`1,94%`, `99,51%` trong khung `05–23h`). **Hình 2** kiểm chứng trực quan ba tính chất vật lý cốt lõi:
* **Suy giảm công suất bác bỏ ngưỡng `Flow` (Hình 2a):** Lưu lượng TB $Q(o)$ uốn cong đi xuống khi quá tải ($o \ge 0{,}30$, tốc độ TB `23,7 mph`), tụt `-13,7%` dưới đỉnh công suất (`433,6 → 374,2 xe/5p`). Trong dải $\text{Flow} \in [300, 450]$ (`672.898` điểm), tới `90,7%` vẫn thông thoáng và chỉ `3,4%` ở trạng thái mật độ cao (`Flow ROC-AUC = 0,7586` so với `Occ = 0,9781`).
* **Khoanh vùng rõ miền mật độ cao (Hình 2b):** Điều kiện đồng thời $o \ge o_{\text{sat}}$ khoanh trọn miền đỏ mật độ cao ($H = 1$) đồng thời lọc sạch `4.752` điểm chạy chậm bất thường khi đường vắng (dấu `×`).
* **Khớp chính xác ngày làm việc thực tế (Hình 2c):** Áp dụng lên ngày Thứ Năm `07/07/2016` tại điểm nghẽn `N22`, $H_i(t)$ bám chính xác toàn bộ các đợt sụp tốc độ sáng–chiều và không kích hoạt giả vào khung giờ đêm.

*Hình 2 (Kiểm chứng Biểu đồ Cơ bản Q(o), khoanh vùng đỏ V(o) & ngày thực N22):* [`col_fig02_fundamental_and_workday.png`](../reports/figures/col_fig02_fundamental_and_workday.png)

### B. RQ1: Tín hiệu Tiền Mật độ cao theo Thời gian và Không gian (`PEMS08`)
Căn chỉnh toàn bộ $n = 3.199$ ca khởi phát sạch (không có $H=1$ trong `60` phút trước đó; **Hình 3**) chứng minh rõ sự bổ trợ vật lý của các nhóm tín hiệu thời gian:
1. **Bùng nổ bất ổn & liên kết CSD trước khởi phát (`-60 → 0` phút):** Khi tốc độ tụt và chiếm dụng vọt qua dải chuyển tiếp (**Hình 3a**), dao động khử dốc Nhóm 1 (`occ_rstd`, `spd_rstd`) tăng vọt `2,29× – 2,37×` so với mốc nền tại $t = 0$ (**Hình 3b**), đi kèm bước nhảy mạnh của liên kết đa biến CSD Nhóm 2 (`occ_spd_corr: +0,552 → +0,905`; `flow_occ_decouple: -0,648 → +0,135`, **Hình 3c**).
2. **Đảo dấu đối xứng pha hồi phục (`+30 → +90` phút):** Tại $t = +60\text{p}$, `occ_rstd` vẫn cao `2,41×` nên dễ gây báo giả nếu dùng riêng lẻ; nhưng độ dốc có dấu Nhóm 3 đảo chiều sạch sẽ (`spd_slope: +0,85 mph/5p`; `occ_slope: -0,0042/5p`, **Hình 3d**), phân tách rõ pha hồi phục với pha sắp bước vào mật độ cao.

*Hình 3 (Trọn 4 khung quỹ đạo -60 → +90p của Biến gốc & Nhóm 1–3):* [`col_fig03_rq1_trajectories_all4.png`](../reports/figures/col_fig03_rq1_trajectories_all4.png) · *Hình 4 (Chu kỳ Nhóm 4 STID 24h & 7d khớp P(H=1)):* [`col_fig04_stid_time_cycles.png`](../reports/figures/col_fig04_stid_time_cycles.png)

**Hình 4** đối chiếu trực tiếp mã hóa `STID` Nhóm 4 bên dưới xác suất mật độ cao $P(H=1)$ theo `24` giờ (`07h: 3,42%`, `17h: 7,18%`, đêm `0,05%`) và `7` ngày (`T2–T6` gấp `2,7×` cuối tuần). **Hình 5** chứng minh định lượng cho đủ cả `4` nhóm: `ROC-AUC` đơn biến `15` phút đạt `0,9318` với `occ_rstd` (`0,8613` ngay cả khi $\text{Speed} \ge 55\text{ mph}$), `0,9044` với `spd_rstd`, `0,8490` với `occ_spd_corr`, `0,8217` với `flow_occ_decouple`, `0,8113 / 0,8101` với độ dốc có dấu và `0,6878 / 0,5635` với chu kỳ ngày/tuần (**Hình 5a**). Trên phép thử tuyến tính `60/20/20` (**Hình 5b**), từng nhóm vật lý đều nâng `Validation PR-AUC` và tổ hợp đủ `14` kênh tăng **`+31,66%` (`5p`, $p = 2{,}70 \times 10^{-56}$)**, **`+22,51%` (`15p`, $p = 2{,}63 \times 10^{-130}$)** và **`+23,99%` (`30p`, $p = 8{,}85 \times 10^{-241}$)**.

*Hình 5 (Kiểm định thống kê ROC-AUC & PR-AUC từng nhóm kèm LRT):* [`col_fig05_rq1_statistical_validation.png`](../reports/figures/col_fig05_rq1_statistical_validation.png) · *Hình 6 (Bản đồ mạng PEMS08, bác bỏ Betweenness & In/Out động):* [`col_fig06_spatial_network_graph.png`](../reports/figures/col_fig06_spatial_network_graph.png)

Về mặt không gian (**Hình 6**), dù các điểm nghẽn kết cụm dọc hành lang có hướng (**Hình 6a**), `Weighted Betweenness` tĩnh không tương quan có ý nghĩa với tần suất mật độ cao của `170` trạm (Spearman $\rho = 0{,}0654$, $p = 0{,}3966$; ví dụ `N9` đạt `18,1%` dù `BC = 0,0000`; **Hình 6b**). Ngược lại, bổ sung trạng thái lân cận động có hướng nâng tiếp `Validation PR-AUC` thêm **`+1,88%` (`5p`, $p = 1{,}03 \times 10^{-5}$)**, **`+4,96%` (`15p`, $p = 6{,}81 \times 10^{-40}$)** và **`+5,48%` (`30p`, `LRT` $\chi^2 = 409{,}2$, $p = 2{,}98 \times 10^{-85}$)**, trong đó chiều hạ nguồn dội ngược `Out` vượt chiều thượng nguồn `In` ở tầm `30` phút (`0,1519` vs. `0,1469`; **Hình 6c**).

### C. RQ2: Hiệu quả Cảnh báo sớm trên Mạng lưới Chính (`PEMS08`)
**Bảng II** và **Hình 7** trình bày kết quả đối chứng *ceteris paribus* cho cả `6` cấu hình trên `PEMS08`:
1. **Cải thiện Tầng 1 xuyên suốt mọi nhóm:** Bổ sung chu kỳ thời gian (`Raw → Base`) hạ `Test Std-MAE` `-6,15%` (`0,1771 → 0,1662`). Cả ba nhóm vật lý khi chạy lẻ đều vượt `Base (7)`, dẫn đầu bởi Nhóm 1 (`0,1652`, `-0,60%`). Gộp đủ `4` nhóm ở **`Full (14)`** dẫn đầu mọi thước đo hồi quy với `Std-MAE = 0,1626` (**`-8,19%` vs. `Raw`, `-2,17%` vs. `Base`**; `MAE Speed` tại `43` điểm nghẽn giảm `2,681 → 2,550 mph`), gần gấp đôi tổng mức giảm ba nhóm lẻ (`-0,0036` vs. `0,0019`), và nới rộng khoảng cách ở tầm `60` phút (`MAE Speed -9,52%`: `1,911 → 1,729 mph`, **Hình 7a**; `MAE Flow -15,99%`).
2. **Cảnh báo sớm Nhị phân `Any-step` Tầng 2 tại thời điểm $t$:** Áp dụng quy tắc `Any-step` trên các cửa sổ liên tục `15 / 30 / 60` phút đạt `Accuracy` `99,2% / 98,8% / 98,1%` và `F1` `0,83–0,84` (`15p`), `0,77–0,78` (`30p`), `0,68–0,69` (`60p`; **Hình 7b**). Trên mọi cửa sổ, **`Full (14)` đạt `Precision` cao nhất tuyệt đối (`94,26% / 95,33% / 96,09%`)**, giảm tối đa báo động giả và bám sát thực tế trên cửa sổ `48` giờ Test tại `N22` (**Hình 7c**). Do `L1Loss` làm dự báo của `Full (14)` mượt hơn quanh ngưỡng cứng, `Base + G2` đạt đỉnh `F1` cửa sổ (`0,8392 / 0,7781 / 0,6890`), còn `Full (14)` vẫn vượt `Raw (3)` ở tầm `30` và `60` phút.

**Bảng II — Kết quả trên Mạng lưới Chính `PEMS08` (`170` trạm): Dự báo Tầng 1 (`Avg 5–60p`) & Cảnh báo `Any-step` Tầng 2 (`SEED = 42`)**

| Cấu hình đầu vào (`PEMS08`) | Kênh | `Std-MAE` | `Speed` | `Occ` | `Flow` | `BN Spd` / vs Raw | `15p` (`Acc/F1/P`) | `30p` (`Acc/F1/P`) | `60p` (`Acc/F1/P`) | `60p Spd*` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Raw (3)` *(ST-GAT gốc)* | 3 | 0,1771 | 1,469 | 0,00777 | 19,21 | `2,681 / +0,00%` | `99,2/.835/94,1` | `98,8/.771/95,3` | `98,1/.681/96,0` | `1,911` |
| `Base (7)` *(`+G4 STID`)* | 7 | 0,1662 | 1,397 | 0,00727 | 17,66 | `2,589 / -6,15%` | `99,2/.838/93,7` | `98,8/.775/94,8` | `98,1/.686/95,6` | `1,775` |
| `Base + G1 (10)` *(Dao động)* | 10 | 0,1652 | 1,393 | 0,00722 | 17,51 | `2,572 / -6,72%` | `99,2/.838/94,1` | `98,8/.776/95,2` | `98,2/.686/95,9` | `1,772` |
| `Base + G2 (9)` *(Liên kết)* | 9 | 0,1656 | 1,400 | 0,00723 | 17,48 | `2,591 / -6,49%` | **`99,2/.839`**`/93,4` | **`98,9/.778`**`/94,6` | **`98,2/.689`**`/95,5` | `1,772` |
| `Base + G3 (9)` *(Độ dốc)* | 9 | 0,1659 | 1,395 | 0,00726 | 17,63 | `2,589 / -6,32%` | `99,2/.838/94,0` | `98,8/.776/95,1` | `98,2/.686/95,9` | `1,774` |
| **`Full (14)` *(Hệ thống nhất)*** | **14** | **0,1626** | **1,371** | **0,00712** | **17,20** | **`2,550 / -8,19%`** | `99,2/.834/`**`94,3`** | `98,8/.773/`**`95,3`** | `98,1/.684/`**`96,1`** | **`1,729`** |

*Hình 7 (Kết quả RQ2 trên PEMS08: Đường 5–60p, Any-step & Case study 48h N22):* [`col_fig07_pems08_rq2_results.png`](../reports/figures/col_fig07_pems08_rq2_results.png)

### D. Kiểm chứng Độc lập Xuyên Thành phố trên `PEMS04` và Kiểm toán Chẩn đoán
Để loại bỏ hoàn toàn nguy cơ quá khớp trên một đô thị, chúng tôi tái lập **trọn vẹn quy trình không rò rỉ dữ liệu từ đầu** trên tập giữ độc lập **`PEMS04`** (`307` trạm, `340` cạnh có hướng, Vịnh San Francisco): (i) làm sạch độc lập bằng Chen và cộng sự [4] (`0` lỗi tồn đọng; kiểm chứng che khuất `6` giờ `Flow r = 0,9671`); (ii) chia thời gian `60 / 20 / 20` (`10.161 / 3.364 / 3.365` mẫu kèm biên cách ly nhân quả `22` bước); (iii) tự hiệu chuẩn ngưỡng Biểu đồ Cơ bản thuần trên `Train (60%)` (**Hình 8**), giữ nguyên mốc vận tốc FHWA ($v_{\text{hd}} = 40{,}32\text{ mph}$ vs. `40,26 mph` trên `PEMS08`) đồng thời tự hạ $o_{\text{sat}}$ từ `0,1375` xuống `0,1025` khớp với mật độ nền thấp hơn của `PEMS04` (`0,053` vs. `0,065`, xác định `155/307` trạm điểm nghẽn thuần `Train`); và (iv) trích xuất độc lập đủ `14` kênh nhân quả với chuẩn hóa z-score thuần `Train` và đồng bộ pha lịch (`Thứ Hai 2018-01-01`, tương quan chéo 24h đạt đỉnh `Shift = 0h`, `r = 0,9949`).

*Hình 8 (Tự hiệu chuẩn ngưỡng mật độ cao thuần Train trên PEMS04 vs. PEMS08):* [`col_fig08_pems04_thresholds.png`](../reports/figures/col_fig08_pems04_thresholds.png)

**Bảng III** và **Hình 9** đánh giá đồng thời huấn luyện cục bộ và chuyển giao quy nạp *Zero-Shot* trên `PEMS04`:
1. **Tái lập chính xác cả hai tầng kết quả:** Khi huấn luyện cục bộ trên `PEMS04`, `Base (7)` giảm `Std-MAE` `-4,94%`, cả ba nhóm vật lý chạy lẻ đều vượt `Base` (Nhóm 1 tiếp tục #1 ở `0,1790`, `-1,10%`), và **`Full (14)` tiếp tục dẫn đầu mọi thước đo hồi quy** với `Std-MAE = 0,1785` (**`-6,25%` vs. `Raw`, `-1,38%` vs. `Base`**; `MAE Speed` tại `155` điểm nghẽn `2,386 → 2,295 mph`; tầm `60` phút giảm `-6,79%` tốc độ và `-14,22%` lưu lượng; **Hình 9a–b**). Ở Tầng 2 `Any-step` (**Hình 9c**), `Accuracy` đạt `99,1% / 98,6% / 97,6%`, `Base + G2` tiếp tục đạt đỉnh `F1` (`0,8693 / 0,8091 / 0,7185`), còn **`Full (14)` tiếp tục giữ #1 `Precision` trên mọi cửa sổ (`95,20% / 95,93% / 96,46%`)**.
2. **Chuyển giao *Zero-Shot* (`PEMS08 → PEMS04`, `0` epoch):** Nạp thẳng `6` checkpoint của `PEMS08` sang đồ thị `307` trạm chưa từng thấy của `PEMS04` (**Bảng III**, phần dưới) xác nhận khả năng quy nạp tức thì. Do Vịnh San Francisco có hai đỉnh cao điểm vận tốc rõ (`08:00` và `17:00`) khác đỉnh đơn (`16:00`) của San Bernardino, `Base (7)` hơi lệch ở `Speed` (`1,912` vs `Raw 1,877 mph`), nhưng toàn bộ `4` mô hình có tín hiệu tiền mật độ cao đều vượt cả `Raw` (`0,1974`) lẫn `Base` (`0,1959`) ngay ở `0` epoch (`+G3: 0,1932`; `Full 14: 0,1939` với `F1` đơn điểm `60p` cao nhất `0,5072`). Huấn luyện cục bộ giúp `Full (14)` giảm thêm `-7,94% Std-MAE` (`0,1939 → 0,1785`, **Hình 9b**).

**Bảng III — Kiểm chứng Độc lập Xuyên Thành phố trên `PEMS04` (`307` trạm): Huấn luyện Cục bộ, `Any-step` & Chuyển giao *Zero-Shot* (`P8 → P4`)**

| Cấu hình đầu vào (`PEMS04`) | Kênh | `Std-MAE` | `Speed` | `Occ` | `Flow` | `BN Spd` / vs Raw | `15p` (`Acc/F1/P`) | `30p` (`Acc/F1/P`) | `60p` (`Acc/F1/P`) | `60p Spd*` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Raw (3)` *(ST-GAT gốc)* | 3 | 0,1904 | 1,813 | 0,00910 | 24,52 | `2,386 / +0,00%` | `99,1/.864/94,9` | `98,6/.802/95,7` | `97,6/.708/96,2` | `2,387` |
| `Base (7)` *(`+G4 STID`)* | 7 | 0,1810 | 1,762 | 0,00863 | 22,63 | `2,308 / -4,94%` | `99,1/.865/94,5` | `98,6/.806/95,2` | `97,6/.717/95,7` | `2,261` |
| `Base + G1 (10)` *(Dao động)* | 10 | 0,1790 | 1,745 | 0,00849 | 22,49 | `2,297 / -5,99%` | `99,1/.866/94,7` | `98,6/.805/95,4` | `97,6/.714/96,0` | `2,244` |
| `Base + G2 (9)` *(Liên kết)* | 9 | 0,1803 | 1,763 | 0,00857 | 22,51 | `2,315 / -5,30%` | **`99,1/.869`**`/94,3` | **`98,6/.809`**`/95,0` | **`97,6/.719`**`/95,7` | `2,271` |
| `Base + G3 (9)` *(Độ dốc)* | 9 | 0,1795 | 1,751 | 0,00851 | 22,56 | `2,300 / -5,72%` | `99,1/.867/94,6` | `98,6/.806/95,3` | `97,6/.715/95,9` | `2,248` |
| **`Full (14)` *(Hệ thống nhất)*** | **14** | **0,1785** | **1,737** | **0,00849** | **22,39** | **`2,295 / -6,25%`** | `99,1/.863/`**`95,2`** | `98,6/.801/`**`95,9`** | `97,6/.710/`**`96,5`** | **`2,225`** |
| *Zero-Shot* (`P8→P4`, `0` ep) `Raw / Base` | 3 / 7 | `.1974 / .1959` | `1,877 / 1,912` | `.0096 / .0095` | `25,54 / 24,54` | `0,0% / -0,76%` | `—` | Lệch đỉnh đôi sáng/chiều ở `Base` | `—` | `.4889 / .4982` |
| *Zero-Shot* (`P8→P4`, `0` ep) `+G3 / Full` | 9 / 14 | **`.1932`**` / .1939` | **`1,877`**` / 1,901` | `.0093 / `**`.0092`** | **`24,26`**` / 24,36` | **`-2,13%`**` / -1,77%` | `—` | Cả 4 mô hình tín hiệu vượt `Raw` & `Base` | `—` | `.4907 / `**`.5072`** |

*Hình 9 (Kiểm chứng độc lập PEMS04: Tái lập 6 cấu hình, Zero-Shot & Any-step):* [`col_fig09_pems04_cross_city.png`](../reports/figures/col_fig09_pems04_cross_city.png)

**Kiểm chứng Chẩn đoán Đủ 14 Tín hiệu Xuyên Thành phố (`Test PFI` & Chú ý `GATv2`):** Phép đo `Test PFI` (`5` lần lặp) trên hai mô hình `Full (14)` (**Bảng IV** và **Hình 10**) xác nhận toàn bộ **`14 / 14` kênh** đều đóng góp dương ($\Delta\text{Std-MAE} > 0$) trên `PEMS04` y hệt `PEMS08` với **thứ hạng `4` nhóm trùng khớp `100%`**: `G4 Chu kỳ thời gian` > `G3 Độ dốc có dấu` > `G1 Dao động khử dốc` > `G2 Liên kết đa biến`, đạt **Spearman $\rho = 0{,}9956$ ($p = 1{,}03 \times 10^{-13}$)** (`11` tín hiệu bổ sung: $\rho = 0{,}9909$). Dù `G1` đứng #1 chạy lẻ, `G3` (`occ_slope +0,02216 / +0,02179`) trở thành động lực vật lý mạnh nhất trong `Full (14)`, khẳng định hiệu ứng cộng hưởng giữa độ dốc có dấu, dao động và tách pha Biểu đồ Cơ bản.

**Bảng IV — Đối chiếu Xuyên Thành phố `Test Permutation Feature Importance` ($\Delta\text{Std-MAE}$, `5` lần lặp trên `Full 14`)**

| Nhóm đặc trưng | Số kênh | `PEMS08` | `PEMS04` | Đặc trưng dẫn đầu |
| :--- | :---: | :---: | :---: | :--- |
| `Raw (3)` *(Mốc neo đích)* | 3 | `+0,57183` | `+0,56628` | `Flow`, `Occupancy`, `Speed` |
| **G4: Chu kỳ thời gian** | 4 | `+0,06865` | `+0,05263` | `tod_cos`, `tod_sin` |
| **G3: Độ dốc có dấu** | 2 | `+0,02478` | `+0,02282` | `occ_slope`, `spd_slope` |
| **G1: Dao động khử dốc** | 3 | `+0,00514` | `+0,00585` | `occ_rstd`, `flow_rstd` |
| **G2: Liên kết đa biến CSD** | 2 | `+0,00423` | `+0,00231` | `flow_occ_decouple` |
| **Độ nhất quán xuyên thành phố:** | **14 / 14 dương** | **Spearman $\rho = 0{,}9956$** | **$p = 1{,}03 \times 10^{-13}$** | **Khớp 100% thứ tự `4` nhóm** |

*Hình 10 (Độ nhất quán Test PFI đủ 14 tín hiệu xuyên thành phố):* [`col_fig10_pfi_cross_city.png`](../reports/figures/col_fig10_pfi_cross_city.png)

Cuối cùng, kiểm toán trọng số chú ý động `GATv2` tầng 2 ($\alpha_{ij}$) trên cả hai mạng lưới (**Hình 11**) xác nhận trực quan cơ chế lan truyền sóng xung kích ngược dòng. Trên `153` điểm nghẽn của `PEMS04` (**Hình 11a**), khi bước vào pha tiền mật độ cao, trọng số chuyển khỏi vòng lặp nội tại `Self` (`0,3910 → 0,3408`) sang các nhánh lân cận có hướng (`60,9% → 65,9%`), dẫn đầu bởi mức tăng **`+22,5%` trên nhánh hạ nguồn dội ngược `Out`** (`0,1817 → 0,2226`; điểm nghẽn #1 `N79` tăng `+45,2%`). Trên `PEMS08`, chú ý `Out` tổng hợp cũng tăng (`0,2401 → 0,2511` trên `40` điểm nghẽn), và tại điểm nghẽn `N22` toàn bộ **`4 / 4` cạnh hạ nguồn `Out`** đồng loạt khuếch đại (`N149: +0,0588`, `N30: +0,0496`, `N52: +0,0402`, `N4: +0,0098`; **Hình 11b**), nâng tỷ trọng `Out` từ `23,8%` lên `39,6%` (`+66,7%` tương đối) trước khi trạng thái mật độ cao bùng phát [15], [16].

*Hình 11 (Dịch chuyển chú ý GATv2 xuyên thành phố: PEMS04 & chi tiết N22):* [`col_fig11_gatv2_attention_cross_city.png`](../reports/figures/col_fig11_gatv2_attention_cross_city.png)

---

## V. Thảo luận, Giới hạn và Kết luận (Discussion, Limitations, and Conclusion)

Nghiên cứu đã trả lời trọn vẹn cả hai câu hỏi nghiên cứu với bằng chứng trực quan và kiểm chứng độc lập xuyên thành phố. Trước hết, tiêu chuẩn nhận diện trạng thái mật độ cao tự hiệu chuẩn từ FHWA (`23 CFR 490.705`) và Biểu đồ Cơ bản ($o_{\text{sat}}: 0{,}1375 \rightarrow 0{,}1025$) khoanh vùng sạch trạng thái mật độ cao và loại `4.752` điểm chạy chậm khi đường vắng. Trả lời **RQ1**, dao động khử dốc, tách cặp CSD đa biến, độ dốc có dấu, chu kỳ thời gian đồng pha và lan truyền đồ thị động `In + Out` là những tín hiệu tiền mật độ cao sắc nét nhất theo thời gian và không gian — nâng `PR-AUC` cảnh báo tuyến tính tới `+31,66%` và `+5,48%` đồng thời loại trừ ngưỡng `Flow` và `Betweenness` tĩnh ($\rho = 0{,}0654$, $p = 0{,}3966$). Trả lời **RQ2**, dưới đánh giá đối xứng *ceteris paribus* trên `ST-GATv2` quy nạp đóng băng, `Full (14)` giảm Tầng 1 `Test Std-MAE` `-8,19%` vs. `Raw` (`-2,17%` vs. `Base`) trên `PEMS08` và `-6,25%` (`-1,38%`) trên tập độc lập `PEMS04`, đồng thời vận hành Tầng 2 cảnh báo nhị phân `Any-step` tại thời điểm $t$ với `Accuracy` `97,6%–99,2%`, `F1` `0,68–0,87` và `Precision` cao nhất trên mọi cửa sổ của cả hai thành phố (`94,3%–96,5%`). Kiểm chứng chẩn đoán khẳng định `14/14` kênh đóng góp dương ($\rho = 0{,}9956$) và chú ý động `GATv2` dịch chuyển nhất quán sang chiều hạ nguồn dội ngược.

Ba giới hạn mở ra hướng phát triển tiếp theo: (1) hàm `L1Loss` đều toàn mạng tối ưu hóa `MAE` và `Precision` cảnh báo (`94,3%–96,5%`) nhưng khiến `Recall` quanh ngưỡng cứng hơi thận trọng, gợi mở hàm mất mát có trọng số theo trạng thái mật độ cao; (2) khác biệt hình thái cao điểm giữa các vùng gây độ lệch tốc độ nhẹ khi chuyển giao *Zero-Shot*, phù hợp áp dụng tinh chỉnh *few-shot*; và (3) khung thời gian ~2 tháng của `PEMS04/08` chưa bao phủ mùa vụ cả năm hay nhật ký sự cố phi chu kỳ, cần kiểm chứng mở rộng trên bộ dữ liệu dài hạn và các kiến trúc Transformer quy mô lớn hơn.

---

## Tài liệu Tham khảo (References)

1. C. Chen, K. Petty, A. Skabardonis, P. Varaiya, and Z. Jia, "Freeway performance measurement system: Mining loop detector data," *Transportation Research Record*, vol. 1748, no. 1, pp. 96–102, 2001.
2. S. Guo, Y. Lin, N. Feng, C. Song, and H. Wan, "Attention based spatial-temporal graph convolutional networks for traffic flow forecasting," in *Proc. AAAI*, vol. 33, no. 01, pp. 922–929, 2019.
3. C. Song, Y. Lin, S. Guo, and H. Wan, "Spatial-temporal synchronous graph convolutional networks: A new framework for spatial-temporal network data forecasting," in *Proc. AAAI*, vol. 34, no. 04, pp. 914–921, 2020.
4. C. Chen, J. Kwon, J. Rice, A. Skabardonis, and P. Varaiya, "Detecting errors and imputing missing data for single-loop surveillance systems," *Transportation Research Record*, vol. 1855, no. 1, pp. 160–167, 2003.
5. Federal Highway Administration (FHWA), "National Performance Management Measures," *Code of Federal Regulations*, Title 23, Part 490 (23 CFR 490.705), U.S. Dept. of Transportation, 2017.
6. C. Chen, A. Skabardonis, and P. Varaiya, "Systematic identification of freeway bottlenecks," *Transportation Research Record*, vol. 1867, no. 1, pp. 46–52, 2004.
7. T. Choe, A. Skabardonis, and P. Varaiya, "Freeway performance measurement system (PeMS): An operational analysis tool," *Transportation Research Record*, vol. 1811, no. 1, pp. 67–75, 2002.
8. M. J. Cassidy and R. L. Bertini, "Some traffic features at freeway bottlenecks," *Transportation Research Part B: Methodological*, vol. 33, no. 1, pp. 25–42, 1999.
9. B. S. Kerner, *The Physics of Traffic: Empirical Freeway Pattern Features, Engineering Applications, and Theory*. Berlin, Heidelberg: Springer, 2004.
10. S. N. Chattopadhyay and A. K. Gupta, "Do multivariate measures anticipate traffic congestion?," *Royal Society Open Science*, vol. 13, no. 5, 252185, 2026.
11. H. J. Payne and S. C. Tignor, "Freeway incident-detection algorithms based on decision trees with states," *Transportation Research Record*, no. 682, pp. 30–37, 1978.
12. B. N. Persaud and F. L. Hall, "Catastrophe theory and patterns in 30-second freeway traffic data—Implications for incident detection," *Transportation Research Part A: General*, vol. 23, no. 2, pp. 103–113, 1989.
13. Z. Shao, Z. Zhang, F. Wang, W. Wei, and Y. Xu, "Spatial-temporal identity: A simple yet effective baseline for multivariate time series forecasting," in *Proc. ACM CIKM*, pp. 4454–4458, 2022.
14. D. Li, B. Fu, Y. Wang, G. Lu, Y. Berezin, H. E. Stanley, and S. Havlin, "Percolation transition in dynamical traffic network with evolving critical bottlenecks," *Proc. Natl. Acad. Sci. (PNAS)*, vol. 112, no. 3, pp. 669–672, 2015.
15. Y. Li, R. Yu, C. Shahabi, and Y. Liu, "Diffusion convolutional recurrent neural network: Data-driven traffic forecasting," in *Proc. ICLR*, 2018.
16. J. Jiang, C. Han, W. X. Zhao, and J. Wang, "PDFormer: Propagation delay-aware dynamic long-range transformer for traffic flow prediction," in *Proc. AAAI*, vol. 37, no. 4, pp. 4365–4373, 2023.
17. J. Wang, J. Jiang, W. Jiang, C. Li, and W. X. Zhao, "LibCity: An open library for traffic prediction," in *Proc. ACM SIGSPATIAL*, pp. 145–148, 2021.
18. Z. Shao et al., "Exploring progress in multivariate time series forecasting: Comprehensive benchmarking and heterogeneity analysis," *IEEE Trans. Knowl. Data Eng.*, vol. 37, no. 1, pp. 291–305, 2025.
19. W. L. Hamilton, R. Ying, and J. Leskovec, "Inductive representation learning on large graphs," in *Adv. Neural Inf. Process. Syst. (NIPS)*, vol. 30, 2017.
20. P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio, "Graph attention networks," in *Proc. ICLR*, 2018.
21. C. Zhang, J. J. Q. Yu, and Y. Liu, "Spatial-temporal graph attention networks: A deep learning approach for traffic forecasting," *IEEE Access*, vol. 7, pp. 166246–166256, 2019.
22. S. Brody, U. Alon, and E. Yahav, "How attentive are graph attention networks?," in *Proc. ICLR*, 2022.
23. Z. Liu, F. Ding, Y. Dai, L. Li, T. Chen, and H. Tan, "Spatial-temporal graph convolution network model with traffic fundamental diagram information informed for network traffic flow prediction," *Expert Systems with Applications*, vol. 249, 123543, 2024.
