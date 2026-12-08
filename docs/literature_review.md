# Tổng hợp Văn học Khoa học & Bản đồ Trích dẫn Dự án (`docs/literature_review.md`)

Tài liệu này tổng hợp trọn vẹn **bộ tài liệu tham khảo chính thức** sử dụng cho lộ trình 5 notebook (`NB01 – NB05`) và bài báo cuối kỳ chuẩn IEEE ($\approx 3.000$ từ) của đề tài (*Asymmetric Quantile Spatio-Temporal Graph Forecasting with Self-Calibrated Thresholding for Freeway High-Density Early Warning*).

---

## 1. Bản đồ Ánh xạ Trích dẫn theo Từng Notebook & Mục Bài báo IEEE

| Phạm vi sử dụng | Vai trò trong dự án | Tài liệu trích dẫn trực tiếp |
| :--- | :--- | :--- |
| **`NB01`** *(Mục 1–4)* | Nguồn gốc hệ thống vòng từ Caltrans PeMS (5 phút) và chuẩn hóa 4 tập `PEMS03/04/07/08` (chọn `PEMS08` / `PEMS04` đủ 3 biến). | **Chen et al. (2001)**; **Guo et al. (2019 — ASTGCN)**; **Song et al. (2020 — STSGCN)** |
| **`NB02`** *(Phần 2–5, `src/cleaning.py`)* | Chẩn đoán 4 chỉ số ngày ($S_1 \dots S_4$) và phục hồi thuần bằng **hồi quy tuyến tính cặp trạm lân cận** ($K = 5$, trọng số $R^2$). | **Chen et al. (2003)** |
| **`NB03` — Phần EDA & `STID`** | Chu kỳ thời gian ngày/tuần (`tod/dow` dạng `sin/cos`) phản ánh nhịp cầu giao thông lặp lại. | **Shao et al. (CIKM 2022 — `STID`)** |
| **`NB03` — Công thức Ngưỡng (`RQ1`)** | Tự hiệu chuẩn ngưỡng `< 60%` tốc độ tự do ($v_{\mathrm{hd}} = 0{,}60\,v_{\mathrm{ff}}$), đối chiếu `~40 mph` PeMS, ước lượng ngưỡng bão hòa $o_{\mathrm{sat}}$ (`90% Q_max`), loại trừ `Flow` do *Capacity Drop*, và lọc độ bền sự kiện $D_{\min}$ (10–15 phút). | **FHWA (23 CFR Part 490)**; **Chen et al. (2004)**; **Choe et al. (2002) & HCM**; **Cassidy & Bertini (1999)**; **Kerner (2004)**; **Lorenz & Elefteriadou (2001)**; **Brilon & Zurlinden (2003)**; **Kidando et al. (2019)** |
| **`NB04` & `NB05` (`RQ2`)** | Chuẩn hóa chia thời gian `60 / 20 / 20`, cửa sổ `12 -> 12` bước trên `PEMS04/08`; thiết kế ma trận 6 mô hình quy nạp (`GRU-Only`, **`BiDiff-GRU`** với khuếch tán hai chiều $\mathbf{P}_f, \mathbf{P}_b$, và chuẩn công nghiệp **`GBDT-2Way`**); hàm mất mát phân vị bất đối xứng **`Asymmetric Pinball Loss (P10/P90)`**; đối chứng bài toán cảnh báo sớm tắc nghẽn cao tốc. | **LibCity (Wang et al., 2021)**; **BasicTS (Shao et al., TKDE 2025)**; **DCRNN (Li et al., ICLR 2018)**; **Graph WaveNet (Wu et al., IJCAI 2019)**; **GraphSAGE (Hamilton et al., 2017)**; **Koenker & Bassett (Econometrica, 1978)**; **Ma et al. (PLOS ONE, 2015)**; **Filipovska & Mahmassani (TRR, 2020)**; **Kumar & Raubal (TR Part C, 2021)** |
| **Bài báo IEEE** *(Related Work)* | Định vị đóng góp riêng so với các công trình STGNN tích hợp Biểu đồ Cơ bản và dự báo phân vị xác suất (`CRPS / Pinball`) gần đây trên `PEMS04/08`. | **FD-Informed STGCN (Liu et al., ESWA 2024)**; **Qian et al. (2023 — Adaptive Uncertainty, arXiv:2303.09072)**; **Spatio-Temporal Quantile Curriculum (arXiv:2409.10672)**; **RIPCN (arXiv:2512.16335)** |

---

## 2. Danh mục Tài liệu Tham khảo Chuẩn IEEE

1. C. Chen, K. Petty, A. Skabardonis, P. Varaiya, and Z. Jia, "Freeway performance measurement system: Mining loop detector data," *Transp. Res. Rec.*, vol. 1748, no. 1, pp. 96–102, 2001.
2. S. Guo, Y. Lin, N. Feng, C. Song, and H. Wan, "Attention based spatial-temporal graph convolutional networks for traffic flow forecasting," in *Proc. AAAI*, vol. 33, no. 01, pp. 922–929, 2019.
3. C. Song, Y. Lin, S. Guo, and H. Wan, "Spatial-temporal synchronous graph convolutional networks: A new framework for spatial-temporal network data forecasting," in *Proc. AAAI*, vol. 34, no. 04, pp. 914–921, 2020.
4. C. Chen, J. Kwon, J. Rice, A. Skabardonis, and P. Varaiya, "Detecting errors and imputing missing data for single-loop surveillance systems," *Transp. Res. Rec.*, vol. 1855, no. 1, pp. 160–167, 2003.
5. Federal Highway Administration (FHWA), "National Performance Management Measures," *Code of Federal Regulations*, Title 23, Part 490 (23 CFR 490.705), U.S. Dept. of Transportation, 2017.
6. C. Chen, A. Skabardonis, and P. Varaiya, "Systematic identification of freeway bottlenecks," *Transp. Res. Rec.*, vol. 1867, pp. 46–52, 2004.
7. T. Choe, A. Skabardonis, and P. Varaiya, "Freeway performance measurement system (PeMS): An operational analysis tool," *Transp. Res. Rec.*, vol. 1811, no. 1, pp. 67–75, 2002.
8. M. J. Cassidy and R. L. Bertini, "Some traffic features at freeway bottlenecks," *Transp. Res. Part B: Methodol.*, vol. 33, no. 1, pp. 25–42, 1999.
9. B. S. Kerner, *The Physics of Traffic: Empirical Freeway Pattern Features, Engineering Applications, and Theory*. Berlin, Heidelberg: Springer, 2004.
10. M. R. Lorenz and L. Elefteriadou, "Defining freeway capacity as function of breakdown probability," *Transp. Res. Rec.*, vol. 1776, no. 1, pp. 43–51, 2001.
11. W. Brilon and H. Zurlinden, "Überlastungswahrscheinlichkeiten und Verkehrsleistung als Bemessungskriterium für Straßenverkehrsanlagen," *Forschung Straßenbau und Straßenverkehrstechnik*, no. 870, 2003.
12. E. Kidando, R. Moses, T. Sando, and E. E. Ozguven, "An evaluation of stochasticity in freeway breakdown using Bayesian models," *Transp. Res. Part C: Emerg. Technol.*, vol. 106, pp. 120–134, 2019.
13. Z. Shao, Z. Zhang, F. Wang, W. Wei, and Y. Xu, "Spatial-temporal identity: A simple yet effective baseline for multivariate time series forecasting," in *Proc. ACM CIKM*, pp. 4454–4458, 2022.
14. Z. Wu, S. Pan, G. Long, J. Jiang, and C. Zhang, "Graph WaveNet for deep spatial-temporal graph modeling," in *Proc. IJCAI*, pp. 1907–1913, 2019.
15. Y. Li, R. Yu, C. Shahabi, and Y. Liu, "Diffusion convolutional recurrent neural network: Data-driven traffic forecasting," in *Proc. ICLR*, 2018.
16. W. L. Hamilton, R. Ying, and J. Leskovec, "Inductive representation learning on large graphs," in *Adv. Neural Inf. Process. Syst. (NIPS)*, vol. 30, 2017.
17. R. Koenker and G. Bassett, "Regression quantiles," *Econometrica*, vol. 46, no. 1, pp. 33–50, 1978.
18. X. Ma, H. Yu, Y. Wang, and Y. Wang, "Large-scale transportation network congestion evolution prediction using deep learning theory," *PLOS ONE*, vol. 10, no. 3, e0119044, 2015.
19. M. Filipovska and H. S. Mahmassani, "Traffic flow breakdown prediction using machine learning approaches," *Transp. Res. Rec.*, vol. 2674, no. 10, pp. 560–570, 2020.
20. N. Kumar and M. Raubal, "Applications of deep learning in traffic congestion detection, prediction, and alleviation: A survey," *Transp. Res. Part C: Emerg. Technol.*, vol. 133, 103432, 2021.
21. J. Wang, J. Jiang, W. Jiang, C. Li, and W. X. Zhao, "LibCity: An open library for traffic prediction," in *Proc. ACM SIGSPATIAL*, pp. 145–148, 2021.
22. Z. Shao et al., "Exploring progress in multivariate time series forecasting: Comprehensive benchmarking and heterogeneity analysis," *IEEE Trans. Knowl. Data Eng.*, vol. 37, no. 1, pp. 291–305, 2025.
23. Z. Liu, F. Ding, Y. Dai, L. Li, T. Chen, and H. Tan, "Spatial-temporal graph convolution network model with traffic fundamental diagram information informed for network traffic flow prediction," *Expert Syst. Appl.*, vol. 249, 123543, 2024.
24. W. Qian, D. Zhang, S. Zhao, and K. Zheng, "Adaptive modeling of uncertainties for traffic forecasting," *arXiv preprint arXiv:2303.09072*, 2023.
25. Y. Liu et al., "Enhancing spatio-temporal quantile forecasting with curriculum learning," *arXiv preprint arXiv:2409.10672*, 2024.
26. Z. Chen et al., "RIPCN: A road impedance principal component network for probabilistic traffic flow forecasting," *arXiv preprint arXiv:2512.16335*, 2025.

---

## 3. Rà soát Khoảng trống Đóng góp Thực tế trên `PEMS04/PEMS08`

* **Đã có trên `PEMS04/PEMS08`:** Hồi quy phân vị (*Pinball Loss*) đã được áp dụng trong nhánh **dự báo xác suất lưu lượng / tốc độ** nhằm ước lượng khoảng tin cậy (`CRPS`, `PICP`, `MPIW`) như `arXiv:2303.09072`, `arXiv:2409.10672`, `arXiv:2512.16335`.
* **Chưa có (Khoảng trống của đề tài):** Các công trình trên chỉ đo sai số phân phối liên tục (`CRPS / MAE`), **chưa ghép nối** bộ dự báo phân vị bất đối xứng song kênh (`Speed P10` + `Occupancy P90`) với **ngưỡng Biểu đồ Cơ bản tự hiệu chuẩn** $(v_{\mathrm{hd}}, o_{\mathrm{sat}}, D_{\min})$ để giải bài toán **cảnh báo sớm khởi phát mật độ cao** theo chuẩn ITS (`Episode DR%`, `FAR%`, `Mean Lead-Time`) kèm kiểm chứng **chuyển giao Zero-Shot (`0` epoch) xuyên thành phố `PEMS08 -> PEMS04`**. Ngược lại, các bài toán dự báo vỡ dòng ITS (như *Filipovska & Mahmassani, 2020*; *Ma et al., 2015*) sử dụng dữ liệu cao tốc cục bộ với ngưỡng cố định và không đánh giá chuyển giao đồ thị *Zero-Shot* trên `PEMS04/PEMS08`.
