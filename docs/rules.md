# Quy chuẩn & Kinh nghiệm Vận hành Dự án (`docs/rules.md`)

Tài liệu này tổng hợp toàn bộ các quy tắc bắt buộc trong quá trình triển khai các Notebook `01 – 05` của dự án. Mọi phiên làm việc **phải tuân thủ nghiêm ngặt** các quy tắc dưới đây để đảm bảo tính khoa học, mạch lạc và chặt chẽ từ khâu làm sạch dữ liệu tới mô hình hóa và viết báo cáo.

---

## 1. Kỷ luật Bằng chứng, Số liệu & Ngưỡng Tham số

1. **Không dùng con số tùy tiện / không có cơ sở dữ liệu:**
   * Tuyệt đối không đặt các ngưỡng cắt theo cảm tính nếu chưa chứng minh bằng phân phối thực tế hoặc quy chuẩn có căn cứ (ví dụ: ở `NB03`, tự hiệu chuẩn ngưỡng mật độ cao theo quy chuẩn **FHWA `< 60%` FFS**, đỉnh Biểu đồ cơ bản và quy tắc bảo toàn $\ge 95\%$ thời lượng cho độ bền $D_{\min}$).
   * Với mọi tham số hoặc ngưỡng quy ước/thực nghiệm, bắt buộc phải **chứng minh nguồn gốc và kiểm định độ nhạy (*Sensitivity Analysis*)** trước khi sử dụng.

2. **Chốt đồng thời các biến liên quan — Flow một chiều, không lặp lại so sánh thừa:**
   * Khi hiện tượng cần nhận diện từ nhiều biến đo lường (`Flow`, `Occupancy`, `Speed`), phải **xét đồng thời cả 3 biến để chốt định nghĩa chuẩn** (ví dụ `NB03` chốt $v < v_{\mathrm{hd}} \land o \ge o_{\mathrm{sat}}$ với độ bền $\ge D_{\min}$ bước), giải thích rõ vai trò của từng biến (kể cả lý do loại `Flow` do *Capacity Drop*).
   * Từ các mục phía sau định nghĩa chuẩn đó trở đi, **áp dụng nhất quán duy nhất tiêu chí vừa chốt**, không quay lại so sánh rườm rà với ngưỡng đã loại bỏ.

3. **Tách rõ quần thể khi tính tham số:**
   * Không gộp lẫn nhóm trạm sạch và nhóm trạm lỗi khi tính phân vị nền. Mọi tham số thực nghiệm phải ghi rõ **lấy trên tập con nào** (ví dụ `NB02`: tính phân vị trên nhóm trạm sạch; `NB04–05`: hiệu chuẩn ngưỡng và scaler thuần trên `Train 60%`).

4. **Khớp 100% số liệu thực tế & Trung thực với giới hạn thống kê:**
   * Mọi con số đưa vào Markdown, biểu đồ hoặc báo cáo phải lấy **trực tiếp từ `stdout` hoặc bảng `display(df)` của lần chạy gần nhất** sau lần chỉnh sửa cuối cùng.
   * Không phóng đại kết quả (*no overclaiming*): sử dụng ngôn từ thận trọng, khách quan theo phạm vi bằng chứng dữ liệu; nêu rõ cả ưu điểm lẫn hạn chế (như đánh đổi `Episode DR%` và `FAR%`, hay giới hạn phát hiện sự cố đột ngột).
   * **Nguyên tắc Tuyến tính Nhân quả Nội bộ (*No Forward-Leaking Across Sections* — BẮT BUỘC):** Phần trước tuyệt đối **KHÔNG được sử dụng, vẽ trong biểu đồ, ghi trong bảng hay nhắc trước** bất kỳ khái niệm, ngưỡng hoặc kết quả nào chỉ được định nghĩa/kiểm chứng ở phần sau (ví dụ: ở `NB03`, phần EDA đầu tiên không dùng nhãn mật độ cao của phần công thức phía sau; `NB01–NB03` không nhắc trước tên mô hình hay hàm mất mát của `NB04`). Toàn bộ notebook phải đi theo **một mạch tuyến tính chặt chẽ từ trên xuống dưới**.

5. **Chốt dứt khoát tham số & mốc bàn giao ở cuối mỗi bước:**
   * Cuối mỗi Notebook phải tổng kết rõ các tham số đã chốt, định nghĩa nhãn và đầu ra bàn giao sang bước kế tiếp.

---

## 2. Văn phong Kể chuyện Khoa học & Quy chuẩn Trình bày Notebook

1. **Khối mở đầu chuẩn & không lặp phạm vi dữ liệu:**
   * Mỗi notebook bắt đầu bằng tiêu đề `# XX. ...` và **một khối tóm tắt mở đầu gọn** gồm 4 ý: *Bối cảnh*, *Phạm vi dữ liệu* (nêu **một lần duy nhất** nguyên tắc chỉ hiệu chuẩn trên `Train 60%` / `0%` rò rỉ), *Mục tiêu* và *Đầu ra*.
   * Không lặp đi lặp lại các cụm ngữ cảnh như `(thuần trên Train 60%)` hay `(Train 60%)` trong tiêu đề từng mục lớn, tiêu đề phụ hoặc đoạn mở đầu của từng mục con.

2. **Mạch kể chuyện Hỏi – Đáp mở (*Open Question-Driven Flow*):**
   * Đầu mỗi mục chỉ đặt **một câu hỏi mở** ngắn gọn (in nghiêng), tuyệt đối không tiết lộ trước tên công thức, tên quy tắc hay tên mô hình sẽ dùng để trả lời.
   * Cuối mỗi khối `> **Nhận xét:**` kết bằng **`> **Câu hỏi nghi vấn tiếp theo:**`** đặt vấn đề tự nhiên, rộng và hợp logic để dẫn sang mục hoặc notebook kế tiếp.
   * Các notebook khám phá, làm sạch và xây dựng ngưỡng (`01–03`) **không nêu trước tên kiến trúc học sâu hoặc hàm mất mát cụ thể** của bước mô hình hóa (`04–05`).

3. **Trình bày cơ sở lý thuyết, công thức & ký hiệu:**
   * Trước khi viết công thức, trình bày ngắn gọn cơ sở lý thuyết kèm trích dẫn học thuật đã kiểm chứng theo đúng thứ tự các biến xuất hiện (ví dụ: `Speed` $\rightarrow$ `Occupancy` $\rightarrow$ `Flow`).
   * Ngay dưới mọi công thức toán, bắt buộc **giải thích ngắn từng ký hiệu** và ý nghĩa trực quan của biến trung gian (như vai trò của $\tilde{Q}(o)$ khi tìm $o_{\mathrm{sat}}$).
   * Tách bạch trung thực giữa **nguyên tắc kế thừa từ văn học** và **quy tắc tự hiệu chuẩn do đề tài đề xuất**.

4. **Văn phong báo cáo khoa học bằng tiếng Việt:**
   * Khách quan, súc tích, dễ hiểu nhưng chặt chẽ; **tuyệt đối không sử dụng emoji hay biểu tượng trang trí**.
   * Trong các khối `> **Nhận xét (...):**`, mỗi gạch đầu dòng tập trung một phát hiện chính, mở đầu bằng **cụm từ khóa in đậm** và đi kèm số liệu khớp `100%` bảng/biểu đồ.
   * Khi lần đầu xuất hiện một khái niệm/thước đo (`Capacity Drop`, `Pinball Loss`, `Episode DR%`, `FAR%`, `Lead-Time`), phải **diễn giải trực quan bằng ngôn ngữ dễ hiểu** ngay tại vị trí xuất hiện.

---

## 3. Quy chuẩn Trình bày Thông thoáng (Markdown, Code & Biểu đồ)

1. **Định dạng khối `Nhận xét`:**
   * Tiêu đề `> **Nhận xét (...):**` đứng riêng một dòng, ngay sau đó **bắt buộc có 1 dòng `>` trống** rồi mới xuống nội dung.
   * Giữa các gạch đầu dòng dài trong khối blockquote có 1 dòng `>` trống để thoáng mắt.

2. **Danh sách, LaTeX & Mã nguồn tối giản:**
   * Danh sách đánh số (`1.`, `2.`, `3.`, ...) mỗi ý đứng một dòng riêng, có dòng trống ngăn cách giữa các đoạn dài.
   * Công thức toán LaTeX viết chuẩn (`bad_latex == []`), dùng dấu backtick `` ` `` cho tên biến, chỉ số và đường dẫn file.
   * Đưa các hàm tính bảng và vẽ biểu đồ lặp lại vào mô-đun `src/`; giữ mỗi cell code trong notebook gọn nhẹ (`5–15` dòng) để mạch phân tích không bị loãng.

3. **Biểu đồ minh họa & Trực quan hóa Đồ thị:**
   * Mọi biểu đồ phải **hiển thị trực tiếp ngay trong cell của notebook** (`plt.show()` trước `plt.close(fig)`) đồng thời lưu PNG `300 DPI` tại `outputs/figures/nbXX_*.png`.
   * Không vẽ đường hồi quy tuyến tính lên các quan hệ vật lý phi tuyến (như `Flow – Occupancy`, `Speed – Occupancy`); ưu tiên đường xu hướng thực nghiệm ($\tilde{Q}(o)$, $\bar{v}(o)$).
   * Trong bài toán đồ thị giao thông, phần EDA cần bổ sung trực quan hóa **cấu trúc đồ thị cảm biến có hướng** tô màu theo cường độ mật độ cao để thể hiện tính tụ cụm theo hành lang và dẫn tự nhiên sang bước mô hình hóa đồ thị.
   * Sau khi xuất biểu đồ, kiểm tra trực quan để chắc chắn nhãn chữ, chú giải (`legend`) và tiêu đề không đè lên dữ liệu hoặc bị cắt mép.

---

## 4. Kỷ luật Kỹ thuật, Môi trường & Kiểm chứng

1. **Ngăn xếp công nghệ thống nhất:**
   * Môi trường ảo `.venv` (`Python 3.12`), sử dụng **`PyTorch`** cho các mô hình học sâu, kết hợp `NumPy`, `Pandas`, `SciPy`, `Scikit-learn`, `NetworkX`, `Matplotlib`, `Seaborn`, và cố định `SEED = 42`.

2. **Mã nguồn Notebook sạch, bảng HTML đẹp & Chạy được qua CLI:**
   * Giữ code gọn nhẹ, rõ ràng; hiển thị bảng `DataFrame` bằng `display(df)`.
   * Khi chạy kiểm chứng tự động qua CLI Python thuần (`exec()`), script kiểm tra tự truyền `IPython.display.display` vào namespace thực thi.

3. **Quy trình tự kiểm chứng bắt buộc sau lần sửa cuối:**
   * Chạy toàn bộ cell code của notebook bằng `.venv\Scripts\python.exe` với `matplotlib.use('Agg')` (kèm `display` trong namespace).
   * Kiểm tra tự động: tất cả liên kết nội bộ hợp lệ (`links_ok == True`), không lỗi LaTeX (`bad_latex == []`), không `Nhận xét:` dính dòng (`inline_nx == 0`), không lọt từ khóa cài cứng ở bước chưa tới (`locks == []`), `emoji_count == 0`.

---

## 5. Tổ chức Dữ liệu & Quy trình Làm việc

1. **Quản lý dữ liệu không đẩy lên GitHub:**
   * Toàn bộ dữ liệu thô (`datasets/data/`) và dữ liệu đã làm sạch (`datasets/cleaned/`) nằm trong `datasets/` để `.gitignore` tự động bỏ qua.
   * Các tệp trung gian dùng cho báo cáo và đối chiếu (`outputs/figures/*.png`, `outputs/*.csv`) và báo cáo Markdown (`docs/*.md`) được quản lý bằng Git.

2. **Không tự ý `git commit` / `git push`:**
   * Hoàn thành, kiểm chứng đầy đủ mọi tệp và báo cáo kết quả cho người dùng kiểm tra trước khi thực hiện thao tác Git.
