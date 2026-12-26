# V3: mục tiêu cải thiện và đối chiếu độc lập

Ghi trước khi chấm tập test mới. Giữ nguyên toàn bộ V1/V2 và dữ liệu đã đánh giá trong thư mục gốc.

## Mục tiêu

Mục tiêu chính: cải thiện F1 lớp có lỗ hổng so với V2 được huấn luyện lại cùng dữ liệu và TextCNN thích nghi từ kiến trúc Kim (EMNLP 2014). Mục tiêu phụ: giảm báo nhầm tại ngưỡng chọn theo recall validation tối thiểu 90%, và đo chi phí dự đoán trên cùng máy. Không bảo đảm mọi mục tiêu đều đạt; báo cả kết quả thua.

Bài Assal 2025 là nghiên cứu phỏng vấn, không có thuật toán detector hoặc điểm F1 để vượt. TextCNN là đối chứng kỹ thuật dựa trên bài báo khác, không thay thế định danh bài Assal. Chỉ được kết luận vượt bản đối chứng thực thi trên benchmark này, không tuyên bố vượt điểm nguyên bản của bài báo trên dữ liệu khác.

## Dữ liệu mới

OWASP Benchmark Java 1.1 final, pin commit da9dbaa896039f9220d6e15ee0efaddb5a479a04, nguồn chính thức. Bộ này chưa dùng để train/tune/test V1/V2. Trước khi chia: loại mã chuẩn hóa trùng/mâu thuẫn, tạo fingerprint cây cú pháp của method doPost và helper (bỏ tên biến, giá trị literal, comment, annotation; giữ tên API gọi). Loại các nhóm mới có fingerprint trùng với bộ OWASP 1.2 đã dùng. Kiểm tra thêm hash mã chuẩn hóa với tất cả dữ liệu Java cũ.

Chia group-disjoint xấp xỉ 60/20/20 bằng seed 777. Tập test cố định, chỉ mở để chấm sau khi model và threshold đã đóng băng. Chỉ train và validation được dùng phát triển. Dữ liệu Java cũ có thể dùng bổ sung train, sau khi loại mọi template/clone giao với validation/test mới. Đơn vị OWASP là file testcase giữ helper, không đánh đồng thành method Juliet.

## Model

- TextCNN: embedding 48, kernels 3/4/5, 48 kênh, dropout .3; khởi tạo ngẫu nhiên, huấn luyện tối đa 8 epoch, chọn epoch theo validation; cửa sổ 512 token đầu/cuối. Đây là bản thích nghi, không tái lập đầy đủ embedding tiền huấn luyện của Kim.
- Token LR và character SVM: cùng dữ liệu và quy tắc chọn threshold; C trong .25/1/4.
- V2: feature-fusion LR như phiên bản cũ, được train lại cùng split, C trong .25/1/4; tách biệt với V2 đã freeze trước đó.
- V3 SemFlow: AST node/path/API features kết hợp đặc trưng def-use và phân tích taint hữu hạn có xét ghi đè biến, literal, điều kiện hằng, sanitizer theo ngữ cảnh và helper nội bộ. Đây là abstract interpreter có giới hạn, không sound/complete cho toàn Java. Học classifier từ nhãn train, dùng validation để chọn cấu hình. Có ablation bỏ nhánh semantic flow.

Seed huấn luyện 42, 123, 2026 trên cùng split cố định. Nếu cần tối ưu runtime, phần TF-IDF/AST không ngẫu nhiên có thể tái sử dụng, còn learner và CNN ghi seed riêng. Không thay thuật toán/ngưỡng sau khi xem test. Mọi sửa lỗi implementation phải chứng minh bằng unit test và ghi lại trước chấm test, không dựa vào dự đoán sai test.

## Kết luận và kiểm chứng

Lưu lịch sử validation, hash source và lựa chọn frozen trước test. Chấm cùng testcase cho tất cả model. Báo F1, precision/recall, PR-AUC, FPR, MCC, confusion matrix và latency. Khoảng tin cậy paired group bootstrap trên các nhóm test; so sánh theo từng seed và trung bình điểm ba seed theo quy tắc được chốt trên validation. Không gọi là ưu thế rõ nếu CI chênh lệch chứa 0. Không đổi dataset/tiêu chí để che một kết quả không đạt.
