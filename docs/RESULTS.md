# Kết quả thực nghiệm cuối kỳ

Đã hoàn tất ma trận chính.
Có 90 kết quả model/dataset/seed (gồm 9 đối chứng cố định) và 18 phép chuyển dataset.

Trong 9 phép so sánh theo seed, có 0 khoảng bootstrap 95% hoàn toàn dương và 1 khoảng hoàn toàn âm. Chưa có bằng chứng V2 vượt baseline ổn định; các khoảng này chưa hiệu chỉnh cho nhiều phép so sánh.

juliet: V2 F1 trung bình 0.9026; baseline có F1 test trung bình cao nhất là Character SVM (0.8999). Chênh lệch mô tả +0.0027. Đây là tóm tắt sau đánh giá, không phải tiêu chí chọn model.
owasp: V2 F1 trung bình 0.9794; baseline có F1 test trung bình cao nhất là Character SVM (0.9761). Chênh lệch mô tả +0.0033. Đây là tóm tắt sau đánh giá, không phải tiêu chí chọn model.
devign: V2 F1 trung bình 0.6127; baseline có F1 test trung bình cao nhất là Token LR (0.6149). Chênh lệch mô tả -0.0022. Đây là tóm tắt sau đánh giá, không phải tiêu chí chọn model.

Các kết luận trên là mô tả test đã chạy; xem khoảng tin cậy theo nhóm trước khi khẳng định tốt hơn.

Báo cáo đầy đủ: [report.html](../results/report.html). Bảng số: [summary.csv](../results/summary.csv).

Không có kết luận vượt CodeBERT, Devign GNN hoặc tái lập toàn bộ bài báo Assal et al.