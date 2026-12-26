# Giao thức thực nghiệm cuối kỳ

## Câu hỏi nghiên cứu

1. DT074-MultiView có cải thiện F1/PR-AUC so với các baseline được chạy trên cùng phần test?
2. Khác biệt có ổn định qua ba cách chia theo nhóm và khoảng tin cậy bootstrap theo nhóm?
3. Mô hình đã huấn luyện trên một dataset, giữ nguyên ngưỡng, có chuyển sang dataset khác được không?
4. Kết quả thay đổi thế nào khi bỏ nhánh ký tự/đặc trưng bảo mật (V1), đổi tên biến cục bộ hoặc đổi khoảng trắng?

## Đơn vị và phạm vi

Chỉ nghiên cứu phân loại nhị phân source code, không dự đoán CVSS hoặc quyết định phát hành thay policy P2. Nhãn dữ liệu là ground truth công bố, có thể chứa sai sót. Không đưa `CWE`, tên file, tên nhóm, nhãn, commit, split hoặc tên testcase vào vector đặc trưng.

Tiền xử lý loại comment mà giữ string literal, chuẩn hóa chữ ký hàm đầu vào và các marker good/bad. Chuẩn hóa chữ ký che cả khác biệt public/private thường đi kèm nhãn Juliet. Phương thức good chỉ gọi helper không được coi là mẫu âm độc lập. Juliet không có ngữ cảnh class/field đầy đủ, OWASP giữ file và helper: đây là hạn chế của phép chuyển giữa hai nguồn.

## Chia dữ liệu

Seed 42, 123 và 2026, tỷ lệ xấp xỉ 60/20/20 bằng StratifiedGroupKFold. Nhóm Juliet theo họ source/sink (các flow 01–03 cùng nhóm), Devign theo project+commit. Hợp nhất thêm các nhóm có template trùng sau khi trừu tượng hóa literal. OWASP nhóm theo template. Không có group, mã chuẩn hóa trùng hay template trùng giữa train/validation/test. Loại mọi hash mã chuẩn hóa có hai nhãn mâu thuẫn và ghi số lượng vào manifest.

Không tuyên bố không còn mọi near-duplicate: thuật toán kiểm tra exact/template là hữu hạn, không phải chứng minh độc lập ngữ nghĩa. Seed chia lại không tạo ra ba dataset độc lập, vì các phần test có thể giao nhau giữa seed.

## Huấn luyện và cải tiến

Vectorizer, scaler, vocabulary và RBF chỉ fit train. Baseline tuyến tính có C trong {0,25; 1; 4}; NB có alpha {0,1; 1; 5}; cây có depth {8; 16; không giới hạn}. Ngưỡng chọn theo F1 validation trên 61 giá trị từ 0,05 đến 0,95. TextCNN: embedding 48, ba kernel 3/4/5 với 48 kênh, dropout 0,3, tối đa 5 epoch; chọn epoch theo validation; lấy đầu+cuối tổng 256 token.

V1: token TF-IDF + đặc trưng bảo mật, Logistic Regression có trọng số lớp. V2: thêm character TF-IDF, đặc trưng RBF và học trọng số tuyến tính ở tầng đặc trưng. Sau đó tìm convex late fusion của fused LR, character SVM, cây và CNN trên validation. Fused LR luôn có trọng số ít nhất 0,25. Đây là tìm kiếm hữu hạn và có lịch sử, không lặp vô hạn cho đến khi test đẹp. Chi phí chọn V2 nhiều hơn baseline riêng lẻ; báo cáo điều này thay vì coi ngân sách tìm kiếm như nhau.

Lưu lựa chọn trước khi chấm test. Sau khi xem test chỉ báo cáo, không dùng nó để đổi kiến trúc/ngưỡng. Muốn vòng phát triển tiếp theo cần validation mới và final test chưa dùng.

## Đánh giá

F1 lớp lỗ hổng là chỉ số chính; kèm precision, recall, accuracy, balanced accuracy, MCC, ROC-AUC, PR-AUC, false-positive rate và TP/FP/TN/FN. Baseline tham chiếu cho khoảng tin cậy chọn theo F1 validation. Group bootstrap 400 lần cho chênh lệch F1 trên cặp dự đoán cùng test. McNemar theo mẫu chỉ là bổ sung vì giả định mẫu độc lập có thể không đúng.

Báo cáo thêm đối chứng luôn dự đoán lớp có lỗ hổng (không train, không tune) để nhận diện F1 cao do prevalence/recall. Chỉ số của đối chứng này tính lại từ cùng test sau khi model đã đóng băng, lưu `sanity_baselines.csv`. Nó không tham gia lựa chọn model hoặc ngưỡng. Bảng paired comparison ban đầu tham chiếu baseline học máy được chọn trên validation, còn bảng so sánh tổng thể có thêm đối chứng cố định này.

Chuyển dataset: train/validation chỉ từ nguồn; ngưỡng giữ nguyên; loại mẫu test đích trùng hash/template với train/validation nguồn. Không dùng nhãn test đích để căn chỉnh. Báo riêng chuyển miền Java/C và thay đổi đơn vị method/file/function. Các tỷ lệ dương khác nhau làm F1 và PR-AUC không thể so ngang đơn giản.

Kiểm tra robustness không dùng nhãn để sửa code; khoảng trắng được normalize giống train. Đổi tên biến là biến đổi heuristic, không có kiểm chứng biên dịch tương đương, nên chỉ là stress test từ vựng.

## Điều kiện kết luận

Không gọi là tốt hơn chắc chắn nếu khoảng tin cậy chênh lệch F1 chứa 0. Không so trực tiếp F1 50% của 8 unit giữa kỳ với dataset lớn/chia mới. Không nhận kết quả công bố của model không chạy làm điểm benchmark của máy này. Giữ mọi kết quả thua và lỗi chạy.

## Phân tích ngưỡng bổ sung

Sau khi thực nghiệm chính cho thấy FPR Devign cao, bổ sung `scripts/operating_points.py`. Đây là phân tích exploratory hậu nghiệm, không phải thay đổi mô hình hoặc bằng chứng xác nhận độc lập. Với mỗi model V2 đã đóng băng, chọn threshold có recall validation lớn nhất sao cho FPR validation không vượt 5%, 10% hoặc 20%; sau đó đánh giá lại dự đoán test đã lưu. Không dùng nhãn test để chọn threshold, không thay primary metrics hoặc checkpoint. Mục tiêu FPR validation có thể không đạt trên test do distribution shift. Muốn kết luận triển khai cần tập test độc lập mới.

## Kiểm tra robustness cuối cùng

Input train đã là code chuẩn hóa. Script train có một hàng chẩn đoán định dạng áp lại cả bước chuẩn hóa source lên code đã chuẩn hóa; với file OWASP nhiều method, thao tác này có thể đổi tên chữ ký helper kế tiếp. Vì vậy hàng đó không dùng trong báo cáo cuối. `scripts/validate_robustness.py` kiểm tra trực tiếp việc chèn/xóa khoảng trắng tạo lại input canonical byte-identical, tái dùng đúng dự đoán gốc và lưu `robustness_validated.csv`. Hàng diagnostic cũ được giữ để truy vết. Kết quả đổi tên biến không bị thay đổi.
