# DT074 MultiView

## Mục đích

Mô hình thử nghiệm phân loại lỗ hổng mã nguồn cho phần cuối kỳ học phần An toàn bảo mật hệ thống thông tin. Chủ đề liên hệ Security Gate của giữa kỳ. Đây là công cụ hỗ trợ nghiên cứu, chưa thay thế SAST/SCA/secret scanning hoặc quyết định policy.

## Input và output

Input là code string sau chuẩn hóa. Juliet: method; OWASP: file Java; Devign: function C/C++. Output là score và nhãn tại threshold chọn từ validation nguồn. Score không phải xác suất bị khai thác đã hiệu chỉnh. Nhãn 0 chỉ có nghĩa mô hình không phát hiện theo dữ liệu và threshold này.

## Kiến trúc

V1: concatenate token TF-IDF (unigram/bigram, tối đa 40.000) với đặc trưng bảo mật đã chuẩn hóa rồi huấn luyện weighted Logistic Regression.

V2 feature fusion: thêm character TF-IDF (3–5 gram, tối đa 40.000) và 192 đặc trưng Fourier ngẫu nhiên RBF từ vector bảo mật. Hệ số scale cố định cho nhánh bảo mật là 0,1 và nhánh RBF là 0,15. Tầng phân loại weighted Logistic Regression, C chọn trong 0,25/1/4.

V2 score fusion: tìm trọng số không âm tổng bằng 1 trên lưới bước 0,25 giữa feature-fusion LR, character SVM, Extra Trees và TextCNN. Feature-fusion LR bắt buộc trọng số ≥0,25. Chọn tổ hợp và threshold trên validation theo F1, đồng hạng xét average precision. Không dùng test để fit trọng số.

Các đặc trưng bảo mật gồm số dấu hiệu nguồn/sink/sanitizer, tương tác nguồn-sink, khoảng cách từ vựng và số điều kiện kiểm tra. Không dùng parser AST, call graph hoặc chứng minh data flow. Chi tiết tên feature ở `src/preprocessing.py`.

## Các phiên bản và ablation

- `multiview_v1`: phiên bản đầu, chỉ token và đặc trưng bảo mật.
- `fused_lr`: feature fusion đầy đủ, chưa late fusion.
- `multiview_v2`: lựa chọn convex score fusion từ validation.

V1–V2 là ablation gộp nhiều thay đổi. So `fused_lr` với V2 phản ánh việc thêm late fusion trong lượt thử. Không gọi RBF hoặc baseline đã có là thuật toán mới do sinh viên phát minh. Đóng góp riêng là thiết kế, hiện thực và đánh giá tổ hợp cho dự án.

## Huấn luyện và tái lập

Checkpoint riêng theo dataset/seed dưới `models/`. Vectorizer, scaler và RBF chỉ fit train. `bundle.joblib` lưu model sklearn, cấu hình fusion và thông tin vocabulary CNN; `textcnn.pt` lưu weights CNN. Không tải joblib/pickle không tin cậy.

Đọc `results/environment.json`, `data/processed/manifest.json` và `results/<dataset>/seed<seed>/frozen_selection.json` để xác định phiên bản, nguồn và lựa chọn đã đóng băng. Dự đoán file mới:

```powershell
python scripts/predict.py path\to\source.java --dataset juliet --seed 42 --method bad
```

Với Juliet phải chỉ định method nếu file chứa nhiều method, không gộp cả hàm good/bad thành một mẫu. Với OWASP đầu vào là file, với Devign đầu vào cần là một hàm C/C++ riêng.

## Rủi ro và giới hạn

Dữ liệu tổng hợp khác production; Devign có nhãn suy ra từ lịch sử sửa lỗi; tách exact/template không loại mọi bản gần trùng. Code có thể dài hơn cửa sổ 256 token CNN; mô hình dùng đầu và cuối. Late fusion chọn nhiều cấu hình trên cùng validation có nguy cơ overfit validation. Dữ liệu chuyển miền có thể có prevalence và đơn vị mẫu khác.

Không triển khai tự động chặn merge chỉ dựa vào score này trước khi đánh giá độc lập và hiệu chỉnh ngưỡng theo chi phí báo nhầm/bỏ sót. Kết quả hiện tại chỉ áp dụng cho các split và corpus đã ghi, không suy rộng thành “tốt nhất” trên mọi ngôn ngữ hoặc vượt model chưa chạy.
