# Mô hình, bài báo và dataset liên quan

Ngày đối chiếu nguồn: 02/12/2026. Các nguồn bên dưới là trang tác giả, nhà xuất bản, tổ chức phát hành hoặc repository chính thức. Trạng thái “đã chạy” chỉ xác nhận khi có metrics và checkpoint trong `results/` và `models/`.

## Bài báo nền của học phần

**Assal et al. (2025), Software security in practice: knowledge and motivation**, [DOI 10.1093/cybsec/tyaf005](https://doi.org/10.1093/cybsec/tyaf005). Đây là nghiên cứu phỏng vấn về kiến thức và động lực bảo mật. Phần giữa kỳ đã đối chiếu bảng công khai. Phần cuối kỳ này là nghiên cứu kỹ thuật bổ sung, không phải thuật toán do bài báo đề xuất và không kiểm chứng tác động lên người dùng.

## Các dòng mô hình

| Phương pháp | Ý tưởng và liên hệ | Trạng thái trong dự án |
|---|---|---|
| Token TF-IDF + Logistic Regression | Học trọng số từ token và cặp token, mốc tuyến tính dễ tái lập | Baseline được triển khai và huấn luyện cùng split |
| Character TF-IDF + Linear SVM | Học n-gram ký tự, ít phụ thuộc tách từ nhưng vẫn có thể nhớ tên API | Baseline được triển khai, ngưỡng chọn trên validation |
| Complement Naive Bayes | Ước lượng từ lớp bù để xử lý một số hạn chế của NB trên văn bản | Baseline được triển khai |
| Extra Trees | Học quan hệ phi tuyến giữa đặc trưng nguồn, sink, sanitizer và kiểm tra điều kiện từ vựng | Baseline được triển khai, không phải static taint analysis |
| TextCNN | Embedding, convolution nhiều độ rộng, max pooling | Bản thích nghi nhỏ, embedding ngẫu nhiên, train từ đầu trên CPU |
| DT074-MultiView V1 | Hợp nhất token TF-IDF và đặc trưng bảo mật vào Logistic Regression | Mô hình ban đầu của dự án, lưu checkpoint riêng |
| DT074-MultiView V2 | Thêm ký tự và RBF, học fusion ở tầng đặc trưng; convex fusion điểm các nhánh theo validation | Mô hình cải tiến của dự án, có ablation và lịch sử chọn cấu hình |
| Devign GNN | Phân loại đồ thị ngữ nghĩa chương trình | Tổng hợp tài liệu; KHÔNG chạy GNN trong lượt CPU này |
| CodeBERT | Transformer tiền huấn luyện cho code và ngôn ngữ tự nhiên | Tổng hợp tài liệu; KHÔNG fine-tune hay ghi điểm công bố thành điểm dự án |

Tài liệu thuật toán:

- Rennie et al. (ICML 2003), **Tackling the Poor Assumptions of Naive Bayes Text Classifiers**: [bản tác giả](https://people.csail.mit.edu/jrennie/papers/icml03-nb.pdf). Dự án dùng ComplementNB có sẵn trong scikit-learn, không viết lại đầy đủ mọi biến thể của bài báo.
- Kim (EMNLP 2014), **Convolutional Neural Networks for Sentence Classification**: [DOI 10.3115/v1/D14-1181](https://doi.org/10.3115/v1/D14-1181). Dự án mượn cấu trúc convolution/max-pool; không dùng pretrained word vectors và không gọi là tái lập chính xác bài báo.
- Zhou et al. (NeurIPS 2019), **Devign: Effective Vulnerability Identification by Learning Comprehensive Program Semantics via Graph Neural Networks**: [nhà xuất bản](https://proceedings.neurips.cc/paper/2019/hash/49265d2447bc3bbfe9e76306ce40a31f-Abstract.html). Devign model và Devign dataset là hai đối tượng khác nhau; tải dataset không có nghĩa đã chạy model GNN.
- Feng et al. (Findings EMNLP 2020), **CodeBERT: A Pre-Trained Model for Programming and Natural Languages**: [ACL Anthology](https://aclanthology.org/2020.findings-emnlp.139/). Điểm downstream defect detection tham khảo ở [CodeXGLUE chính thức](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Defect-detection). Không so trực tiếp với split mới của dự án.
- Tài liệu triển khai: [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html), [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), [ExtraTreesClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html). Phiên bản chạy thật ghi trong `results/environment.json`; tài liệu stable trên web có thể mới hơn.

## Dataset được đưa vào ma trận thực nghiệm

| Nguồn | Dữ liệu gốc | Cách dùng trong dự án | Giới hạn |
|---|---|---|---|
| [NIST Juliet Java v1.3, Suite 111](https://samate.nist.gov/SARD/test-suites/111) | Java tổng hợp, có good/bad; bản nguồn 28.881 testcase theo NIST | Trích leaf method ở flow 01–03, bỏ wrapper, loại marker và trùng/mâu thuẫn | Chỉ là subset của full suite; method có thể phụ thuộc class/field |
| [OWASP BenchmarkJava](https://github.com/OWASP-Benchmark/BenchmarkJava) | Java webapp kiểm thử công cụ bảo mật | File testcase và helper, nhãn lấy từ expectedresults-1.2.csv; pin commit | Dữ liệu tổng hợp; đơn vị khác Juliet method; chưa chạy DAST/IAST |
| [Devign qua Google CodeXGLUE](https://huggingface.co/datasets/google/code_x_glue_cc_defect_detection) | 27.318 hàm C/C++ từ các dự án thực tế trong bản CodeXGLUE | Dùng đủ ba phần công bố, loại trùng/mâu thuẫn, chia lại theo commit/template | Không còn official split; nhãn mined có thể nhiễu; khác ngôn ngữ Java |

`data/processed/manifest.json` là số lượng thực tế sau lọc, checksum, URL và revision. Không dùng số lượng toàn bộ dataset công bố để mô tả số mẫu đã train.

## Dataset và bài báo mở rộng đã khảo sát, chưa đưa vào train

- **DiverseVul**, Chen et al. (RAID 2023): [DOI 10.1145/3607199.3607242](https://doi.org/10.1145/3607199.3607242), [repository tác giả](https://github.com/wagner-group/diversevul). Nguồn C/C++ nhiều dự án và nhiều CWE, phù hợp bổ sung đánh giá dự án chưa thấy. Chưa tải/train trong ma trận này; không tạo metrics thay thế.
- **PrimeVul**, Ding et al. (ICSE 2025): [DOI 10.1109/ICSE55347.2025.00038](https://doi.org/10.1109/ICSE55347.2025.00038), [repository tác giả](https://github.com/DLVulDet/PrimeVul). Nhấn mạnh chất lượng nhãn, khử trùng, chia theo thời gian và đánh giá cặp vulnerable/patched. Đây là cơ sở chọn protocol chống rò rỉ. Chưa tải/train trong ma trận này.

## Cách đọc kết quả

Mọi model chạy trong cùng dataset dùng cùng train/validation/test, cùng nhãn và cùng metric. Không lấy điểm model trên dataset A so với model khác trên dataset B để kết luận hơn thua. Kết quả V2 so với V1 là ablation gộp nhiều thay đổi, chưa phân lập đóng góp riêng của từng thay đổi. Kết quả “fused_lr” giúp tách tác dụng của late fusion khỏi feature fusion. Muốn so với CodeBERT/Devign GNN cần chạy chính implementation tương ứng trên cùng split, không chỉ trích điểm bài báo.
