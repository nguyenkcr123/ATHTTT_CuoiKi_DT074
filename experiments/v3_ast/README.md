# Bản cải tiến cuối kỳ V3

Kết quả mới nằm trong thư mục này, tách biệt với V1/V2 ở `../../results/` và với thư mục giữa kỳ. Mở **[báo cáo đầy đủ](results/report.html)** hoặc [kết luận JSON](results/achievement.json).

## Kết quả đã kiểm chứng

Trên 4.217 testcase OWASP Java 1.1 chưa dùng trong vòng V1/V2:

- **SemFlow V3** giảm cảnh báo nhầm từ 14 của V2 train lại cùng split xuống 4, giảm tương đối 71,4%. FPR từ 0,740% xuống 0,212%; CI mức giảm không chứa 0. F1 tăng nhẹ nhưng CI chênh lệch F1 còn chứa 0.
- **DT074-SelectiveCNN** giảm 74,72% lượt gọi CNN. Lượt xác nhận CPU batch 1, ensemble ba model: trung bình 2,386 xuống 1,407 ms/mẫu, nhanh 1,696 lần, giảm 41,04% thời gian.
- F1 cascade 99,8495%, so với CNN đầy đủ 99,9570%, giảm 0,1075 điểm phần trăm. Không mô tả là độ chính xác giống hệt. CI chênh lệch nằm trên biên -0,5 điểm phần trăm đã chốt trước test.

Bài Assal 2025 nghiên cứu phỏng vấn, không có detector/F1 để vượt. TextCNN là bản thích nghi từ Kim 2014, không tái lập mọi thiết lập/điểm công bố. Kết quả không chứng minh vượt SOTA, cải thiện Devign/production hoặc tăng kiến thức/động lực người dùng.

## Dữ liệu và mô hình

Nguồn: OWASP Benchmark Java 1.1 final, commit `da9dbaa896039f9220d6e15ee0efaddb5a479a04`. 21.001 mã chuẩn hóa duy nhất, train 12.608, validation 4.176, test 4.217; chia group theo fingerprint AST, seed 777. Không bổ sung dữ liệu Java cũ vào train. Fingerprint chính xác không loại mọi near-clone/độc lập ngữ nghĩa giữa các testcase tổng hợp.

SemFlow kết hợp token/character/AST với đặc trưng luồng hữu hạn xét ghi đè, điều kiện hằng, sanitizer theo ngữ cảnh, container và helper. Có ablation cùng LR nhưng bỏ semantic flow. Đây không phải analyzer sound/complete cho toàn Java.

SelectiveCNN dùng token LR xử lý sớm nếu score ≤0,05 hoặc ≥0,6; còn lại gọi ensemble TextCNN. Gate chọn từ validation và đóng băng trước test. Score 0/1 ở nhánh sớm là mã quyết định, không phải xác suất chắc chắn. CNN train từ đầu: embedding 48, kernels 3/4/5, cửa sổ đầu/cuối 512 token, tối đa 8 epoch, ba seed. Mọi model dùng cùng split.

## Dùng checkpoint

Từ thư mục `ATHTTT_CuoiKi`:

```powershell
python experiments/v3_ast/predict.py path\to\source.java --model selective --explain
python experiments/v3_ast/predict.py path\to\source.java --model semflow --explain
```

`selective` là nhánh tối ưu tốc độ; `semflow` là nhánh giảm báo nhầm so với V2. Vị trí code từ phân tích hữu hạn hỗ trợ rà soát, không chứng minh lỗ hổng khai thác được.

Kiểm tra kết quả hiện có:

```powershell
python -B -m unittest discover -s experiments/v3_ast/tests -v
python experiments/v3_ast/verify.py
python experiments/v3_ast/report.py
```

## Tái lập trong bản sao sạch

Thí nghiệm hiện tại đã đóng băng và test đã mở. Không đổi model/gate rồi chọn lại theo test này. Các script train/evaluate từ chối ghi đè frozen/test metrics. Để tái lập nguyên trạng, dùng một bản sao project chưa có đầu ra sinh trong `models/` và `results/` của V3, giữ archive nguồn. Để phát triển thuật toán mới cần test độc lập chưa dùng.

```powershell
python -m pip install -r experiments/v3_ast/requirements.txt
python experiments/v3_ast/prepare.py
python experiments/v3_ast/prepare_features.py
python experiments/v3_ast/train.py --seed 42
python experiments/v3_ast/train.py --seed 123
python experiments/v3_ast/train.py --seed 2026
python experiments/v3_ast/ablation_train.py
python experiments/v3_ast/cascade_train.py
python experiments/v3_ast/evaluate.py
python experiments/v3_ast/cascade_evaluate.py
python experiments/v3_ast/benchmark_latency.py
python experiments/v3_ast/confirm_latency.py
python experiments/v3_ast/verify.py
python experiments/v3_ast/report.py
```

Archive: [GitHub theo commit đã pin](https://codeload.github.com/OWASP-Benchmark/BenchmarkJava/zip/da9dbaa896039f9220d6e15ee0efaddb5a479a04). SHA-256: `678c73478025a2f2420a7d7152a798163a375fa135f70942bd1fcccdc06cc946`. Dependency và metadata trong evidence phải được giữ để tái lập.

## Bằng chứng và giới hạn

`results/verification.json` tính lại 72 hàng metric, kiểm tra hash source frozen, freeze trước test, group/hash disjoint và Serving khớp dự đoán. Các JSON bootstrap giữ cả kết quả thua. Mọi lượt latency được lưu, gồm outlier batch 64; không dùng outlier để tuyên bố tăng tốc hàng chục lần. Mẫu khó có thể có p95 cascade chậm hơn; kết luận tốc độ chính dành cho mean latency batch 1 CPU đã xác nhận.

Ba seed dùng cùng test cố định, không phải ba test độc lập. Testcase tổng hợp khác production. Phân tích chưa bao quát reflection, đa luồng, framework, ngoại lệ và heap phức tạp. Chưa đo tác động người dùng.

Nguồn: [Assal 2025](https://doi.org/10.1093/cybsec/tyaf005), [Kim 2014 / TextCNN](https://arxiv.org/abs/1408.5882), [IDK Cascades / UAI 2018](https://www.auai.org/uai2018/proceedings/papers/212.pdf), [PSTDF 2023](https://www.mdpi.com/2227-7390/11/2/461) (bối cảnh AST, không tái lập PSTDF).
