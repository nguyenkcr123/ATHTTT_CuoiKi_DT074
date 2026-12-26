# Bổ sung trước chấm test: cascade tiết kiệm suy luận

Lý do bổ sung từ validation: sau 8 epoch, TextCNN mạnh hơn mô hình AST/flow về F1 validation. Giữ nguyên thí nghiệm chính, không giấu kết quả này. Chưa mở kết quả heldout khi ghi giao thức này.

Mục tiêu bổ sung là **hiệu quả suy luận**, không phải khẳng định F1 tuyệt đối cao hơn CNN. DT074-SelectiveCNN dùng token LR làm tầng nhẹ; mẫu có điểm thấp hơn L hoặc cao hơn H được trả nhãn ngay, mẫu còn lại mới chạy TextCNN. Ý tưởng cascade có tiền lệ, ví dụ [IDK Cascades](https://arxiv.org/abs/1706.00885); đóng góp của dự án là thiết kế và đánh giá chính sách routing cho vulnerability detection, không phát minh đầu tiên về cascade.

Chọn L/H từ lưới đã định trong code trên validation, sao cho F1 và recall validation giảm không quá 0,1 điểm phần trăm so với CNN; trong các cấu hình hợp lệ chọn tỷ lệ gọi CNN nhỏ nhất. Lưu trước khi chấm test. F1 test được coi là không thua kém trong phạm vi thực nghiệm nếu cận dưới bootstrap 95% của chênh lệch F1 > -0,005 (biên 0,5 điểm phần trăm). Không gọi điều đó là hai model giống hệt nhau hoặc superiority về F1.

Đối chứng là cùng checkpoint TextCNN đã huấn luyện, cùng ba seed và cùng ensemble mean; không giảm ngân sách baseline. Chỉ thay cách routing. Mẫu validation và test có cơ chế chọn routing giống nhau, không dùng nhãn test trong routing.

Đo latency end-to-end trên 512 mẫu test chọn bằng hash ID, không chọn theo nhãn/độ dễ. Bao gồm chuẩn hóa code, TF-IDF cho tầng nhẹ và CNN cho mẫu chuyển tiếp; loại thời gian load checkpoint ở cả hai. Torch CPU 1 thread cho cả hai; đo batch 1 và batch 64; 5 lần lặp, thứ tự chạy xen kẽ và cùng thứ tự mẫu. Báo mean/median/p95, tỷ lệ gọi CNN và CI bootstrap của tỷ số thời gian cho batch 1. Không suy rộng thành tốc độ GPU hoặc production.

Chỉ kết luận cải thiện hiệu quả khi measured latency giảm và F1 qua kiểm tra non-inferiority ở trên. Nếu không đạt, báo không đạt và không chọn lại gate bằng test. Kết quả chính V3 AST/flow so với baseline vẫn phải trình bày đầy đủ.
