# Đề tài DT074: Xây dựng Security Gate trong CI/CD cho dự án Java và Python kết hợp mô hình học sâu DT074-V4 LineAttnNet

* **Học phần:** An toàn và Bảo mật Hệ thống Thông tin (Năm 2026)
* **Giảng viên hướng dẫn:** ThS. Phạm Trọng Huynh
* **Sinh viên thực hiện:** Phạm Công Nguyên - **MSSV:** `1150080027` - **Lớp:** `11_ĐH_THMT`
* **Mã đề tài:** `DT074`
* **Repository GitHub:** https://github.com/nguyenkcr123/ATHTTT_CuoiKi_DT074

---

## 1. Giới thiệu dự án

Dự án xây dựng cổng kiểm soát an ninh tự động (**Security Gate**) tích hợp trong GitHub Actions cho mã nguồn **Java** và **Python**, kết hợp giữa công cụ phân tích tĩnh/quét thành phần phụ thuộc và mô hình học sâu phát hiện lỗ hổng mức dòng:

1. **Cổng CI/CD Security Gate (`scripts/security_gate.py`, `.github/workflows/security-gate.yml`):**
   - Quét SAST bằng **Semgrep CE 1.181.0** với 8 quy tắc Java v2 và 7 quy tắc Python v2 do dự án xây dựng (`localization/rules.json`, `security_gate/python_rules.json`).
   - Quét lỗ hổng thư viện (CVE) từ `pom.xml`, `requirements.txt` và quét khóa bí mật (secret) trong cây mã nguồn bằng **Trivy 0.77.0**.
   - Xuất danh mục thành phần phần mềm **SBOM chuẩn CycloneDX** (`sbom.cdx.json`) và báo cáo quyết định `PASS / FAIL / ERROR` (`gate.json`) theo ngưỡng cấu hình tại `security_gate/policy.json`.
2. **Mô hình học sâu DT074-V4 LineAttnNet (`experiments/v4_multidomain/`):**
   - Biểu diễn mã nguồn phân cấp theo dòng (`64 x 24` token, giữ ánh xạ về số dòng gốc), kết hợp tích chập đa cửa sổ `Conv1D`, tích chập liên dòng, cơ chế chú ý có cổng **Gated MIL Attention**, nhánh phân loại phụ **17 nhóm CWE**, hàm mất mát biên cặp **Pairwise Margin Loss** và hiệu chuẩn nhiệt độ trên tập Validation.
   - Huấn luyện và đánh giá trên 27.060 mẫu Java sạch (OWASP Benchmark 1.1 + NIST Juliet Java 1.3), đối chiếu với biến thể tăng tốc **Selective Cascade** và 8 mô hình cơ sở, kiểm tra mở rộng trên **OWASP Benchmark 1.2 Holdout** và **Devign C/C++**.
3. **Công cụ dòng lệnh & Giao diện Web cục bộ (`demo.py`, `web_demo.py`, `web/index.html`):**
   - Hỗ trợ tải tệp `.java` hoặc `.py`, tô sáng dòng và cột theo truy vết `Source -> Flow -> Sink`, gợi ý mã sửa lỗi (Diff) và hiển thị xác suất hiệu chuẩn kèm các dòng mã đáng ngờ từ `DT074-V4`.

---

## 2. Cấu trúc thư mục mã nguồn và tài nguyên đối chiếu báo cáo

| Thư mục / Tệp | Nội dung lưu trữ |
|---|---|
| `docs/figures/` | Toàn bộ **17 hình ảnh, sơ đồ kiến trúc và biểu đồ thực nghiệm** (`fig01_survey_models.png` đến `fig17_security_gate.png`) chèn trong báo cáo Word. |
| `docs/tables/` | Các bảng số liệu tổng hợp định dạng CSV và JSON đối chiếu trực tiếp với các bảng trong báo cáo Word (`table_4_1_models_test.csv`, `table_4_2_multidataset.csv`, `table_4_9_ablation.csv`, `table_4_13_security_gate.csv`, `v4_academic_summary.json`...). |
| `experiments/v4_multidomain/` | Mã nguồn mô hình chính **DT074-V4 LineAttnNet** và **Selective Cascade** (`model.py`, `preprocess.py`, `train.py`, `serving.py`, `evaluate.py`, `academic_suite.py`), trọng số 3 seed (`models/`), dữ liệu kiểm thử (`data/validation.jsonl`, `data/test.jsonl`, `data/owasp12_holdout.jsonl`) và kết quả (`results/`). |
| `experiments/v3_ast/` | Phiên bản thực nghiệm V3 đóng băng trước đó dùng để đối chiếu lịch sử phát triển. |
| `scripts/` & `security_gate/` | Kịch bản chạy cổng CI/CD (`scripts/security_gate.py`), đo kiểm 7 kịch bản (`scripts/benchmark_security_gate.py`), vẽ biểu đồ (`scripts/plot_figures_v4.py`), chính sách chặn (`security_gate/policy.json`) và tập luật Python (`security_gate/python_rules.json`). |
| `.github/workflows/security-gate.yml` | Cấu hình workflow GitHub Actions tự động chạy Security Gate trên pull request và push. |
| `localization/` | Động cơ định vị dòng/cột Semgrep v2 cho Java và Python (`engine.py`, `rules.json`, `build_rules.py`, `model_attribution.py`) cùng 22 tệp kiểm thử hồi quy (`fixtures/`). |
| `web/`, `web_demo.py`, `demo.py`, `demo.cmd` | Giao diện Web cục bộ (`http://127.0.0.1:8765`) và tập lệnh CLI chạy nhanh trên Windows PowerShell. |
| `DEMO_JAVA/` | 16 tệp Java mẫu phục vụ kiểm thử trực quan (8 tệp có lỗ hổng trong `01_CO_LO_HONG` và 8 tệp đã khắc phục trong `02_DA_KHAC_PHUC`). |
| `src/`, `models/`, `results/`, `tests/` | Mã nguồn tiền xử lý nền, các mô hình cơ sở, biểu đồ bổ sung (`results/plots/`) và bộ unit tests kiểm tra chia tập dữ liệu. |

*(Ghi chú: Một số tệp nén dữ liệu thô ban đầu dung lượng lớn trên 50MB-300MB được lược khỏi Git theo `.gitignore` để phù hợp giới hạn tệp của GitHub và có thể tải lại qua `python scripts/prepare_data.py`. Toàn bộ mã nguồn, tập Validation/Test, trọng số mô hình, bảng số liệu và 17 hình vẽ trong báo cáo đều có sẵn trong kho chứa này).*

---

## 3. Hướng dẫn cài đặt và chạy chương trình

### Yêu cầu môi trường
- Python 3.10 trở lên (đã kiểm thử trên Python 3.13, Windows x64 và Ubuntu 24.04).
- Cài đặt thư viện Python:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r localization/requirements.txt
```

- Nếu chạy đầy đủ cổng CI/CD Security Gate tại máy cá nhân cần có thêm `semgrep` (1.181.0) và `trivy` (0.77.0) trong `PATH`. Trên Windows x64 có thể tải nhanh Trivy 0.77.0 vào thư mục người dùng:

```powershell
$trivyDir = Join-Path $env:LOCALAPPDATA 'DT074SecurityGate'
New-Item -ItemType Directory -Force $trivyDir | Out-Null
$archive = Join-Path $trivyDir 'trivy_0.77.0_windows-64bit.zip'
Invoke-WebRequest 'https://github.com/aquasecurity/trivy/releases/download/v0.77.0/trivy_0.77.0_windows-64bit.zip' -OutFile $archive
Expand-Archive -LiteralPath $archive -DestinationPath $trivyDir -Force
$env:Path = "$trivyDir;$env:Path"
```

### Các lệnh chạy nhanh (PowerShell tại thư mục gốc dự án)

```powershell
# 1. Chạy mô hình chính DT074-V4 LineAttnNet trên tệp Java mẫu
.\demo
.\demo DEMO_JAVA\01_CO_LO_HONG\SqlExample.java

# 2. Định vị dòng, cột và luồng dữ liệu bằng Semgrep v2
.\demo locate DEMO_JAVA\01_CO_LO_HONG\SqlExample.java

# 3. Mở giao diện Web phân tích trực quan tại http://127.0.0.1:8765
.\demo web

# 4. Mở báo cáo tổng hợp thực nghiệm HTML V4
.\demo report

# 5. Chạy cổng CI/CD Security Gate (ghi kết quả ra results/security_gate/)
python scripts/security_gate.py .
python scripts/benchmark_security_gate.py

# 6. Chạy đánh giá lại tập Test V4, OWASP 1.2 Holdout và bộ unit tests
python experiments/v4_multidomain/evaluate.py
python -B -m unittest discover -s tests -v
```

---

## 4. Tóm tắt kết quả thực nghiệm chính

- **Trên tập Test đa miền V4 (`5.007` mẫu Java, khóa ngưỡng `tau* = 0,095` từ Validation):**
  - **DT074-V4 LineAttnNet (mô hình chính):** Accuracy `99,58%`, F1 `99,61%` (`TP = 2.699, TN = 2.287, FP = 21, FN = 0`), AUROC `0,9999`, độ chính xác phân loại 17 nhóm CWE đạt `99,72%`, tỷ lệ phân biệt đúng cặp hàm lỗi - bản vá Juliet `P-C = 95,42%`.
  - **DT074-V4 Selective Cascade (biến thể tăng tốc):** Accuracy `99,34%`, F1 `99,39%`, chỉ gọi mạng nơ-ron trên `10,21%` mẫu test, giảm thời gian chạy CPU batch-1 từ `3,893 ms` xuống `2,377 ms` (nhanh hơn `1,64` lần).
- **Trên tập kiểm tra ngoài phân phối OWASP Benchmark 1.2 Holdout (`2.736` mẫu):** LineAttnNet đạt F1 `89,63%` (so với `52,48%` của TextCNN và `66,75%` của biến thể Cascade).
- **Benchmark cổng CI/CD Security Gate (7 kịch bản dự án mẫu):** Chặn đúng `5/5` kịch bản có lỗi (SAST Java/Python, CVE thư viện Maven/PyPI, khóa bí mật), `0/2` chặn nhầm kịch bản sạch, thời gian chạy trung vị `12,24` giây.
