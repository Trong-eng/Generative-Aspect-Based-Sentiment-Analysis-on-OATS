# Chạy BART trên GPU của Thành và so sánh với T5

Thí nghiệm chính là **Paraphrase-BART trên Hotels**. Huấn luyện `facebook/bart-base` trong 20 epoch với batch size 16 và seed 42, chọn checkpoint có exact-match F1 cao nhất trên dev, rồi chấm test. Baseline là Paraphrase-T5 đã chạy trên cùng split TXT của OATS. Mốc đối chiếu trên Hotels là **0,388792 exact-match F1** với 980 mẫu test. [Cấu hình BART](../configs/paraphrase_bart_hotels.yaml) · [Báo cáo T5 của Thành](../report/Thanh_03_Seed42_Execution_Report.md)

## Chuẩn bị máy Windows

Mở PowerShell trong môi trường Conda `oats-seed42` đã dùng để chạy T5. Nếu repo trên máy vẫn ở nhánh chạy T5 cũ, lấy bản `main` vào một thư mục mới. Lệnh dưới đây giữ nguyên byte của các tệp TXT để đối chiếu SHA-256 với lần chạy T5.

```powershell
git -c core.autocrlf=false clone --branch main --recurse-submodules https://github.com/Trong-eng/Generative-Aspect-Based-Sentiment-Analysis-on-OATS.git oats-bart-gpu
cd oats-bart-gpu
conda activate oats-seed42
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
```

Nếu đã có checkout mới nhất của `main`, dùng thư mục đó và chạy `git -c core.autocrlf=false submodule update --init --recursive`. Lần đầu nạp BART cần truy cập Hugging Face hoặc có sẵn `facebook/bart-base` trong cache.

Runner tìm baseline trong `E:/models/OATS_seed42/artifacts/experiments`. Ví dụ với Hotels, thư mục con là `paraphrase_t5_hotels_seed42`, chứa `config.yaml`, `metadata.json`, `evaluation/metrics.json` và `evaluation/run_metadata.json`. Bốn tệp này đủ cho bước so sánh. Nếu đã di chuyển kết quả T5, thêm `--baseline-root "F:/.../artifacts/experiments"` vào lệnh bên dưới.

## Chạy thí nghiệm chính

Dùng cùng một `--output-root` cho preflight, lần chạy đầu và các lần chạy lại. Các checkpoint, log và kết quả đánh giá nằm dưới `experiments/`, còn JSON so sánh nằm dưới `comparisons/seed42/` trong thư mục này. Nếu bỏ tùy chọn, runner dùng các thư mục mặc định dưới `artifacts/` của repo.

```powershell
$BartArtifacts = 'E:/models/OATS_BART_seed42/artifacts'
python -m experiments.run_bart_comparison --check-only --output-root $BartArtifacts
python -m experiments.run_bart_comparison --output-root $BartArtifacts
```

Sau khi lệnh kiểm tra thành công, lệnh thứ hai huấn luyện, chấm test và so sánh với bản T5 đã lưu. Theo dõi tiến độ Hotels trong `experiments/paraphrase_bart_hotels_seed42/logs/run.log` dưới `$BartArtifacts`. Nếu đã huấn luyện đủ 20 epoch và chỉ bước đánh giá hoặc so sánh bị ngắt, chạy lại cùng lệnh để dùng lại checkpoint đã chọn. Nếu bị ngắt giữa lúc huấn luyện, chuyển thư mục thí nghiệm BART đang dở sang một tên khác trước khi chạy lại từ epoch đầu.

## Chọn cấu hình khác

Mỗi ô trong bảng là một cấu hình hoàn chỉnh. BART và T5 tương ứng dùng cùng cách biểu diễn đầu ra, dữ liệu, siêu tham số và cách giải mã.

| Domain | Paraphrase-BART | GAS-BART |
|---|---|---|
| Hotels | [Paraphrase Hotels](../configs/paraphrase_bart_hotels.yaml) | [GAS Hotels](../configs/gas_bart_hotels.yaml) |
| Coursera | [Paraphrase Coursera](../configs/paraphrase_bart_coursera.yaml) | [GAS Coursera](../configs/gas_bart_coursera.yaml) |
| Amazon Fine Foods | [Paraphrase Amazon](../configs/paraphrase_bart_amazon_ff.yaml) | [GAS Amazon](../configs/gas_bart_amazon_ff.yaml) |

Ví dụ để chạy riêng GAS trên Coursera hoặc lần lượt chạy đủ sáu cặp:

```powershell
python -m experiments.run_bart_comparison --domain coursera --formulation gas --output-root $BartArtifacts
python -m experiments.run_bart_comparison --domain all --formulation all --output-root $BartArtifacts
```

## Báo cáo kết quả cho nhóm

Mỗi cặp có một tệp JSON trong `comparisons/seed42/` dưới `$BartArtifacts`. Ví dụ, kết quả chính nằm ở `hotels_paraphrase_t5-base_vs_facebook-bart-base.json`. Với mỗi domain và cách biểu diễn đầu ra, báo cáo số mẫu test, precision, recall và exact-match F1 của cả hai model. Lấy `100 × exact_match_f1_delta` để ghi mức chênh **BART trừ T5** theo điểm phần trăm. Gửi kèm đường dẫn tệp JSON và checkpoint BART đã chọn trên máy Thành.
