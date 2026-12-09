# Thanh_04 — So sánh BART-base và T5-base trên OATS

## Thiết kế và provenance

- GPU BART: NVIDIA GeForce RTX 4060 Ti. Commit BART: `28cd45f9cd46c06c387ecd9b6078356f3debd179`. Commit T5: `8a6e20cb880ad8749370a48a6d8b53a19a75aa2b`.
- Checkpoint, log và artifacts BART: `E:/models/OATS_BART_seed42/artifacts`.
- Sáu cặp dùng split TXT `provided_split`, seed 42, 20 epoch, batch size 16 và greedy decoding với giới hạn 128 token mới. Các checkpoint được chọn theo exact-match F1 trên dev rồi chấm trên test.
- Mỗi cặp khớp domain, phương pháp, dữ liệu và giao thức chấm. Mỗi backbone dùng tokenizer và các mặc định giải mã riêng ngoài các tùy chọn đã thống nhất.

## Kết quả test

ΔF1 là 100 × (F1 BART − F1 T5), tính trước khi làm tròn.

| Domain | Phương pháp | Số mẫu test | T5 P (%) | T5 R (%) | T5 F1 (%) | BART P (%) | BART R (%) | BART F1 (%) | ΔF1 (điểm %) | JSON |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Hotels | GAS | 980 | 29.94 | 41.32 | 34.72 | 24.51 | 25.62 | 25.05 | -9.67 | [JSON](results/bart_vs_t5_seed42/hotels_gas_t5-base_vs_facebook-bart-base.json) |
| Coursera | GAS | 899 | 7.10 | 25.42 | 11.10 | 6.11 | 19.07 | 9.26 | -1.84 | [JSON](results/bart_vs_t5_seed42/coursera_gas_t5-base_vs_facebook-bart-base.json) |
| Amazon Fine Foods | GAS | 920 | 24.72 | 20.91 | 22.66 | 2.61 | 2.48 | 2.55 | -20.11 | [JSON](results/bart_vs_t5_seed42/amazon_ff_gas_t5-base_vs_facebook-bart-base.json) |
| Hotels | Paraphrase | 980 | 33.74 | 45.87 | 38.88 | 20.52 | 19.42 | 19.96 | -18.92 | [JSON](results/bart_vs_t5_seed42/hotels_paraphrase_t5-base_vs_facebook-bart-base.json) |
| Coursera | Paraphrase | 899 | 9.46 | 30.93 | 14.48 | 7.37 | 19.92 | 10.76 | -3.73 | [JSON](results/bart_vs_t5_seed42/coursera_paraphrase_t5-base_vs_facebook-bart-base.json) |
| Amazon Fine Foods | Paraphrase | 920 | 21.55 | 20.50 | 21.01 | 19.69 | 15.73 | 17.49 | -3.52 | [JSON](results/bart_vs_t5_seed42/amazon_ff_paraphrase_t5-base_vs_facebook-bart-base.json) |

![Exact-match F1 của T5 và BART](results/bart_vs_t5_seed42/bart_vs_t5_seed42.png)

## Đọc kết quả theo domain

- **Hotels** — GAS: T5-base, Δ -9.67 điểm phần trăm, BART chọn epoch 16 / Paraphrase: T5-base, Δ -18.92 điểm phần trăm, BART chọn epoch 19.
- **Coursera** — GAS: T5-base, Δ -1.84 điểm phần trăm, BART chọn epoch 12 / Paraphrase: T5-base, Δ -3.73 điểm phần trăm, BART chọn epoch 11.
- **Amazon Fine Foods** — GAS: T5-base, Δ -20.11 điểm phần trăm, BART chọn epoch 3 / Paraphrase: T5-base, Δ -3.52 điểm phần trăm, BART chọn epoch 3.

Đây là kết quả trên một seed và các split TXT có sẵn. Các file TXT thiếu review ID, nên không xác minh được overlap ở cấp review. Nghiên cứu bổ sung nhãn dùng `clean_split` theo review và là một phép đối chứng riêng.

Tái tạo bảng và biểu đồ bằng bộ đọc sáu JSON:

```powershell
python -m experiments.bart_report --comparisons report/results/bart_vs_t5_seed42 --output-dir bart_report_build
```
