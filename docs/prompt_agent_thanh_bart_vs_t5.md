# Bàn giao cho agent máy Thành — So sánh T5-base và BART-base trên OATS

Hãy chạy đủ sáu thí nghiệm BART trên GPU của Thành, ghép với sáu kết quả T5 đã có, vẽ biểu đồ so sánh và hoàn thiện báo cáo cuối kỳ Group 08. Đẩy bảng kết quả, biểu đồ và bộ báo cáo đã cập nhật lên GitHub. [Repository](https://github.com/Trong-eng/Generative-Aspect-Based-Sentiment-Analysis-on-OATS) · [Hướng dẫn chạy trên máy Thành](https://github.com/Trong-eng/Generative-Aspect-Based-Sentiment-Analysis-on-OATS/blob/main/docs/bart_gpu_run.md)

## 1. Chạy sáu thí nghiệm trên GPU

Giữ T5-base làm baseline và bổ sung BART-base làm mô hình thứ hai. Câu hỏi thí nghiệm là với cùng dữ liệu, cách biểu diễn đầu ra và quy trình đánh giá, mô hình nào đạt exact-match F1 cao hơn trong từng cặp?

| Phương pháp | Hai mô hình trong mỗi cặp | Domain |
|---|---|---|
| GAS | GAS-T5 và GAS-BART | Hotels, Coursera, Amazon Fine Foods |
| Paraphrase | Paraphrase-T5 và Paraphrase-BART | Hotels, Coursera, Amazon Fine Foods |

Dùng bản `main` mới nhất có commit `3db081a` và môi trường Conda `oats-seed42`. Dùng lại sáu baseline T5 đã lưu tại `E:/models/OATS_seed42/artifacts/experiments`. Nếu thư mục đã di chuyển, truyền `--baseline-root` với đường dẫn thực tế cho cả hai lệnh dưới đây. Giữ cấu hình `provided_split`, seed 42 và 20 epoch của repo.

Kiểm tra CUDA, dữ liệu và các baseline trước khi huấn luyện.

```powershell
python -m experiments.run_bart_comparison --domain all --formulation all --check-only
```

Khi kiểm tra thành công, chạy toàn bộ ma trận.

```powershell
python -m experiments.run_bart_comparison --domain all --formulation all
```

Theo dõi đến khi đủ sáu cặp. Nếu bị gián đoạn, đọc log và dùng lại các lượt huấn luyện đã hoàn tất theo hướng dẫn của repo.

## 2. Lập bảng kết quả

Kiểm tra sáu JSON trong `artifacts/comparisons/seed42/`. Xác minh từng cặp khớp domain, phương pháp, seed và tập test. Sao chép các JSON vào `report/results/bart_vs_t5_seed42/`, rồi viết báo cáo tiếng Việt tại `report/Thanh_04_BART_vs_T5_Seed42.md`.

Bảng gồm sáu dòng, mỗi dòng ứng với một cặp. Dùng các cột `Domain`, `Phương pháp`, `Số mẫu test`, `T5 P (%)`, `T5 R (%)`, `T5 F1 (%)`, `BART P (%)`, `BART R (%)`, `BART F1 (%)` và `ΔF1 (điểm %)`.

Lấy precision, recall và exact-match F1 từ JSON. Tính **ΔF1 = 100 × (F1_BART − F1_T5)** trên thang F1 gốc từ 0 đến 1, sau đó mới làm tròn hai chữ số thập phân. Giữ dấu chênh lệch, ghi GPU và commit dùng để chạy, đồng thời liên kết từng dòng với JSON nguồn.

## 3. Vẽ biểu đồ so sánh

Tạo một hình gồm hai biểu đồ cột nhóm đặt cạnh nhau, **(a) GAS** và **(b) Paraphrase**.

- Mỗi phần có ba nhóm theo cùng thứ tự Hotels, Coursera, Amazon Fine Foods. Mỗi nhóm có hai cột cạnh nhau, T5-base và BART-base.
- Dùng cùng màu cho mỗi mô hình trên cả hai phần và một chú giải chung. Hai trục dọc cùng ghi `Exact-match F1 (%)`, có cùng giới hạn và bắt đầu từ 0.
- Ghi giá trị F1 trên từng cột. Ghi `provided_split` và seed 42 trong chú thích hình.

Sinh biểu đồ trực tiếp từ sáu JSON và đối chiếu đủ 12 giá trị với bảng. Lưu mã vẽ cùng lệnh tái tạo. Xuất PDF vector cho LaTeX và PNG để nhúng vào báo cáo Markdown trên GitHub.

## 4. Hoàn thiện báo cáo cuối kỳ Group 08

Cập nhật trực tiếp `report/final-report/main.tex` bằng tiếng Anh, theo văn phong hiện có. Giữ phần thí nghiệm T5 đã công bố và bổ sung phần so sánh hai backbone.

- **Methodology.** Trình bày T5-base và BART-base cùng được đánh giá với GAS và Paraphrase. Nêu các điều kiện chung và cách chọn checkpoint theo exact-match F1 trên dev trước khi chấm test.
- **Experiments and Evaluation.** Thêm mục *T5-base and BART-base Comparison on OATS*. Đặt bảng và biểu đồ gần nhau. Nêu mô hình có F1 cao hơn ở từng cặp, mức chênh lệch và liệu thứ tự hai mô hình có nhất quán giữa GAS và Paraphrase trong cùng domain.
- **Abstract, Findings và Conclusion.** Cập nhật theo số liệu thực đo, nêu giới hạn một seed. Phân biệt nghiên cứu backbone trên `provided_split` với nghiên cứu bổ sung nhãn trên `clean_split`.
- **Phụ lục và tài liệu tham khảo.** Dẫn đến cấu hình, sáu JSON và mã vẽ. Cập nhật `report/final-report/references.bib` nếu bổ sung trích dẫn về BART.

## 5. Xuất bản và bàn giao

Biên dịch bằng XeLaTeX/BibTeX theo hướng dẫn ở đầu `main.tex`. Cập nhật hai tệp đã có là `output/pdf/Group08_FinalReport.pdf` và `output/Group08_FinalReport_LaTeX.zip`. Mở PDF để kiểm tra bảng, biểu đồ, nhãn cột, chú giải và tham chiếu. Đối chiếu số liệu giữa JSON, Markdown và PDF. Kiểm tra ZIP chứa đủ mã nguồn, hình và tài liệu để biên dịch lại.

Commit và push sáu JSON, báo cáo Markdown, biểu đồ, mã vẽ, nguồn LaTeX, PDF và ZIP. Giữ checkpoint, trọng số và log huấn luyện trên máy Thành. Nếu `main` yêu cầu pull request, push lên nhánh `codex/bart-vs-t5-seed42-results` và mở PR vào `main`.

Xác minh commit đã có trên remote, rồi gửi link GitHub trực tiếp đến bảng kết quả, biểu đồ, PDF, bộ LaTeX ZIP, mã commit và PR nếu có. Nếu còn cặp thí nghiệm nào chưa hoàn tất hoặc PDF chưa biên dịch được, ghi rõ phần còn thiếu và lỗi cụ thể. Chỉ báo cáo số liệu đã đo.
