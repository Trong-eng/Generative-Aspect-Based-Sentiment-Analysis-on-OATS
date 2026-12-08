# Pilot ba cải tiến cho ASQP trên OATS

Ngày 2026-12-04, nhóm dùng nhánh `codex/oats-core-experiments` tách từ `Trong-eng/Generative-Aspect-Based-Sentiment-Analysis-on-OATS@1789d28` và dữ liệu `RiTUAL-MBZUAI/OATS-ABSA@2089631` để thử ba thay đổi đối với Paraphrase-T5. Câu hỏi là mỗi thay đổi ảnh hưởng thế nào đến exact-match micro-F1 trên Coursera.

## Cách đo đã chọn ngày 2026-12-04

- Tập đo gồm 916 câu trong 185 review của Coursera dev, chia theo review với seed 42.
- Bốn lượt dùng T5-small từ cùng checkpoint gốc và cùng số bước huấn luyện. Nhóm chọn T5-small để thử trên Apple M3.
- Baseline học từ Coursera. Ba lượt còn lại lần lượt thay nhãn train đã duyệt, thêm loss nhận diện vị trí đầu/cuối của target và opinion, và dùng dữ liệu train của cả ba domain có tiền tố domain.
- Exact F1 dùng cùng bộ so khớp trong mã dự án tại commit `1789d28`. Bộ chấm đòi bốn trường cùng khớp trong một câu. Xem thêm [bộ chấm micro-F1](../../capstone/evaluation/metrics.py) và [quy tắc chia tập theo review](../../capstone/data/splitting.py).

## Kết quả ngày 2026-12-05


| Cấu hình | Precision | Recall | Exact F1 | Chênh lệch F1 | F1 aspect–sentiment | FP trên câu rỗng |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 17,42% | 18,09% | 17,75% | | 38,91% | 165 |
| Thêm 45 nhãn train | 22,25% | 18,84% | **20,40%** | +2,65 điểm | **39,73%** | 125 |
| Thêm loss vị trí cụm từ | 19,31% | 17,97% | 18,61% | +0,86 điểm | 37,61% | 144 |
| Học chung ba domain | 14,44% | **21,93%** | 17,41% | −0,34 điểm | 35,91% | 314 |
| Baseline và lọc theo câu nguồn | 19,76% | 18,09% | 18,89% | +1,14 điểm | 35,96% | 149 |

- Ngày 2026-12-05, lượt sửa nhãn có thêm 6 TP và bớt 161 FP so với baseline. Khi bỏ 7 câu dev trùng văn bản với các câu được bổ sung nhãn ở train, baseline đạt 17,04% và lượt sửa nhãn đạt 19,77%, chênh 2,73 điểm. Toàn bộ 45 chỉnh sửa chỉ thêm nhãn vào câu train rỗng sau một lượt duyệt, gồm 41 nhãn tích cực và 4 nhãn tiêu cực. Đây là bản nhãn thử nghiệm chờ người thứ hai xác nhận. [Manifest nhãn](../../experiments/core/coursera_train_corrections.json)
- Ngày 2026-12-05, lượt thêm loss học vị trí tăng exact F1 0,86 điểm. Các nhãn vị trí được suy ra từ cụm từ khớp duy nhất trong câu và offset của tokenizer. Bộ sinh vẫn xử lý các cụm ngầm định. Lượt học chung đạt recall cao nhất và thêm 357 FP khi số câu Coursera được đưa vào train giảm một nửa. Hai cấu hình có khoảng bootstrap 95% theo review của chênh lệch F1 đi qua 0. Lượt sửa nhãn có khoảng +0,30 đến +5,00 điểm trên chính tập dev này. Bootstrap phản ánh thay đổi mẫu review cho các dự đoán đã lưu. Biến động theo seed huấn luyện cần lượt chạy lặp. [Mã học vị trí](../../experiments/core/span.py) · [Kết quả đã kiểm tra](../../experiments/core/pilot_results.json)
- Ngày 2026-12-05, phép lọc cả target và opinion tường minh trên câu nguồn bỏ 99 FP và giữ đủ 146 TP của baseline. F1 aspect–sentiment giảm từ 38,91% xuống 35,96%. Vì dashboard dựa vào cặp này, nên đo cả hai chỉ số khi cân nhắc đưa phép lọc vào sản phẩm. [Quy tắc lọc và chấm lại](../../experiments/core/verify.py)

## Ưu tiên rút ra ngày 2026-12-05

Nhóm có thể xác nhận lại 45 nhãn rồi chuyển thí nghiệm baseline và dữ liệu đã sửa lên T5-base. Giữ cố định các review thuộc dev/test và lặp các seed huấn luyện. Với học đa domain, kết quả ngày 2026-12-05 chỉ mô tả việc thay một nửa số câu Coursera trong cùng ngân sách bước. Một câu hỏi tiếp theo là liệu khởi động bằng ba domain rồi fine-tune trên đủ số câu Coursera có giữ được mức tăng recall hay không.

## Quyết định ngày 2026-12-08

Nhóm dừng hướng trộn dữ liệu Amazon, Coursera và Hotels, kể cả đề xuất khởi động đa domain ngày 2026-12-05. Các lượt mới trên Coursera so sánh baseline, bổ sung nhãn train và học vị trí cụm từ. Kết quả bốn lượt ngày 2026-12-05 được lưu trong [bảng pilot](../../experiments/core/pilot_results.json). Có thể tái chạy thiết kế lịch sử tại commit `7175c6f`.

Cũng trong ngày 2026-12-08, nhóm áp dụng cách rà soát nhãn train cho Amazon Fine Foods và Hotels. Mỗi domain được huấn luyện và đánh giá riêng. [Đối chiếu hai cặp baseline và bản sửa](2026-12-08-domain-label-audit.md)

## Chạy ba cấu hình Coursera

Lượt ngày 2026-12-04 đến 2026-12-05 dùng Python 3.12.5, PyTorch 2.12.0, Transformers 5.23.0, Tokenizers 0.23.3 và NumPy 1.26.4. Checkpoint gốc là `google-t5/t5-small` tại revision `df1b051c49625cf57a3d0d8d3863ed4d13564fe4`. Các trọng số được lưu riêng tại `artifacts/core_experiments/t5-small`. Smoke test riêng với Transformers 4.57.6 chạy một bước trên CPU.

Đặt checkpoint và tokenizer vào thư mục trên rồi chạy các lệnh dưới đây từ thư mục gốc của worktree.

```bash
git submodule update --init
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m experiments.core.run \
  --device mps --seed 42 --steps 240 --batch-size 8 \
  --model artifacts/core_experiments/t5-small \
  --output artifacts/core_experiments/replay
python -m experiments.core.verify artifacts/core_experiments/replay
```

Ngày 2026-12-04, pilot dùng AdamW, learning rate `5e-4`, greedy decoding và tối đa 80 token đầu ra khi chấm dev. Các lượt riêng Coursera dùng cùng thứ tự 1.920 câu train. Lượt đa domain dùng 960 câu Coursera theo cùng thứ tự, xen 480 câu Amazon Fine Foods và 480 câu Hotels. Từng cấu hình tạo checkpoint, dự đoán, chỉ số và thứ tự câu train. [Mã chạy thí nghiệm](../../experiments/core/run.py) · [Mã kiểm tra và so sánh](../../experiments/core/verify.py)

Ngày 2026-12-05, nhóm khôi phục và đối chiếu byte theo SHA-256 của manifest mà pilot đã đọc. Một sửa đổi câu chữ trong phần lý do xuất hiện sau khi lượt chạy bắt đầu. Cả hai bản tạo ra cùng nhãn trên 7.175 câu train. Runner trong nhánh pilot lưu bản sao đúng byte của manifest vào mỗi thư mục kết quả để lần sau có thể kiểm tra lại trực tiếp. [Mã lưu manifest](../../experiments/core/annotation.py)

[Quay về mục lục](index.md)

Ngày 2026-12-08, hai ranh giới cụm opinion trong 45 câu train Coursera được duyệt lại và chỉnh sửa cho lượt đánh giá cuối. [Bản nhãn cuối và đối chứng trên test](2026-12-08-final-test.md)
