# Đối chứng sửa nhãn trên tập test OATS

## Kết quả cho báo cáo cuối kỳ ngày 2026-12-08

**Bảng. Ảnh hưởng của việc bổ sung nhãn train đến Paraphrase T5-small trên toàn bộ tập test OATS chia theo review, seed 42.** Mỗi hàng ghi exact-match micro precision, recall và F1 theo phần trăm. Một quadruple khớp khi cả target, aspect, opinion và sentiment cùng đúng trong một câu. Hai lượt trong mỗi cặp dùng cùng checkpoint gốc và cùng 1.920 câu train theo đúng thứ tự.

| Domain | Câu test (review) | Nhãn train | Precision | Recall | Exact F1 | TP | FP | FN |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Amazon Fine Foods | 911 (185) | Gốc | 15,40 | 16,75 | 16,05 | 134 | 736 | 666 |
| Amazon Fine Foods | 911 (185) | Bổ sung | 15,40 | 17,50 | 16,38 | 140 | 769 | 660 |
| Coursera | 894 (185) | Gốc | 15,74 | 16,25 | 15,99 | 130 | 696 | 670 |
| Coursera | 894 (185) | Bổ sung | 21,80 | 18,50 | 20,01 | 148 | 531 | 652 |
| Hotels | 991 (186) | Gốc | 26,04 | 28,86 | 27,38 | 318 | 903 | 784 |
| Hotels | 991 (186) | Bổ sung | 26,79 | 28,22 | 27,49 | 311 | 850 | 791 |

Chênh lệch dưới đây tính từ số gốc trước khi làm tròn, theo điểm phần trăm. Cột cuối bỏ các câu test có văn bản trùng với câu train được bổ sung nhãn. Bảng chính giữ nguyên toàn bộ test.

| Domain | Δ precision | Δ recall | Δ exact F1 | Khoảng bootstrap 95% của Δ F1 | Δ F1 sau khi bỏ câu trùng (số câu bỏ) |
|---|---:|---:|---:|---:|---:|
| Amazon Fine Foods | −0,0008 | +0,75 | +0,34 | [−1,60; +2,36] | +0,34 (1) |
| Coursera | +6,06 | +2,25 | +4,02 | [+1,80; +6,16] | +4,12 (7) |
| Hotels | +0,74 | −0,64 | +0,11 | [−2,12; +2,24] | +0,10 (3) |

Trên test, Coursera tìm đúng thêm 18 quadruple và giảm 165 FP. Amazon tìm đúng thêm 6 quadruple, đồng thời tăng 33 FP, khiến precision gần như giữ nguyên. Hotels giảm 53 FP và mất 7 TP, nên precision tăng còn recall giảm. Chỉ Coursera có khoảng bootstrap của chênh lệch F1 nằm hoàn toàn trên 0. Khoảng này phản ánh biến động khi lấy lại mẫu review ở **một seed huấn luyện**. Việc xác nhận độ ổn định giữa nhiều seed cần các lần train độc lập. Mốc đối chiếu trong bảng là T5-small ở cùng giao thức; kết quả T5-base trên các tập TXT có sẵn thuộc một thí nghiệm riêng.

Ngày 2026-12-08, phép kiểm tra độc lập dựng lại tập test từ XML, đối chiếu từng ID, văn bản và quadruple tham chiếu, phân tích lại chuỗi do từng mô hình sinh và đếm lại TP/FP/FN trên cả 2.796 câu thuộc 556 review. Tổng số và chỉ số khớp kết quả chấm. Các file dự đoán nằm ở `artifacts/core_experiments/final_label_test_20261208/<domain>/test/`. [Kết quả đầy đủ, khoảng bootstrap và SHA-256](../../experiments/core/final_test_results.json) · [Mã chấm test](../../experiments/core/evaluate_pair.py)

## Thiết kế chốt ngày 2026-12-08, trước khi chấm test

Mỗi domain có hai mô hình Paraphrase T5-small với seed 42. Baseline học nhãn gốc; mô hình thứ hai học các nhãn train đã duyệt lần cuối. Cả hai bắt đầu từ cùng trọng số T5-small, dùng AdamW, learning rate `5e-4`, batch 8 và 240 bước. Lịch train gồm 1.920 câu của riêng domain, theo đúng danh sách và thứ tự của baseline đã lưu. Danh sách này đã ưu tiên đưa 45 câu ứng viên ban đầu vào cả hai lượt, kể cả các câu về sau được rút bổ sung. Kết quả đo tác động của việc đổi nhãn trong lịch train này. [Pilot Coursera](2026-12-04-core-experiments.md) · [Pilot Amazon và Hotels](2026-12-08-domain-label-audit.md)

Ngày 2026-12-08, quy tắc chọn checkpoint được ấn định trước khi chấm. Giữ nguyên checkpoint baseline. Dùng lại checkpoint sửa nhãn nếu dữ liệu train gốc cộng bản sửa cuối giống toàn bộ dữ liệu đã dùng để train checkpoint đó. Khi nhãn thay đổi, train lại từ trọng số T5-small gốc trên lịch baseline, lấy checkpoint ở bước 240. Mô hình được chấm trên toàn bộ `clean_split/test` của domain, chia theo review từ XML OATS ở commit `2089631`. Hai lượt dùng cùng bộ giải mã greedy (tối đa 80 token) và cùng danh mục aspect từ train.

Chỉ số chính đã chọn là exact-match micro-F1 của quadruple. Precision, recall, TP/FP/FN và khoảng bootstrap 95% của chênh lệch F1 (lấy mẫu cặp theo review 4.000 lần, seed 42) giúp giải thích thay đổi. Kiểm tra bổ sung loại các câu test trùng văn bản với câu train sửa nhãn khi chuẩn hóa chữ hoa và khoảng trắng. Không dùng kết quả test để đổi nhãn, tham số hay chọn checkpoint trong phép so sánh này.

## Đợt duyệt nhãn ngày 2026-12-08

AI đọc lại toàn bộ 135 câu ứng viên cùng ngữ cảnh và nhãn đối chiếu trong train. Việc phân xử này chưa có xác nhận độc lập của người gán nhãn. Với mỗi câu, bản ghi cho biết quyết định cuối và có thể đối chiếu với nhãn đề xuất ban đầu.

| Domain | Đề xuất giữ nguyên | Sửa | Rút | Câu train bổ sung nhãn | Quadruple bổ sung |
|---|---:|---:|---:|---:|---:|
| Amazon Fine Foods | 38 | 3 | 4 | 41 | 45 |
| Coursera | 43 | 2 | 0 | 45 | 45 |
| Hotels | 42 | 2 | 1 | 44 | 57 |
| **Tổng** | **123** | **7** | **5** | **130** | **147** |

Ở Amazon, hai nhận xét chưa phân biệt rõ sản phẩm đóng gói với món đã chế biến được rút. Ở Coursera, hai cụm opinion được điều chỉnh ranh giới. Ở Hotels, một câu được rút do chưa phân biệt được aspect của khách sạn với dịch vụ đặt phòng. Các bộ nhãn cuối và lý do theo mã câu nằm ở [Amazon](../../experiments/core/final_labels/amazon_ff.json), [Coursera](../../experiments/core/final_labels/coursera.json) và [Hotels](../../experiments/core/final_labels/hotels.json).

Hai baseline Amazon và Hotels có SHA-256 của checkpoint ghi từ lượt train. Baseline Coursera được lưu từ pilot cũ, trước khi trường SHA-256 này được thêm vào metadata. Ngày 2026-12-08, trọng số baseline Coursera được khóa ở SHA-256 `19b9d992372699672570b1da48392b4894aacf6851dc2b6e7053e58c18bbbbb9` trước khi chấm test. Chạy lại baseline này trên dev cho đúng cả 916 bản ghi dự đoán đã lưu, gồm cả văn bản sinh và quadruple sau phân tích.

## Lệnh tái chạy

Ngày 2026-12-08, các lượt chạy dùng Python 3.12, PyTorch 2.12.0, Transformers 5.23.0 và MPS. Từ gốc worktree có checkpoint T5-small, các baseline và lịch train lưu trong `artifacts/core_experiments`, có thể chạy ở một thư mục output mới bằng Bash. Các file nhãn được chốt ở commit `c0c1ccd`.

```bash
set -e
root=artifacts/core_experiments
out="$root/replay_final_test"
export PYTORCH_ENABLE_MPS_FALLBACK=1
for domain in amazon_ff coursera hotels; do
  old="$root/domain_pairs_2026_12_08/$domain"
  extra=()
  if [ "$domain" = coursera ]; then
    old="$root/pilot"
    extra=(--legacy-baseline-sha256 19b9d992372699672570b1da48392b4894aacf6851dc2b6e7053e58c18bbbbb9)
  fi
  labels="experiments/core/final_labels/$domain.json"
  python3 -m experiments.core.run --domain "$domain" --arms corrected \
    --corrections "$labels" --train-order-from "$old/baseline/train_order.jsonl" \
    --output "$out/$domain/train"
  python3 -m experiments.core.evaluate_pair --domain "$domain" --baseline "$old/baseline" \
    --corrected "$out/$domain/train/corrected" --corrections "$labels" \
    --output "$out/$domain/test" "${extra[@]}"
done
```
