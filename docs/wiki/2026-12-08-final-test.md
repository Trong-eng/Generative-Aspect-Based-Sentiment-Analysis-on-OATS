# Đối chứng sửa nhãn trên tập test OATS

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

Hai baseline Amazon và Hotels có SHA-256 của checkpoint ghi từ lượt train. Baseline Coursera được lưu từ pilot cũ, trước khi trường SHA-256 này được thêm vào metadata. Ngày 2026-12-08, trọng số baseline Coursera được khóa ở SHA-256 `19b9d992372699672570b1da48392b4894aacf6851dc2b6e7053e58c18bbbbb9` trước khi chấm test.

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
