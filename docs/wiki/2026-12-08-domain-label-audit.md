# Bổ sung nhãn train cho Amazon Fine Foods và Hotels

Ngày 2026-12-08, nhóm thử lại cách bổ sung nhãn đã dùng trong [pilot Coursera](2026-12-04-core-experiments.md). Mỗi domain có một cặp mô hình. Baseline dùng nhãn OATS gốc. Bản sửa dùng cùng các câu train, chỉ thay quadruple ở những câu đã duyệt. Cả hai đều được chấm bằng exact-match micro precision, recall và F1 trên toàn bộ tập dev của domain đó. Một dự đoán đúng cần khớp cả target, aspect, opinion và sentiment trong cùng câu.

## Thiết kế ngày 2026-12-08

| Domain | Câu train | Câu train rỗng nhãn trước khi duyệt | Review dev | Câu dev | Quadruple dev |
|---|---:|---:|---:|---:|---:|
| Amazon Fine Foods | 7.379 | 2.110 | 185 | 910 | 836 |
| Hotels | 7.815 | 2.490 | 184 | 987 | 1.139 |

Nhóm dùng `Amazon_FF.xml` và `Hotels_corr.xml` ở bản dữ liệu `RiTUAL-MBZUAI/OATS-ABSA@2089631`, chia theo review với `clean_split`, seed 42. Tất cả lượt bắt đầu từ `google-t5/t5-small@df1b051c49625cf57a3d0d8d3863ed4d13564fe4`, dùng AdamW, learning rate `5e-4`, batch 8 và 240 bước. Giống Coursera, 1.920 vị trí train trong mỗi lượt bao gồm toàn bộ câu đã sửa. Baseline cũng thấy những câu này ở đúng vị trí đó với nhãn gốc. Khi chấm dev, mô hình dùng greedy decoding với giới hạn 80 token đầu ra. [Mã huấn luyện](../../experiments/core/run.py)

## Nhãn thử nghiệm ngày 2026-12-08

| Domain | Câu train thêm nhãn | Số review có câu sửa | Quadruple thêm | Tích cực | Tiêu cực | Tổng quadruple trên 1.920 câu, gốc → sửa |
|---|---:|---:|---:|---:|---:|---:|
| Amazon Fine Foods | 45 | 43 | 49 | 34 | 15 | 1.666 → 1.715 |
| Hotels | 45 | 41 | 57 | 36 | 21 | 2.225 → 2.282 |

Hai lượt rà soát tìm câu train đang rỗng nhãn, đọc các câu lân cận trong cùng review và đối chiếu cách ghi aspect, target và opinion với các ví dụ train đã có nhãn. Chín câu Amazon và bốn câu Hotels có ví dụ cùng văn bản đã gắn nhãn trong train. Những câu còn lại được chọn có chủ đích, ưu tiên nhận xét rõ ràng. Cách kiểm tra ranh giới cụm từ cũng làm mẫu Hotels thiên về những cụm không dính dấu câu. Các tệp chỉnh sửa ghi lại từng ID, văn bản nguồn, nhãn cũ, nhãn mới và lý do. [Nhãn Amazon](../../experiments/core/amazon_ff_train_corrections.json) · [Nhãn Hotels](../../experiments/core/hotels_train_corrections.json)

Ngày 2026-12-08, hai tác nhân AI đổi domain cho nhau để đọc lại độc lập cả 90 câu train, không xem dev hoặc dự đoán của mô hình. Lượt đọc thứ hai xác nhận mọi quadruple của 39/45 câu Amazon và 42/45 câu Hotels. Các con số dưới đây dùng bản nhãn đã chốt tại `Trong-eng/Generative-Aspect-Based-Sentiment-Analysis-on-OATS@9cc4555`. Trước khi dùng các bản nhãn này làm dữ liệu chuẩn, nhóm có thể ưu tiên chín câu sau cho người gán nhãn phân xử.

- **Amazon.** Ở `577: 1`, “My household hated it” nối tiếp nhận xét về hương vị, nên `food quality` là một cách đọc khác cho `food general`. Ở `514: 3` và `522: 3`, cần quyết định tác giả khen sản phẩm hay món đã chế biến. Hai câu `391: 0` và `587: 3` có nhiều cách xác định target. Câu `430: 0` thuật lại lời bác sĩ thú y, trong khi các ví dụ train tương tự dùng hai aspect khác nhau.
- **Hotels.** Ở `230: 4`, “terrible experience” có thể chỉ cả khách sạn hoặc dịch vụ xử lý đặt phòng. Ở `1473: 2` và `1475: 5`, cần quyết định có ghi thêm một cụm opinion tiêu cực cho cùng dịch vụ hay không.

## Kết quả trên toàn bộ dev ngày 2026-12-08

| Domain | Nhãn train | Precision | Recall | Exact F1 | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|
| Amazon Fine Foods | Gốc | 15,18% | 15,91% | 15,54% | 133 | 743 | 703 |
| Amazon Fine Foods | Bổ sung | 14,93% | 16,75% | 15,78% | 140 | 798 | 696 |
| Hotels | Gốc | 25,43% | 27,48% | 26,41% | 313 | 918 | 826 |
| Hotels | Bổ sung | 27,19% | 28,09% | 27,63% | 320 | 857 | 819 |

- **Amazon Fine Foods.** Bản bổ sung tăng recall 0,84 điểm phần trăm, giảm precision 0,26 điểm và tăng exact F1 0,25 điểm. Các chênh lệch được tính trước khi làm tròn. Có thêm 7 TP và 55 FP, trong đó 17 FP tăng thêm ở những câu có nhãn dev rỗng. Riêng `food quality`, số dự đoán đúng tăng từ 27 lên 36 nhưng FP tăng từ 164 lên 322. Đây là nơi đáng rà soát khi phân biệt đánh giá chất lượng với đánh giá chung về sản phẩm. [Kết quả Amazon](../../experiments/core/amazon_ff_label_results.json)
- **Hotels.** Bản bổ sung tăng precision 1,76 điểm phần trăm, recall 0,61 điểm và exact F1 1,22 điểm. Mô hình tìm đúng thêm 7 quadruple và giảm 61 FP. Trong đó, FP trên câu dev rỗng giảm từ 17 xuống 12. [Kết quả Hotels](../../experiments/core/hotels_label_results.json)

Các lượt ngày 2026-12-08 dùng một seed huấn luyện. Khi lấy mẫu lại 4.000 lần theo review và giữ cặp dự đoán baseline và bản sửa đi cùng nhau, khoảng bootstrap 95% cho chênh lệch exact F1 là **−2,19 đến +2,70 điểm** với Amazon và **−0,69 đến +3,17 điểm** với Hotels. Cả hai khoảng đều chứa 0. Khi loại riêng các câu dev trùng văn bản với câu train có chỉnh sửa (2 Amazon và 3 Hotels), chênh lệch F1 vẫn lần lượt là +0,25 và +1,22 điểm. Phép kiểm tra này dùng dự đoán đã lưu trên cùng các mô hình. [Mã kiểm tra](../../experiments/core/verify.py)

Đối chiếu với [Coursera ngày 2026-12-05](2026-12-04-core-experiments.md), cả ba domain đều có exact F1 dev cao hơn baseline trong pilot seed 42. Cả precision, recall và exact F1 cùng tăng ở Coursera và Hotels. Amazon có sự đánh đổi giữa precision và recall. Bước xác nhận cho Hotels là lặp nhiều seed huấn luyện trên cùng phép chia theo review. Với Amazon, nên phân xử các câu còn mơ hồ và kiểm tra các FP mang aspect `food quality` trước khi mở rộng số câu được thêm nhãn.

## Chạy lại thiết kế ngày 2026-12-08

Từ thư mục gốc của repo, đặt checkpoint gốc ở `artifacts/core_experiments/t5-small`. Các lệnh sau tạo hai thư mục mới cho lượt chạy lại, mỗi thư mục chứa dự đoán từng câu, checkpoint và bản sao nhãn dùng khi train.

```bash
git submodule update --init
for domain in amazon_ff hotels; do
  run_dir="artifacts/core_experiments/replay_2026_12_08/$domain"
  PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m experiments.core.run \
    --domain "$domain" --arms baseline corrected --device mps \
    --seed 42 --steps 240 --batch-size 8 --output "$run_dir" &&
    python3 -m experiments.core.verify "$run_dir" --domain "$domain"
done
```

[Quay về mục lục](index.md)

Ngày 2026-12-08, nhóm tiếp tục duyệt 135 câu của ba domain, chốt phiên bản nhãn mới và đánh giá các cặp mô hình trên test. Số dev phía trên thuộc phiên bản nhãn thí điểm. [Bản nhãn cuối và đối chứng trên test](2026-12-08-final-test.md)
