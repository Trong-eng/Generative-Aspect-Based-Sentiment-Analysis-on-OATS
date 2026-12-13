# Chạy demo dashboard OATS

## Khởi động

Cài Node.js 24 LTS. Từ thư mục gốc của repo, chạy:

```sh
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

Mở [dashboard trên máy](http://127.0.0.1:5173/) rồi chọn tab **Review file & dashboard**. Dữ liệu có sẵn chứa kết quả dự đoán đã lưu của Paraphrase-T5, nên có thể chạy demo chỉ với frontend.

## Trình bày ví dụ Hotels trong report

1. Chọn **Domain → Hotels** và **Model → Paraphrase-T5**.
2. Bấm **Reviews file**, chọn tệp [hotels.jsonl](public/samples/domains/hotels.jsonl), rồi bấm **Analyze file**. Đường dẫn tính từ thư mục gốc repo là `frontend/public/samples/domains/hotels.jsonl`.
3. Chọn **Group by → Aspect category**, **Sort by → % negative** và nhập **20** ở **Minimum reviews**. Dashboard sẽ hiện 186 review và 9 khía cạnh đạt ngưỡng.
4. Bấm **See reviews for rooms design_features** hoặc tên khía cạnh trong bảng, rồi chọn **Negative** ở **Show reviews**. Trong 59 review nhắc đến thiết kế phòng, mô hình xếp 16 review vào nhóm tiêu cực (27%). Mở một review để đối chiếu nhãn với câu gốc.

## Đổi nguồn dữ liệu

- Với dữ liệu có sẵn, chọn **Hotels**, **Coursera** hoặc **Amazon_FF**, giữ **Paraphrase-T5** rồi bấm **Analyze**. Đổi domain sẽ bỏ lựa chọn tệp riêng trước đó.
- Để tải tệp thủ công, chọn domain trước và chọn tệp sau. Có thể dùng [Coursera](public/samples/domains/coursera.jsonl) hoặc [Amazon_FF](public/samples/domains/amazon_ff.jsonl).
- Muốn xem GAS-T5, nạp tệp `predictions.jsonl` có dự đoán GAS-T5 của lượt chạy tương ứng. Tệp có dự đoán sẵn được đọc trực tiếp, với các câu cùng `review_id` được gộp thành một review.
- Muốn thử văn bản thô, nạp [CSV mẫu 30 review](public/samples/hotels_reviews_sample.csv). Với cấu hình mặc định, ứng dụng dùng quy tắc từ khóa để minh họa thao tác.

Nhấn **Ctrl+C** trong terminal để dừng demo.
