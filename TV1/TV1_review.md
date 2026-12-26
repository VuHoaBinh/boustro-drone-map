# Kết quả review của TV1

## T34, T42

- **TV2, hướng quét:** hàm `min_width` dùng ngưỡng tuyệt đối `1e-12` khi tăng chỉ số đối cực. Với các điểm dưới đây, hàm trả bề rộng 0 và góc 135°, dù bao lồi có bề rộng xấp xỉ 1. Ngưỡng diện tích cố định phụ thuộc đơn vị tọa độ.
- Thử so sánh diện tích bằng dấu `>` và chặn số bước của con trỏ bằng `j < i + m`. Bản thử trả bề rộng 1 cho ca này và khớp phép duyệt mọi cạnh trên 400 bộ điểm ở bốn thang đo. Đây là đề xuất để TV2 kiểm tra và đồng bộ các bản sao của hàm.
- Phân tích quay thước cặp cần phân biệt chi phí dựng bao lồi O(n log n) với chi phí quay thước O(m) trên bao lồi. Việc giảm bề rộng giúp giảm số lượt theo mô hình đều, chưa tối thiểu hóa tổng chiều dài hay số lần quay sau khi ghép.
- **TV3, GTSP:** bảng kết quả cũ dùng 140 mẫu trên vùng mẫu. Bản TV1 hiện dùng 104 mẫu sau kiểm tra độ phủ. Báo cáo ghép dùng kết quả chạy lại và mốc Held–Karp trên cùng tập mẫu. OR-Tools có giới hạn thời gian, kết quả có thể thay đổi.
- **TV4, thực nghiệm:** các bảng cũ dùng số liệu trước khi bổ sung lượt để phủ phần thiếu. Đã chạy lại 30 vùng × 3 phương pháp bằng phần TV1 tổng hợp và mã dùng chung hiện có của TV2–TV4. CSV và bảng trong báo cáo ghép dùng cùng kết quả. Trung bình mức giảm chiều dài theo vùng của GTSP so với TSP là 11,73%, GTSP ngắn hơn trên 28/30 vùng. Độ phủ được làm tròn theo mô hình vệt vuông và ngưỡng diện tích.

Ca tái hiện TV2 dùng các hàm trong mục mã dùng chung của notebook TV1

```python
p = [(0, 0), (1e-12, -1e-12), (1, 0), (1, 1), (0, 1)]
print(min_width(p))
```

Các đối chiếu trên ghi nhận phiên bản tại thời điểm rà soát. Kết quả mẫu của phần phân rã được lưu trong `TV1/results/tv1_sample.json`.
