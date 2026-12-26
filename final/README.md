# Nhóm Unknown · Chủ đề 5

[CCPP_nhom5_unknown.ipynb](CCPP_nhom5_unknown.ipynb) trình bày cách lập đường bay phủ kín vùng có vật cản bằng phân rã Boustrophedon và mô hình E-GTSP.

| Họ và tên | MSHV |
|---|---|
| Nguyễn Mạnh Phú Quý | 2670359 |
| Dương Chấn Việt | 2670397 |
| Hoàng Ngọc Tuấn | 2670390 |
| Vũ Hòa Bình | 2670256 |

## Chạy notebook

Từ thư mục gốc của repo, dùng Python 3.10 trở lên và chạy các lệnh sau.

```bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab final/CCPP_nhom5_unknown.ipynb
```

Chọn **Restart Kernel and Run All Cells**. Các mục sau dùng lại hàm và dữ liệu từ các mục trước. Nếu có `joblib`, phần so sánh các hướng quét dùng tối đa hai luồng trong cùng tiến trình để tránh lỗi dọn thư mục tạm khi đóng kernel. Nếu thiếu `joblib`, notebook chạy tuần tự. Thời gian chạy và nghiệm của bộ giải giới hạn theo thời gian có thể thay đổi theo máy.

| Mục | Nội dung |
|---|---|
| 0 | Chuẩn bị môi trường, dữ liệu và hàm vẽ |
| 1 | Mô hình E-GTSP, phân rã Boustrophedon, cây AVL và kiểm thử hình học |
| 2 | Hướng quét, đường zig-zag, tránh vật cản và chia chuyến theo pin |
| 3 | TSP, quy hoạch động, Noon–Bean, kiểm tra bằng vét cạn và các thuật toán tìm kiếm |
| 4 | Ghép đường bay, đo độ phủ và so sánh với nghiệm chính xác |
| 5 | Thử nghiệm trên 30 vùng ngẫu nhiên, dữ liệu ETH Zürich và thửa ruộng OpenStreetMap |
| 6 | Kết luận và giới hạn của mô hình |

Notebook chứa sẵn hai bản đồ mẫu. Khi chạy, notebook tạo các thư mục sau trong thư mục làm việc của kernel.

- `data/` chứa bản đồ YAML và GeoJSON. Nếu tệp cùng tên đã tồn tại, notebook dùng bản có sẵn.
- `figures/` chứa biểu đồ và ảnh động mô phỏng đường bay.
- `results/benchmark.csv` ghi kết quả từng lần chạy. `results/tong_hop.json` tổng hợp các phép so sánh.

## Trước khi nộp

- Chạy lại toàn bộ notebook và kiểm tra kết quả phân rã ở mục 1, đường quét ở mục 2 và đối chiếu vét cạn ở mục 3.
- Rà soát báo cáo PDF, tài liệu tham khảo, MSHV, phụ lục phân công, tỷ lệ đóng góp có chữ ký và khai báo sử dụng AI.
- Kiểm tra video dài 20–25 phút, mỗi người trình bày ít nhất 4 phút và có tên trên màn hình. Thử mở liên kết trong `video_link.txt` khi chưa đăng nhập.
- Nộp mã nguồn hoặc liên kết Git kèm [README của repo](../README.md).
