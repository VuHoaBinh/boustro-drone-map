# Boustrophedon decomposition & CCPP như bài toán GTSP

**Nhóm II – Chủ đề 5.** Lập đường bay phủ kín cho drone trên một vùng đa giác có vật cản (lỗ):

1. chia vùng thành các ô bằng **phân rã boustrophedon** (TV1);
2. sinh các cách quét zig-zag cho từng ô, rồi dựng đường nối tránh vật cản (TV2);
3. chọn **thứ tự ô và cách quét mỗi ô** bằng mô hình **GTSP** (TV3);
4. chạy thực nghiệm trên vùng ngẫu nhiên, dữ liệu mẫu của ethz-asl và một ruộng thật từ OpenStreetMap (TV4).

## Cài đặt

Cần Python ≥ 3.10.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
```

## Notebook

Mỗi notebook **tự chạy được một mình** (Restart & Run All). Không có gói Python riêng:
- mã của chủ notebook nằm ngay ở các mục giải thích;
- mã của thành viên khác được chép vào **mục 0** (ô thu gọn) để notebook chạy độc lập.

| Notebook | Người viết | Mã của mình | Nội dung |
|---|---|---|---|
| `TV1/TV1_phan_ra.ipynb` | TV1 | `types`, `region`, `decomposition`, `pipeline` | phân rã boustrophedon, kiểm tra, chạy trọn gói `plan()` / `main()` |
| `TV2/TV2_duong_quet.ipynb` | TV2 | `sweep`, `connect`, `metrics` (bản gọn ở mục 11) | hướng quét, zig-zag, đường nối, chỉ số, năng lượng |
| `TV3/TV3_thu_tu_o.ipynb` | TV3 | `ordering` | TSP, GTSP, Noon–Bean, Held–Karp, LNS, memetic, kiểm tra với vét cạn |
| `TV4/TV4_thuc_nghiem.ipynb` | TV4 | `bench`, `plot` | dữ liệu, benchmark, biểu đồ, ruộng OSM, GIF |
| [CCPP_nhom5_unknown.ipynb](final/CCPP_nhom5_unknown.ipynb) | Nhóm Unknown | Mục 0–6 | Phân rã, lập đường bay, kiểm thử và thực nghiệm |

Notebook TV2 viết mã từng bước ở mục 1–10. Bản gọn dùng chung (`sweep`, `connect`, `metrics`) nằm ở mục 11, và mục 0 của các notebook khác chép từ đó. **Sửa mã của ai thì chép lại ô tương ứng ở mục 0 của các notebook khác.**

Các phương pháp của `plan(region, d, home, method)`:

| `method` | Hướng quét | Thứ tự ô |
|---|---|---|
| `one_dir` | một hướng cho cả vùng | duyệt sâu (DFS) trên đồ thị kề (Choset) |
| `tsp` | một hướng | láng giềng gần nhất + 2-opt |
| `gtsp` (mặc định) | mọi hướng hợp lệ mỗi ô | GTSP, giải bằng LNS |
| `noon_bean` | mọi hướng hợp lệ | GTSP → ATSP (Noon–Bean) + OR-Tools |
| `memetic` | mọi hướng hợp lệ | GTSP, giải bằng thuật toán memetic |
| `exact` | mọi hướng hợp lệ | GTSP, quy hoạch động Held–Karp (≤ 14 ô) |

Trong notebook TV1 (hoặc TV3, TV4), `main()` nhận tham số kiểu dòng lệnh. Nó đọc `.yaml` (định dạng ethz-asl), `.geojson` (kinh độ/vĩ độ) hoặc `.json` `{"outer": [...], "holes": [...]}`:

```python
main(["--demo", "7", "--method", "gtsp", "--out", "duong_bay.png"])
main(["--input", "../TV4/data/osm_farmland_9588500.geojson", "--d", "21.6", "--out", "ruong.png"])
```

## Tái lập kết quả benchmark

Mở và chạy `TV4/TV4_thuc_nghiem.ipynb` (khoảng 3 phút nếu có `joblib`: `pip install joblib`; không có thì vẫn chạy được, chỉ lâu hơn). Notebook này ghi `TV4/results/benchmark.csv`, `TV4/results/tong_hop.json` và vẽ lại các hình trong `TV4/figures/`. Các bước:

- sinh 30 vùng: 0/1/2/4/6/8 lỗ, mỗi mức 5 seed;
- chạy `one_dir`, `tsp` và `gtsp` với $d$ bằng 5% kích thước vùng;
- so lại với TSP dùng hướng chung tốt nhất, có và không tính thời gian quay;
- thử thêm $d$ bằng 3% và 10%, rồi chạy trên ruộng OSM.

Kết quả chính: trên cùng phân rã tốt nhất, GTSP ngắn hơn TSP trung bình 9,1% (30/30 vùng). Với hướng mặc định, con số là 11,7%, nhưng mốc so sánh yếu hơn.

Mọi bộ sinh ngẫu nhiên đều có seed cố định. Thời gian chạy phụ thuộc máy, các số khác thì không.

## Cấu trúc thư mục

```
TVx/               notebook (.ipynb, chứa mã) + báo cáo LaTeX (.tex) + figures/
TV4/data/          dữ liệu vào (YAML của ethz-asl, GeoJSON từ OSM)
TV4/results/       kết quả benchmark (CSV) và bảng tổng hợp (JSON)
final/             sản phẩm nộp cuối (xem final/README.md)
```

## Biên dịch báo cáo

Mỗi file `.tex` biên dịch bằng pdfLaTeX (mặc định trên Overleaf), cần gói `babel-vietnamese` và font `vntex`:

```bash
cd TV1 && pdflatex TV1_bao_cao.tex && pdflatex TV1_bao_cao.tex
```

Hình trong `figures/` được sinh khi chạy notebook cùng thư mục.

## Nguồn dữ liệu

- `TV4/data/example_polygon_epfl_simple.yaml`: chép từ [ethz-asl/polygon_coverage_planning](https://github.com/ethz-asl/polygon_coverage_planning) (giấy phép GPL-3.0).
- `TV4/data/osm_farmland_9588500.geojson`: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), relation [9588500](https://www.openstreetmap.org/relation/9588500), giấy phép ODbL 1.0.

## Tài liệu chính

- H. Choset, "Coverage of known spaces: the boustrophedon cellular decomposition," *Autonomous Robots* 9, 2000.
- E. Galceran, M. Carreras, "A survey on coverage path planning for robotics," *Robotics and Autonomous Systems* 61, 2013.
- R. Bähnemann et al., "Revisiting boustrophedon coverage path planning as a generalized traveling salesman problem," *FSR 2019* (arXiv:1907.09224).
- C. E. Noon, J. C. Bean, "An efficient transformation of the generalized traveling salesman problem," *INFOR* 31, 1993.
