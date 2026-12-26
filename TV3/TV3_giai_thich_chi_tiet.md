# Phần TV3: sắp thứ tự ô — cách làm và số liệu

Tài liệu này gom cả **cách làm** và **số liệu** của phần TV3 vào một chỗ: cách làm base, cách làm custom (đề xuất của nhóm), phần mở rộng, đối chiếu với đề (Chủ đề 5), cách chạy lại, và bảng số của từng ruộng ở phụ lục.

> **Về số liệu.** Cập nhật ngày 25/12/2026. Mọi số lấy từ kết quả chạy thật trên Kaggle, lưu trong `results/`.

---

## 0. Đã làm đủ chưa?

Dòng công việc: *"Sắp thứ tự ô: TSP greedy + 2-opt, GTSP, Noon–Bean → ATSP, lower bound, metaheuristic"*. **Cả năm phần đều đã có mã và unit test.**

| Phần | Đã làm gì | Mã | Test |
|---|---|---|---|
| TSP greedy + 2-opt | Láng giềng gần nhất, rồi 2-opt; thử mọi hướng quét chung và giữ hướng tốt nhất | `ordering/tsp.py` | `test_ordering_tsp.py` |
| GTSP có chọn hướng quét | Mỗi ô là một cụm, mỗi cách quét là một đỉnh; chọn cách quét bằng quy hoạch động | `ordering/problem.py`, `selector.py` | `test_ordering_core.py` |
| Noon–Bean → ATSP | Biến đổi, ánh xạ ngược, giải bằng OR-Tools hoặc LKH | `ordering/noon_bean.py` | `test_ordering_noon_bean.py` |
| Lower bound | Held–Karp cho GTSP, ra đúng giá trị tối ưu khi có **tối đa 14 ô** | `ordering/exact.py` | `test_ordering_core.py` |
| Metaheuristic | LNS, memetic, ACO, ILS, LNS + Q-learning | `ordering/metaheuristics.py`, `learning.py` | `test_ordering_metaheuristics.py` |

Cần nói rõ về lower bound: đề chỉ yêu cầu *"cho instance nhỏ"*, nên Held–Karp là đủ. Với bài trên 14 ô, nhóm **không có** cận dưới; khi đó chỉ so với lời giải tốt nhất từng tìm được.

---

## 1. Bài toán

Drone phải bay phủ kín một vùng có vật cản. Cả nhóm làm theo chuỗi sau:

```
vùng bay có lỗ
   → chia thành các ô không có vật cản (boustrophedon)          TV1
   → mỗi ô sinh nhiều cách quét zig-zag                         TV2
   → bay ô nào trước, mỗi ô dùng cách quét nào?                 TV3  ← phần này
   → ghép thành đường bay, đo độ phủ, độ dài, số lần quay
```

![Vùng bay được chia thành các ô, đường đỏ là thứ tự ghé](figures/tv3_tsp.png)

Phần TV3 khó vì **hai quyết định dính vào nhau**. Cách quét ngắn nhất của một ô có thể kết thúc ở góc xa ô kế tiếp, và phải bay thêm một đoạn dài mà không quét được gì. Với 10 ô và 16 cách quét mỗi ô đã có 10! · 16¹⁰ ≈ 4·10¹⁸ phương án, nên không thể thử hết.

**Chi phí** đi từ cách quét *u* sang cách quét *v*:

```
c(u, v) = đường bay nối ngắn nhất từ điểm ra của u tới điểm vào của v (tránh vật cản)
        + độ dài quét của v
        + λ · (số lần quay)          λ = 0 nếu chỉ tính độ dài
```

Vì `c(u,v)` chứa độ dài quét của *v*, còn `c(v,u)` chứa độ dài quét của *u*, nên chi phí **bất đối xứng**. Cộng mọi chặng, kể cả chặng về nhà, thì ra đúng chi phí của cả đường bay.

---

## 2. Cách làm base

### 2.1. TSP greedy + 2-opt

Mọi ô quét **cùng một hướng**, nên việc chính còn lại là chọn thứ tự ô.

1. Lấy một điểm đại diện trong mỗi ô. Khoảng cách giữa hai ô là đường ngắn nhất tránh vật cản.
2. **Greedy (láng giềng gần nhất):** từ nhà, luôn bay tới ô chưa ghé gần nhất.
3. **2-opt:** với mỗi đoạn của tour, thử bay đoạn đó theo chiều ngược lại. Nếu ngắn hơn thì giữ. Lặp tới khi không còn đoạn nào có lợi.
4. Làm lại với **mọi hướng quét chung**, giữ hướng cho đường bay ngắn nhất.

*Ví dụ 2-opt.* Nhà (0,0), A(10,10), B(10,0), C(0,10), tour đang là nhà → A → B → C → nhà. Hai cạnh nhà–A và B–C cắt nhau, tổng dài 14,1 + 14,1 = 28,3. Đảo đoạn A–B thì hai cạnh đó thành nhà–B và A–C, tổng dài 10 + 10 = 20. Tour giảm từ 48,3 xuống 40.

**Vì sao phải thử mọi hướng?** Nếu cố định đại một hướng thì base bị yếu đi một cách giả tạo, và so sánh không công bằng. Trên vùng mẫu, quét cố định 90° dài 242,65, còn hướng tốt nhất chỉ dài 218,55.

**Bảo đảm:** luôn ra đường bay hợp lệ, nhưng không bảo đảm tối ưu. Greedy tốn O(k²), mỗi lượt 2-opt tốn O(k²), với *k* là số ô.

### 2.2. GTSP: mỗi ô được chọn hướng riêng

Mỗi ô là một **cụm**; mỗi cách quét (hướng, điểm vào, điểm ra) là một **đỉnh** trong cụm. Phải tìm đường đi ngắn nhất từ nhà, qua **đúng một đỉnh của mỗi cụm**, rồi về nhà. Đây là mô hình E-GTSP của Bähnemann và cộng sự (FSR 2019) mà đề nêu.

GTSP là NP-khó: nếu mỗi cụm chỉ có một đỉnh thì nó chính là TSP.

### 2.3. Quy hoạch động: biết thứ tự thì chọn cách quét tối ưu

Đây là ý quan trọng nhất của phần base. **Khi thứ tự ô đã cố định, việc chọn cách quét giải được chính xác và nhanh.** Vì vậy mọi bộ giải chỉ cần tìm *thứ tự ô*, không phải đoán cách quét.

Ví dụ ba ô a, b, c, mỗi ô hai cách quét. Bảng chi phí (hàng: đi từ, cột: tới):

| | o | a₁ | a₂ | b₁ | b₂ | c₁ | c₂ |
|---|---|---|---|---|---|---|---|
| **o** (nhà) | – | 4 | 6 | 9 | 7 | 5 | 8 |
| **a₁** | 5 | – | – | 3 | 8 | 9 | 6 |
| **a₂** | 4 | – | – | 7 | 2 | 6 | 9 |
| **b₁** | 8 | 4 | 7 | – | – | 2 | 7 |
| **b₂** | 6 | 8 | 3 | – | – | 6 | 3 |
| **c₁** | 3 | 7 | 9 | 5 | 4 | – | – |
| **c₂** | 9 | 5 | 4 | 8 | 6 | – | – |

Với thứ tự a → b → c, tính lần lượt chi phí rẻ nhất để *đến* mỗi đỉnh:

| Bước | Tính | Kết quả |
|---|---|---|
| Tới a | đi thẳng từ nhà | a₁ = 4, a₂ = 6 |
| Tới b₁ | min(4 + 3, 6 + 7) | 7, qua a₁ |
| Tới b₂ | min(4 + 8, 6 + 2) | 8, qua a₂ |
| Tới c₁ | min(7 + 2, 8 + 6) | 9, qua b₁ |
| Tới c₂ | min(7 + 7, 8 + 3) | 11, qua b₂ |
| Về nhà | min(9 + 3, 11 + 9) | **12**: o → a₁ → b₁ → c₁ → o |

Chi phí tính toán là O(k·P²), với *P* là số cách quét mỗi ô. Nếu thử từng tổ hợp thì phải xét tới Pᵏ khả năng.

### 2.4. Noon–Bean: đổi GTSP thành ATSP

Mục đích: dùng được bộ giải TSP có sẵn (OR-Tools, LKH) mà không cần bộ giải GTSP riêng.

1. Trong mỗi cụm, nối các đỉnh thành **một vòng có chi phí 0**; cấm các cung khác trong cụm.
2. Cộng hằng số lớn **M** vào mọi cung giữa hai cụm, với M = (k + 1) · (chi phí lớn nhất) + 1.
3. Cung rời cụm từ đỉnh *x* được gán chi phí của đỉnh đứng **ngay sau x** trong vòng.

Nhờ bước 1 và 2, tour rẻ nhất sẽ vào một cụm, đi hết vòng miễn phí, rồi mới rời đi, vì rời cụm thêm lần nào là trả thêm M lần đó. Khi đi hết vòng, drone đứng ở đỉnh ngay trước đỉnh đã vào. Bước 3 vì thế trả lại đúng chi phí của đỉnh đã vào.

**Đổi ngược:** cách quét được chọn là đỉnh *đầu tiên* gặp trong mỗi cụm.

*Với ví dụ trên:* k = 3, chi phí lớn nhất là 9, nên M = 37. Tour ATSP tối ưu tốn 160 = 4 · 37 + 12. Trừ 4M thì được đúng 12.

**Bảo đảm:** phép biến đổi giữ nguyên lời giải tối ưu (có chứng minh trong báo cáo). Nhưng OR-Tools và LKH giải bài ATSP đó chỉ là heuristic, nên kết quả cuối không chắc tối ưu.

### 2.5. Lower bound: Held–Karp cho GTSP

Để biết heuristic còn cách tối ưu bao xa, cần một mốc chắc chắn. Held–Karp tính:

```
D[S, v] = chi phí nhỏ nhất đi từ nhà, qua đúng các ô trong tập S, kết thúc ở cách quét v
        = min theo u của  D[S bỏ ô của v, u] + c(u, v)
```

Đáp án là min theo *v* của D[mọi ô, v] + c(v, nhà).

Nó cho **đúng giá trị tối ưu**, tức là cận dưới chặt nhất có thể. Cái giá là thời gian O(2ᵏ·N²) và bộ nhớ O(2ᵏ·N), với *N* là tổng số cách quét. Với P = 16, k = 14 cần khoảng 42 MB, còn k = 20 đã cần khoảng 3,8 GB. Vì vậy nhóm dừng ở 14 ô. Kết quả được đối chiếu với vét cạn trong unit test.

### 2.6. Metaheuristic

Mọi thuật toán đều xuất phát từ cùng lời giải tham lam và chỉ tìm thứ tự ô; quy hoạch động ở mục 2.3 lo phần cách quét.

| Thuật toán | Ý tưởng |
|---|---|
| **LNS** | Bỏ một số ô khỏi tour (tối đa 40%), chèn lại từng ô vào chỗ rẻ nhất. Đôi khi nhận phương án tệ hơn để thoát chỗ kẹt |
| **Memetic GA** | 20 thứ tự; lai ghép, đột biến, mỗi con được cải thiện cục bộ. Cùng họ với bộ giải mà Bähnemann dùng |
| **ILS** | Leo tới khi không cải thiện được nữa, xáo nhẹ, rồi leo lại |
| **ACO** (đàn kiến) | 10 con kiến mỗi đợt, mỗi con dựng một thứ tự ô; đoạn đường của lời giải tốt nhất được thêm mùi để đợt sau dễ đi theo. Con tốt nhất của đợt được leo cục bộ như ILS |
| **LNS + Q-learning** | LNS tự học nên phá kiểu nào, phá bao nhiêu |
| **LNS + chọn ngẫu nhiên** | Đối chứng, để biết việc *học* có ích thật hay không |

**Tham số của ACO** được chọn trên 10 vùng riêng (seed 201–210), thử đủ 144 tổ hợp, theo quy tắc đặt ra trước khi chạy. Tổ hợp được chọn cách lời giải tốt nhất 0,66%. Tổ hợp tốt nhất *không* leo cục bộ cách tới 6,47%, nên phần lớn chất lượng của ACO ở đây đến từ bước leo cục bộ.

*Một vòng LNS trên ví dụ trên.* Tour đang theo thứ tự a → c → b, chi phí tốt nhất là 22.

1. **Phá:** bỏ ô b. Hai ô còn lại tốt nhất là o → a₂ → c₁ → o, chi phí 15.
2. **Sửa:** chỗ chèn b rẻ nhất là giữa a và c, dùng b₂: o → a₂ → b₂ → c₁ → o, chi phí 17.
3. **Chọn lại cách quét** bằng quy hoạch động cho thứ tự a → b → c: còn **12**, đúng tối ưu.

### 2.7. Kết quả phần base

12 vùng ngẫu nhiên (7–26 ô), 30 seed, mỗi lần chạy 0,5 giây CPU. Số trong bảng là khoảng cách trung bình tới lời giải tham chiếu, càng nhỏ càng tốt. Tham chiếu là lời giải tối ưu của Held–Karp ở 4 vùng nhỏ, và lời giải tốt nhất từng thấy ở 8 vùng còn lại.

| Bộ giải | Cách tham chiếu | Lần chạy kém nhất | Trúng lời giải tốt nhất | Giây CPU thật |
|---|---|---|---|---|
| Noon–Bean + LKH | **0,13%** | 2,23% | 62% | **1,46** (vượt mức 0,5) |
| **LNS** | **0,33%** | 2,53% | 45% | 0,50 |
| ILS | 0,51% | 4,31% | 39% | 0,50 |
| LNS + Q-learning | 0,58% | 7,46% | 35% | 0,50 |
| LNS + chọn ngẫu nhiên | 0,58% | 5,75% | 35% | 0,50 |
| ACO | 0,80% | 12,19% | 47% | 0,50 |
| Memetic | 3,70% | 14,90% | 18% | 0,50 |
| TSP một hướng tốt nhất | 10,60% | | | |
| Noon–Bean + OR-Tools, khởi đầu từ lời giải tham lam | 13,70% | 17,98% | 0% | 0,52 |
| Noon–Bean + OR-Tools, tự khởi đầu | 14,02% | 17,98% | 0% | 0,54 |

Ở mỗi seed, cả chín bộ giải chạy ngay sau nhau. Lý do: một giây CPU trên máy đang bận làm được ít việc hơn, nên hai bộ giải đo ở hai thời điểm khác nhau thì không so được với nhau.

**Khi LNS được dùng đúng số giây CPU mà LKH đã dùng** (trung bình 1,36 giây, 30 seed):

| Bộ giải | Cách tham chiếu |
|---|---|
| **LNS cải tiến** (mục 3.A) | **0,07%** |
| Noon–Bean + LKH | 0,10% |
| LNS | 0,13% |

- **Chọn hướng riêng cho từng ô có ích:** TSP một hướng kém khoảng 10,6%.
- **Trong các bộ giải dùng đúng 0,5 giây, LNS tốt nhất**, và đạt đúng tối ưu (trung vị 30 lần chạy) ở cả 4 vùng biết lời giải tối ưu. Nó hơn Noon–Bean + OR-Tools, memetic và LNS + Q-learning có ý nghĩa thống kê. So với chọn ngẫu nhiên (p = 0,078), ACO (p = 0,094) và ILS (p = 0,22) thì **chưa đủ bằng chứng**.
- **LKH rất mạnh.** Khi thời gian bằng nhau, LNS cải tiến, LKH và LNS gần như ngang nhau, không cặp nào khác nhau có ý nghĩa thống kê (p ≥ 0,25). Cái lợi của LNS là dừng được bất cứ lúc nào, và dùng lại được cho giới hạn pin, nhiều drone và LaneSearch.
- **ACO tốt ở bài nhỏ, kém dần khi bài lớn:** gần 0% tới 17 ô nhưng 4,68% ở 26 ô, dù là bộ được chỉnh tham số kỹ nhất.
- **Q-learning không giúp ích:** đúng bằng chọn ngẫu nhiên. Gần hết cải thiện xảy ra trong 2–4% đầu của thời gian chạy; sau đó không còn phần thưởng để học.
- **Noon–Bean + OR-Tools yếu là do tìm kiếm, không phải do phép biến đổi.** Chỉ cần dời một đỉnh là vỡ vòng của cụm và bị phạt M, nên tìm kiếm cục bộ rất khó nhúc nhích. Cùng phép biến đổi đó mà giải bằng LKH thì gần tối ưu.

---

## 3. Cách làm custom

Custom gồm hai lớp. **Phần B là đóng góp chính.**

### 3.A. Làm LNS mạnh hơn (vẫn theo ô)

1. **Bỏ cách quét chắc chắn thừa.** Nếu thay cách quét *v* bằng *s* cùng ô mà tour không bao giờ dài hơn, dù ô trước và ô sau là gì, thì bỏ *v*. Có chứng minh là không mất lời giải tối ưu. Trên ruộng thật chỉ còn trung bình 25% số cách quét.
2. **Chèn chính xác.** LNS thường chèn một ô trong khi các ô khác giữ nguyên cách quét. Bản mới tính chi phí chèn khi *mọi ô khác cũng được chọn lại*, nhờ lưu sẵn bảng quy hoạch động đi xuôi và đi ngược.
3. **Không cần chỉnh tỉ lệ phá.** Đa số vòng phá ít ô, thỉnh thoảng phá rất nhiều.
4. **Biên dịch bằng Numba** để thử được nhiều vòng hơn trong cùng thời gian.

| Bộ thử không dùng khi phát triển | LNS thường | LNS cải tiến + rút gọn |
|---|---|---|
| 20 vùng ngẫu nhiên, cách lời giải tốt nhất từng thấy | 0,88% | **0,16%** |
| 57 bài chuẩn GTSPLIB, đạt lời giải tốt nhất đã công bố | 45/57 | **56/57** |

### 3.B. LaneSearch: đổi chính các đường quét

#### Base còn lãng phí ở đâu?

GTSP chỉ chọn trong các mẫu zig-zag **có sẵn** của từng ô. Dù sắp thứ tự hoàn hảo, ba thứ sau vẫn không sửa được:

- **Số đường bị làm tròn lên ở từng ô.** Ví dụ bề rộng quét 20 m, hai ô cạnh nhau mỗi ô rộng 25 m. Mỗi ô cần 2 đường, tổng cộng 4. Nếu quét liền cả 50 m thì chỉ cần 3 đường.
- **Vệt quét chồng nhau** ở chỗ hai ô giáp ranh.
- **Đã vào ô là phải quét xong** mới được ra.

Số đo cũng cho thấy điều này. Trên ruộng thật, chỉ cần quét cả ruộng theo một hướng, **không chia ô**, đã nhanh hơn hẳn GTSP theo ô (bảng ở dưới). Nghĩa là phần lãng phí nằm ở *các đường phải bay*, không chỉ ở thứ tự.

#### Ý tưởng

> Không giữ cố định các đường quét. Vừa tìm thứ tự, vừa **đổi chính tập đường phải bay**, miễn là vùng vẫn được phủ ít nhất 99,9%.

Mỗi đường quét là một cụm có hai đỉnh, ứng với hai chiều bay. Nhờ vậy dùng lại được toàn bộ phần GTSP ở trên.

#### Các bước

```
xuất phát: lấy GTSP theo ô và phương án quét một hướng cả ruộng;
           tỉa, xếp lại thứ tự, giữ phương án rẻ hơn
lặp tới khi hết 20 giây CPU:
    1. PHÁ    bỏ một nhóm đường nằm gần nhau
    2. PHỦ    lấp chỗ hở bằng các đường song song, theo một hướng chọn ngẫu nhiên
    3. TỈA    phần đường nào có vệt quét đã được đường khác phủ hết thì cắt bỏ
    4. XẾP    chèn chính xác các đường mới vào tour, rồi chạy LNS ngắn
    5. NHẬN   chỉ khi chi phí giảm VÀ độ phủ tính lại trên cả vùng vẫn đạt 99,9%
```

- **Phá:** chọn ngẫu nhiên một đường rồi bỏ *m* đường gần nó nhất. Số *m* thường nhỏ, thỉnh thoảng rất lớn. Với 20 đường: 23% số vòng chỉ bỏ 1 đường, và 24% số vòng bỏ từ 10 đường trở lên. Phá ít để tinh chỉnh, phá nhiều để thoát chỗ kẹt.
- **Phủ:** chỗ hở chỉ có thể nằm trong vệt của các đường vừa bỏ, nên không phải xét lại cả ruộng. Hướng mới là một hướng cạnh của ruộng, hoặc trục dài của chính mảnh hở. Đây là chỗ thuật toán tìm ra cách quét mà mô hình theo ô không có.
- **Tỉa:** ví dụ một đường dài 100 m mà vệt quét của 30 m đầu đã được đường khác phủ, thì rút xuống còn 70 m. Nếu cả vệt đã được phủ thì bỏ hẳn đường đó.
- **Xếp:** chi phí chỉ tính lại cho các đường mới, nên mỗi vòng nhanh. Trong 20 giây chạy được khoảng 800 vòng trên ruộng thật (trung vị).

#### Vì sao đúng?

- **Tỉa không làm hở.** Chỉ cắt phần mà đường khác đã phủ, nên tổng vùng được quét giữ nguyên. Báo cáo có chứng minh, và chứng minh thêm rằng mỗi đường chỉ cần xét một lần.
- **Không bao giờ tệ hơn lúc đầu**, vì chỉ nhận phương án rẻ hơn.
- **Kiểm tra độ phủ độc lập.** Trong lần chạy đầu có 1 trong 147 lượt chỉ phủ 99,1%, do thư viện hình học trả về hình lỗi mà không báo. Vì vậy trước khi nhận, độ phủ được tính lại trên cả vùng với tọa độ làm tròn. Sau khi sửa, mọi đường bay đều phủ ít nhất 99,9% và không ra ngoài vùng.
- **Không bảo đảm tối ưu.** Đây vẫn là heuristic.

#### Khác gì các bài báo?

Các công trình gần nhất mà nhóm đã tra đều chọn tập đường (hoặc tập mẫu quét) **trước**, rồi mới tối ưu. LaneSearch đổi tập đường **trong lúc** tối ưu thứ tự. Nhóm chưa rà soát hết tài liệu, nên chỉ gọi đây là *đề xuất của nhóm*, không khẳng định là đầu tiên.

#### Kết quả trên ruộng thật

Ứng dụng chụp ảnh, một drone, đủ 49 ruộng của lượt chạy cuối, trung vị 3 seed. Trung bình mỗi ruộng:

| Cách làm | Thời gian bay (s) | Độ dài (m) | Lần quay | Số đường | Đề xuất nhanh hơn |
|---|---|---|---|---|---|
| TSP theo ô (base a) | 434 | 2976 | 34,1 | 17,0 | 34,1% |
| GTSP theo ô (base b) | 410 | 2869 | 30,7 | 16,5 | 29,9% |
| TSP theo ô, có tỉa đường | 381 | 2595 | 30,3 | 16,0 | 23,4% |
| Mỗi ô theo hướng ít đường nhất | 371 | 2575 | 28,3 | 14,9 | 21,3% |
| Cả ruộng một hướng, không chia ô | 326 | 2287 | 24,4 | 13,1 | **9,4%** |
| **LaneSearch (đề xuất)** | **300** | **2195** | **20,1** | **12,3** | |

Cột cuối là trung bình của mức giảm trên từng ruộng, nên không bằng đúng tỉ lệ giữa hai số trung bình. Đề xuất nhanh hơn cả năm cách kia ở **49/49 ruộng**. Năng lượng (tính theo mô hình của TV2) giảm 31,4% so với TSP và 6,8% so với bay một hướng.

![Năm ruộng thật: TSP, một hướng, đề xuất](figures/tv3_nam_ruong.png)

**Độ ổn định, 30 seed, trên ba ruộng** (p < 0,001 ở cả ba):

| Ruộng | Một hướng (s) | Đề xuất (s), trung vị và IQR | Giảm | Lần tệ nhất lâu hơn lần tốt nhất |
|---|---|---|---|---|
| ee_field_117 | 191,6 | 169,4 (164,6–170,0) | 11,6% | 13,0% |
| ee_field_140 | 99,5 | 79,9 (76,3–80,9) | 19,7% | 22,8% |
| ee_field_168 | 74,3 | 73,7 (73,6–74,0) | 0,9% | 1,2% |

Dự định đo 10 ruộng nhưng mới xong 3.

**Năm chỉ số bắt buộc của đề**, trung bình trên 12 vùng ngẫu nhiên. Ở đây mục tiêu chỉ là độ dài, bề rộng quét 5 đơn vị:

| Cách làm | Độ phủ | Độ dài | Lần quay | Quét chồng | Thời gian tính (s) |
|---|---|---|---|---|---|
| TSP một hướng tốt nhất | 99,94% | 1511 | **78** | 36,9% | **34** |
| GTSP (LNS) | 99,93% | 1416 | 95 | 33,2% | 36 |
| **LaneSearch (đề xuất)** | 99,93% | **1066** | 82 | **4,8%** | 67 |

#### Các đường cách xa nhau, vậy có phủ hết không?

**Có, với khung ảnh vuông.** Đường vẽ trong hình chỉ là **đường tim** của drone. Máy ảnh chụp cả khung rộng 20 m, tức 10 m mỗi bên. Hai đường song song cách nhau không quá 20 m thì hai dải chạm nhau và không có khe hở. Khung ảnh cũng trùm ra trước 10 m, nên đường tim dừng cách biên 10 m mà ảnh vẫn tới biên.

Hình dưới là ruộng thật `ee_field_141`, mỗi hàng là một thời điểm. **Phần tối là chỗ chưa quét**, nét đứt là khung ảnh dưới drone. Bay xong mà còn sót thì sẽ còn vệt tối. Video: `video/chup_anh_ee_field_141.mp4`.

![Từng bước: TSP, một hướng, đề xuất](figures/tv3_buoc_chup_anh.jpg)

**Điều kiện này không đúng cho mọi thiết bị**, nên phải nói rõ:

- **Đầu phun và đĩa cắt không trùm hai góc ở đầu đường.** Vì vậy phun thuốc và robot cắt cỏ dùng vệt **tròn**, và mọi cách so sánh cũng phải phủ 99,9% theo vệt tròn.
- **Cách đề xuất dựa vào phần trùm ra trước nhiều hơn TSP.** Nếu chấm lại chính các đường bay *chụp ảnh* bằng vệt tròn thì TSP còn phủ 99,99%, đề xuất 99,48% (trung vị 49 ruộng, thấp nhất 98,24%). Nếu bằng một thanh ngang không có bề dày thì còn 99,74% và 96,50%. Máy ảnh có khung hẹp theo chiều bay thì phải bay dài thêm ở mỗi đầu đường.
- **Độ phủ được kiểm bằng hai cách độc lập:** tính bằng đa giác, và rải hàng chục nghìn điểm rồi đếm điểm được quét. Unit test bắt hai cách phải khớp nhau trong 0,1 điểm phần trăm.

- **Đường dày hơn không phải là tốt hơn.** Khi vùng đã được phủ, thêm đường chỉ là chụp lại chỗ cũ, tốn thêm pin và thời gian. Vì vậy mục tiêu là *phủ đủ với ít đường nhất có thể*.
- **Ngưỡng là 99,9%, không phải 100%.** Phần sót nhỏ được chấp nhận để khỏi bay thêm một chuyến cho vài mét vuông ở góc. Muốn chặt hơn thì tăng ngưỡng; khi so với PUGS nhóm dùng 99,99%.
- **Khi bay thật cần chừa dư.** Gió và sai số GPS làm lệch đường bay, và ghép ảnh cần các ảnh chồng lên nhau. Khi đó đặt khoảng cách đường nhỏ hơn 20 m; thuật toán không đổi.

#### Điểm yếu

- **Mốc công bằng nhất là "một hướng, không chia ô"**, chứ không phải TSP. So với mốc này chỉ hơn 9,4%, từ 0,3% tới 44% tùy ruộng.
- **Trên 20 vùng ngẫu nhiên thì gần như hòa** với mốc đó: chỉ nhanh hơn 0,7%, thắng 14/20 vùng.
- **Với ba drone**, tập đường được tối ưu cho *một* tour rồi mới chia cho ba drone. Vì vậy mức hơn mốc đó còn 5,3%, và ở một ruộng (`ee_field_140`) năng lượng tăng hơn gấp đôi, do dùng cả ba drone thay vì hai.
- **Chậm hơn base:** mỗi lần chạy tốn 20 giây CPU, chưa kể thời gian dựng hai phương án xuất phát.

---

## 4. Phần mở rộng

Đề gợi ý ba hướng: so sánh metaheuristic, ràng buộc năng lượng cho UAV, polygon canh tác thực tế. Nhóm làm cả ba.

### 4.1. So sánh các bộ giải GTSP

Đã trình bày ở mục 2.7: cùng thời gian chạy, 30 seed, có kiểm định Wilcoxon và hiệu chỉnh Holm.

### 4.2. Giới hạn pin và nhiều drone

Đường bay được chia thành các **chuyến**: rời nhà, quét vài ô, về nhà.

- **Pin:** một drone, mỗi chuyến không quá *B*. Cần tổng quãng đường nhỏ nhất.
- **Nhiều drone:** các chuyến bay cùng lúc. Cần chuyến *dài nhất* ngắn nhất, để cả đội xong sớm.

**Cắt tối ưu.** Với một thứ tự ô cho trước, quy hoạch động tìm chỗ cắt tốt nhất:

```
E[r][j] = kết quả tốt nhất khi quét j ô đầu bằng tối đa r chuyến
        = min( E[r−1][j],  min theo i<j của  E[r−1][i] ⊕ chi phí chuyến quét ô i+1..j )
⊕ là phép cộng khi giới hạn pin, là phép lấy max khi nhiều drone
```

**Tối ưu đồng thời.** Tour liền ngắn nhất chưa chắc dễ cắt nhất. Vì vậy LNS dùng công thức trên để chấm điểm mỗi thứ tự, tức là tìm thứ tự ô, cách quét và chỗ cắt cùng lúc.

Kết quả so với cắt tham lam (bay tới khi hết phần pin hoặc hết phần việc chia đều thì về), 12 vùng, 30 seed:

| Bài toán | Chỉ cắt tối ưu | Tối ưu đồng thời |
|---|---|---|
| Pin 1,1 B₀ | −2,2% | **−8,0%** |
| Pin 1,5 B₀ | −2,6% | **−5,2%** |
| Pin 2 B₀ | −2,3% | **−4,1%** |
| 2 drone | −9,3% | **−14,3%** |
| 3 drone | −25,2% | **−28,8%** |
| 4 drone | −34,7% | **−37,4%** |

B₀ là pin nhỏ nhất đủ quét riêng từng ô. Pin càng nhỏ thì lợi ích càng lớn, vì phải cắt nhiều hơn. Với nhiều drone, phần lớn lợi ích đến từ cách cắt.

### 4.3. Ruộng thật

Dùng **cả 49 ruộng có vật cản** trong bộ Fields2Benchmark (Hà Lan, Estonia, Litva), rộng 0,5–20,4 ha. Vật cản là ao nước, cụm cây, nhà ở.

![Vật cản thật trên ảnh chụp từ trên cao](figures/tv3_vat_can_that.png)

- Trong 45 ruộng giải được chính xác, LNS đạt đúng tối ưu ở 44 ruộng (trung vị 30 seed). Đa số chỉ có 4–10 ô, nên đây là bài dễ.
- Với ba drone, tối ưu đồng thời làm chuyến dài nhất ngắn hơn 20,3% so với cắt tham lam và 4,3% so với cắt tối ưu.

**Chọn cả hướng chia ô.** Đổi hướng chia thì các ô cũng đổi. Thử 5 hướng triển vọng nhất rồi giữ hướng tốt nhất:

| So sánh, tính theo thời gian chụp ảnh | Nhanh hơn |
|---|---|
| GTSP so với TSP, giữ nguyên hướng chia | 6,2% |
| GTSP có chọn hướng chia so với TSP giữ nguyên hướng | 11,3% |
| Cả hai cùng được chọn hướng chia (**so sánh công bằng**) | 6,1% |

### 4.4. Bốn ứng dụng

Thiết bị thật phải hãm, quay, rồi tăng tốc lại. Vì vậy chi phí đổi thành **thời gian**: T = độ dài / tốc độ + thời gian mỗi lần quay × số lần quay. Số lần quay giữa hai cách quét chỉ phụ thuộc đúng cặp đó, nên cộng thẳng được vào bảng chi phí, và mọi thuật toán giữ nguyên.

| Ứng dụng | Tốc độ | Một lần quay | Bề rộng quét | Mục tiêu | GTSP nhanh hơn TSP (49 ruộng, 10 seed) |
|---|---|---|---|---|---|
| Chụp ảnh | 10 m/s | 4 s | 20 m | tổng thời gian | 6,2% |
| Phun thuốc | 5 m/s | 3 s | 6 m | tổng thời gian, pin nhỏ | 1,2% |
| Cứu nạn | 12 m/s | 4 s | 30 m | ba drone xong sớm nhất | 7,3% |
| Robot cắt cỏ | 1 m/s | 5 s | 2 m | tổng thời gian | 0,4% |

- **Bề rộng quét càng lớn so với ruộng thì lợi càng nhiều**, vì khi đó phần bay nối giữa các ô chiếm tỉ lệ lớn. Robot cắt cỏ quét rất hẹp nên hầu như chỉ có quét, và GTSP gần như không giúp thêm.
- Bảng này so **GTSP theo ô** với TSP, **chưa phải LaneSearch**, và dùng khung ảnh vuông cho cả bốn ứng dụng.

**LaneSearch (đề xuất) trên cả bốn ứng dụng**, 49 ruộng thật. Phun thuốc và robot dùng vệt tròn, 1 seed; chụp ảnh và cứu nạn 3 seed. Năng lượng theo mô hình của TV2, quy ra km bay thẳng.

| Ứng dụng | Cách | Thời gian (phút) | Năng lượng (km) | Đề xuất giảm thời gian | Đề xuất giảm năng lượng | Hơn/hòa/kém |
|---|---|---|---|---|---|---|
| **Chụp ảnh** | TSP theo ô | 7,2 | 3,39 | 34,1% | 31,4% | 49/0/0 |
| | GTSP theo ô | 6,8 | 3,24 | 29,9% | 27,9% | 49/0/0 |
| | Ít lượt nhất mỗi ô | 6,2 | 2,92 | 21,3% | 17,8% | 49/0/0 |
| | Một hướng cả ruộng | 5,4 | 2,58 | 9,4% | 6,8% | 49/0/0 |
| | **Đề xuất** | **5,0** | **2,44** | | | |
| **Phun thuốc** | TSP theo ô | 29,5 | 7,80 | 12,8% | 12,1% | 49/0/0 |
| | GTSP theo ô | 29,2 | 7,75 | 11,7% | 11,4% | 49/0/0 |
| | Ít lượt nhất mỗi ô | 28,5 | 7,56 | 8,8% | 8,2% | 48/0/1 |
| | Một hướng cả ruộng | 26,8 | 7,07 | 2,3% | 1,0% | 41/1/7 |
| | **Đề xuất** | **26,4** | **7,03** | | | |
| **Cứu nạn, 3 drone** | TSP theo ô | 2,2 | 3,41 | 36,0% | 30,3% | 49/0/0 |
| | GTSP theo ô | 2,1 | 3,28 | 30,6% | 27,0% | 49/0/0 |
| | Ít lượt nhất mỗi ô | 1,7 | 2,85 | 13,9% | 14,4% | 48/1/0 |
| | Một hướng cả ruộng | 1,5 | 2,52 | 5,3% | 1,9% | 46/2/1 |
| | **Đề xuất** | **1,4** | **2,42** | | | |
| **Robot cắt cỏ** | TSP theo ô | 336,7 | 19,29 | 4,1% | 3,9% | 49/0/0 |
| | GTSP theo ô | 335,3 | 19,23 | 3,7% | 3,7% | 48/1/0 |
| | Ít lượt nhất mỗi ô | 333,8 | 19,15 | 2,9% | 2,9% | 47/0/2 |
| | Một hướng cả ruộng | **325,6** | **18,67** | **−0,1%** | **−0,2%** | 14/2/33 |
| | Đề xuất | 326,1 | 18,71 | | | |

- **Robot cắt cỏ: đề xuất thua một hướng 0,1%**, ở 33/49 ruộng. Vệt cắt chỉ 2 m nên một hướng tốt đã gần hết chỗ cải thiện. Với ứng dụng này nên dùng luôn một hướng.
- Tốc độ, thời gian quay và bề rộng quét là **giả định**, không phải số đo trên thiết bị thật.

**Video và hình trên ruộng thật.** Mỗi ứng dụng có một video trong `video/`: ba cách bay cùng lúc trên ảnh chụp từ trên cao. Ruộng được chọn là ruộng có mức giảm **trung vị**, không phải ruộng đẹp nhất. Thời gian trong video là số đo thật:

| Ứng dụng | Ruộng | TSP (s) | Một hướng (s) | Đề xuất (s) |
|---|---|---|---|---|
| Chụp ảnh | ee_field_141 | 169 | 124 | **110** |
| Cứu nạn, 3 drone | ee_field_82 | 192 | 139 | **123** |
| Phun thuốc | ee_field_141 | 605 | 542 | **529** |
| Robot cắt cỏ | ee_field_128 | 9939 | **9586** | 9595 |

*Phun thuốc, bốn thời điểm 25, 50, 75 và 100%:*

![Phun thuốc từng bước](figures/tv3_buoc_phun_thuoc.jpg)

*Cứu nạn bằng ba drone:*

![Cứu nạn từng bước](figures/tv3_buoc_cuu_nan_3_drone.jpg)

*Robot cắt cỏ:*

![Robot cắt cỏ từng bước](figures/tv3_buoc_robot_cat_co.jpg)

### 4.5. So với PUGS (ICRA 2026)

Đây là mốc duy nhất chạy từ **mã của chính tác giả**, trên 13 vùng của họ, 3 seed. Số dương là LaneSearch tốt hơn.

| Khi tối ưu | Cùng luật: không ra ngoài vùng, quay về chỗ cũ | Luật của họ: đường mở |
|---|---|---|
| Chỉ tính độ dài | **+6,0%**, hơn ở 12/13 vùng | **−1,4%**, chỉ hơn ở 2/13 vùng |
| Tính cả lần quay | **+10,7%**, hơn ở 13/13 vùng | **+3,7%**, hơn ở 12/13 vùng |

Nếu chỉ tính độ dài theo luật của họ thì **PUGS tốt hơn**. Ngược lại, PUGS không được thiết kế cho luật chung, nên cần đọc mức 6,0% một cách thận trọng. Đường gốc của họ còn có đoạn bay ra ngoài vùng, còn đường của nhóm thì không.

### 4.6. Ba drone, so với bốn bài báo trên bản đồ của họ

Bài MRCPP (2026) công bố bản đồ và đường bay của bốn phương pháp. Nhóm **không chạy lại mã của họ**: đo thẳng trên đường bay họ công bố, rồi cho LaneSearch bay cùng bản đồ, cùng điểm xuất phát, cùng bề rộng quét, 3 seed. Năng lượng tính bằng Wh theo mô hình drone 3,2 kg của họ; tính lại khớp số họ ghi ở cả 56 đường bay (sai dưới 0,1%).

| So với | Đề xuất phủ | Tổng năng lượng | Drone tốn nhất | Tổng độ dài |
|---|---|---|---|---|
| MRCPP 2026 | ít nhất bằng họ (78–92%) | giảm 3,5%, hơn 4/7 | giảm 17,6%, hơn 6/7 | giảm 1,6%, hơn 4/7 |
| EAMCMP 2024 | 99,9% | giảm 9,4%, hơn 5/6 | giảm 11,3%, hơn 4/6 | giảm 6,3%, hơn 2/6 |
| DARP+MST 2022 | 99,9% | **ngang** (tăng 0,1%), hơn 4/7 | ngang (giảm 0,7%), hơn 4/7 | **dài hơn 17,7%**, hơn 0/7 |
| POPCORN+SALT 2022 | 99,9% | giảm 36,3%, hơn 3/3 | giảm 41,3%, hơn 3/3 | dài hơn 4,6%, hơn 1/3 |
| MRCPP 2026 | 99,9%, họ vẫn 78–92% | **tăng 9,4%**, hơn 1/7 | giảm 5,9%, hơn 5/7 | dài hơn 10,4%, hơn 0/7 |

- **Chỉ có 3–7 bản đồ nên chưa đủ ý nghĩa thống kê** sau hiệu chỉnh Holm. Chỉ kết luận được là tiết kiệm hơn *trên các bản đồ này*.
- MRCPP chừa lề an toàn ở biên nên phủ ít hơn; LaneSearch thì không chừa. MRCPP tính trong 0,4–4 giây, LaneSearch dùng 20 giây CPU.

---

## 5. Đối chiếu với bảng phân công và với đề

### 5.1. Bảng phân công của nhóm (`PhanCong_Nhom_CCPP.xlsx`)

TV3 có 11 task. Mười task đã đủ sản phẩm, kể cả T26 và T37 là hai task *khuyến khích*. T46 (video) chưa làm.

| Task | Nội dung | Loại | Trạng thái |
|---|---|---|---|
| T04 | Tóm tắt E-GTSP và Noon–Bean | Bắt buộc | Đủ: báo cáo, mục Tóm tắt tài liệu |
| T16 | TSP greedy + 2-opt, một hướng quét | Bắt buộc | Đủ. Còn thử mọi hướng rồi giữ hướng tốt nhất, thay vì cố định một hướng |
| T17 | Mô hình GTSP, node = (hướng, điểm vào, điểm ra) | Bắt buộc | Đủ |
| T18 | Noon–Bean, giải bằng LKH **hoặc** OR-Tools, ánh xạ ngược | Bắt buộc | Đủ, dùng cả OR-Tools và LKH 2.0.12 |
| T19 | Held–Karp **hoặc** ILP, đo optimality gap | Bắt buộc | Đủ, dùng Held–Karp. ILP chỉ viết công thức, chưa giải |
| T20 | Unit test so với vét cạn, tới 8 ô | Bắt buộc | Đủ: `test_ordering_core.py` có ca 8 ô |
| T26 | Memetic GA / LNS / ACO so với Noon–Bean + LKH | Khuyến khích | Đủ: memetic, LNS, ACO, ILS, Q-learning, Noon–Bean + OR-Tools, Noon–Bean + LKH; 12 vùng, 30 seed (mục 2.7) |
| T33 | Báo cáo: mã giả, mô hình GTSP, biến đổi | Bắt buộc | Đủ |
| T35 | Báo cáo: NP-hard, Noon–Bean, lower bound | Bắt buộc | Đủ |
| T37 | Báo cáo: kết quả GA/LNS/ACO | Khuyến khích | Đủ: báo cáo, mục So sánh các bộ giải |
| T46 | Quay video phần TV3 | Bắt buộc | Chưa làm |

### 5.2. Yêu cầu của đề

| Đề yêu cầu | Trạng thái |
|---|---|
| **Tối thiểu:** TSP (greedy + 2-opt) và GTSP có chọn hướng quét | Đã có |
| **Tối thiểu:** bảng độ phủ, độ dài, số lần quay, overlap, thời gian tính | **Xong.** 12 vùng, 5 chỉ số: cách đề xuất ngắn hơn GTSP 24,5%, quét chồng 33,2% xuống 4,8%, phủ từ 99,90% |
| **Phân tích:** GTSP NP-hard, Noon–Bean sang ATSP | Đã có, kèm chứng minh |
| **Phân tích:** lower bound cho instance nhỏ | Đã có, Held–Karp tới 14 ô |
| **3.2:** tính đúng, độ phức tạp, đồ thị log–log, profiling, bộ nhớ, ablation, optimality gap | Đã có |
| **3.3:** ít nhất 30 lần chạy mỗi bài | Có ở phần so sánh bộ giải, pin và nhiều drone, và độ ổn định của LaneSearch (3 ruộng). Bốn ứng dụng theo ô: 10 seed. Bảng chính của LaneSearch, bảng hướng chia ô, MRCPP và PUGS: 3 seed. LaneSearch cho phun thuốc và robot: 1 seed |
| **3.3:** báo cáo median **kèm IQR** | Có trong báo cáo |
| **3.3:** kiểm định Wilcoxon, cùng thời gian chạy, ghi cấu hình máy | Đã có |
| **Mở rộng:** memetic GA, LNS | Đã có |
| **Mở rộng:** ACO | Đã có, tham số chọn trên 10 vùng riêng |
| **Mở rộng:** ràng buộc năng lượng, ruộng thật | Đã có |

Sweep-line O(n log n) và rotating calipers thuộc phần TV1 và TV2.

## 6. Chạy lại kết quả

Chạy từ thư mục `boustro-drone-map/`. Seed đặt sẵn trong mã. Kết quả thô nằm ở `TV3/results/`.

| Lệnh | Sinh ra |
|---|---|
| `python -m pytest TV3/tests` | 381 ca kiểm thử |
| `python TV3/chi_so_bat_buoc.py` | Bảng năm chỉ số bắt buộc |
| `python TV3/chinh_aco.py` | Tham số ACO |
| `python TV3/so_sanh_30_seed.py` | So sánh chín bộ giải |
| `python TV3/so_voi_lkh.py` | So với LKH khi dùng cùng số giây CPU |
| `python TV3/phan_tich.py do_phuc_tap` (hoặc `bo_nho`, `profile`, `do_nhay`) | Độ phức tạp, bộ nhớ, profiling, độ nhạy |
| `python TV3/cham_diem_cuoi.py` | LNS cải tiến trên vùng để dành và GTSPLIB |
| `python TV3/thi_nghiem_mo_rong.py`, `huong_chia_o.py` | Pin, nhiều drone; chọn hướng chia ô |
| `python TV3/chay_duong_quet.py`, `on_dinh_30_seed.py` | LaneSearch trên ruộng thật; độ ổn định |
| `python TV3/ung_dung.py`, `ung_dung_de_xuat.py` | Bốn ứng dụng: GTSP theo ô; LaneSearch |
| `python TV3/so_sanh_pugs.py` | So với PUGS |
| `python TV3/tai_mrcpp.py`, rồi `so_sanh_mrcpp.py` | Tải bản đồ của bài MRCPP rồi so sánh |
| `python TV3/tai_anh_ruong.py`, rồi `video_duong_bay.py` | Tải ảnh ruộng rồi vẽ video |
| `python TV3/bang_va_hinh.py` | Mọi bảng và hình của báo cáo |

- **Thư viện:** numpy, scipy, shapely, matplotlib, ortools, numba; thêm pyproj và pillow nếu tải ảnh ruộng, ffmpeg nếu vẽ video.
- **LKH** không nằm trong kho, vì giấy phép không cho phát tán lại. Tải ở trang của Helsgaun, biên dịch, rồi đặt biến môi trường `LKH` chỉ tới chương trình.
- **Bản đồ của bài MRCPP** không nằm trong kho, vì kho gốc không ghi giấy phép. `tai_mrcpp.py` tải về máy để đo.
- **Nguồn dữ liệu:** ruộng thật từ Fields2Benchmark (Mier và cộng sự, 2024, CC BY 4.0); ảnh chụp từ trên cao của Cục Đất đai và Không gian Estonia (Maa- ja Ruumiamet); vùng của PUGS theo giấy phép MIT.

## 7. Giới hạn

- Tốc độ, thời gian quay và bề rộng quét của bốn ứng dụng là giả định. Chưa bay thử thiết bị thật; mô hình chưa tính gió, độ cao và quỹ đạo cong khi quay.
- Với hơn 14 ô, khoảng cách được tính theo lời giải tốt nhất tìm được, không phải lời giải tối ưu.
- Các mốc theo ý tưởng của bài báo là bản cài đặt lại của nhóm, trừ PUGS được chạy từ mã của tác giả.
- Độ phủ 99,9% khi chụp ảnh chỉ đúng với khung ảnh vuông (mục 3.B).

---

## Phụ lục: số liệu từng ruộng

Mỗi số là trung vị 3 seed (phun thuốc và robot: 1 seed); sinh thẳng từ `results/duong_quet.json`, `ung_dung_de_xuat.json` và `doi_bay.json`. Năng lượng E = mét + 0,6 × bề rộng quét × số lần quay (mô hình của TV2).

### 1 drone chụp ảnh, 49 ruộng thật (10 m/s, quay 4 s, dải quét 20 m)

#### Trung bình

| Cách làm | Thời gian bay (s) | Tổng độ dài | Số lần quay | Số đường quét | Số chuyến | Năng lượng | Độ phủ thấp nhất |
|---|---|---|---|---|---|---|---|
| TSP theo ô | 434,0 | 2976 | 34,1 | 17,0 | 1,00 | 3385 | 99,90% |
| GTSP theo ô | 409,8 | 2869 | 30,7 | 16,5 | 1,00 | 3238 | 99,91% |
| TSP, có tỉa | 380,8 | 2595 | 30,3 | 16,0 | 1,00 | 2959 | 99,90% |
| Ít lượt nhất mỗi ô | 371,2 | 2575 | 28,3 | 14,9 | 1,00 | 2916 | 99,91% |
| Một hướng cả ruộng | 326,3 | 2287 | 24,4 | 13,1 | 1,00 | 2580 | 99,90% |
| **Đề xuất** | 300,4 | 2195 | 20,1 | 12,3 | 1,00 | 2438 | 99,90% |

#### Từng ruộng: thời gian bay (s)

| Tên | Ô | TSP theo ô | GTSP theo ô | TSP, có tỉa | Ít lượt nhất mỗi ô | Một hướng cả ruộng | **Đề xuất** | Hơn TSP | Hơn GTSP | Hơn một hướng | Độ phủ đề xuất |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ee_field_117 | 6 | 233,4 | 219,6 | 207,0 | 193,1 | 191,6 | 170,0 | 27,2% | 22,6% | 11,3% | 100,00% |
| ee_field_128 | 4 | 252,4 | 246,9 | 209,7 | 206,9 | 203,8 | 182,4 | 27,7% | 26,1% | 10,5% | 99,91% |
| ee_field_130 | 14 | 388,5 | 372,8 | 328,1 | 314,5 | 253,3 | 219,1 | 43,6% | 41,2% | 13,5% | 99,94% |
| ee_field_132 | 8 | 631,0 | 626,8 | 596,7 | 567,7 | 488,4 | 436,6 | 30,8% | 30,3% | 10,6% | 99,92% |
| ee_field_138 | 6 | 126,4 | 108,9 | 93,8 | 88,4 | 75,0 | 70,2 | 44,5% | 35,5% | 6,3% | 100,00% |
| ee_field_140 | 8 | 171,2 | 138,2 | 128,9 | 132,8 | 99,5 | 76,2 | 55,5% | 44,8% | 23,4% | 99,96% |
| ee_field_141 | 6 | 169,0 | 151,9 | 151,6 | 150,6 | 124,5 | 112,4 | 33,5% | 26,0% | 9,7% | 100,00% |
| ee_field_142 | 8 | 469,0 | 462,9 | 405,3 | 398,9 | 342,1 | 322,2 | 31,3% | 30,4% | 5,8% | 100,00% |
| ee_field_148 | 7 | 641,8 | 641,8 | 590,3 | 599,2 | 489,6 | 469,9 | 26,8% | 26,8% | 4,0% | 99,91% |
| ee_field_155 | 10 | 439,9 | 410,1 | 396,1 | 367,2 | 311,3 | 284,1 | 35,4% | 30,7% | 8,7% | 99,92% |
| ee_field_168 | 10 | 157,0 | 143,6 | 131,0 | 111,6 | 74,3 | 73,7 | 53,1% | 48,7% | 0,8% | 99,95% |
| ee_field_170 | 10 | 313,1 | 310,6 | 238,2 | 246,9 | 199,1 | 176,1 | 43,8% | 43,3% | 11,6% | 99,95% |
| ee_field_175 | 8 | 318,9 | 318,2 | 249,3 | 245,4 | 203,6 | 167,8 | 47,4% | 47,3% | 17,6% | 100,00% |
| ee_field_176 | 8 | 275,6 | 265,2 | 209,9 | 210,7 | 155,0 | 133,4 | 51,6% | 49,7% | 13,9% | 99,92% |
| ee_field_218 | 10 | 383,0 | 351,1 | 302,6 | 301,7 | 266,2 | 230,0 | 39,9% | 34,5% | 13,6% | 99,90% |
| ee_field_26 | 4 | 224,3 | 211,7 | 198,1 | 191,5 | 177,9 | 158,9 | 29,2% | 25,0% | 10,7% | 100,00% |
| ee_field_35 | 23 | 623,3 | 512,9 | 522,1 | 477,2 | 395,2 | 353,3 | 43,3% | 31,1% | 10,6% | 99,99% |
| ee_field_38 | 15 | 565,7 | 525,4 | 486,6 | 445,2 | 394,6 | 371,2 | 34,4% | 29,3% | 5,9% | 99,91% |
| ee_field_45 | 11 | 654,5 | 627,8 | 589,0 | 569,2 | 545,6 | 521,6 | 20,3% | 16,9% | 4,4% | 99,91% |
| ee_field_46 | 10 | 777,8 | 744,1 | 731,8 | 718,0 | 630,5 | 611,7 | 21,4% | 17,8% | 3,0% | 99,90% |
| ee_field_59 | 10 | 172,7 | 129,3 | 105,3 | 109,7 | 76,0 | 69,5 | 59,7% | 46,2% | 8,5% | 99,97% |
| ee_field_64 | 6 | 172,5 | 154,5 | 143,8 | 143,8 | 120,3 | 101,0 | 41,5% | 34,6% | 16,1% | 99,95% |
| ee_field_79 | 9 | 676,3 | 659,9 | 609,4 | 621,1 | 544,3 | 527,7 | 22,0% | 20,0% | 3,0% | 99,94% |
| ee_field_82 | 18 | 689,3 | 618,3 | 597,3 | 608,7 | 557,2 | 493,0 | 28,5% | 20,3% | 11,5% | 99,91% |
| ee_field_9 | 6 | 1552,2 | 1517,7 | 1504,0 | 1472,0 | 1339,5 | 1322,0 | 14,8% | 12,9% | 1,3% | 99,90% |
| ee_field_97 | 10 | 613,0 | 582,0 | 563,0 | 562,5 | 469,4 | 452,8 | 26,1% | 22,2% | 3,5% | 99,90% |
| lt_field_115 | 6 | 369,9 | 369,4 | 343,1 | 346,2 | 285,4 | 260,1 | 29,7% | 29,6% | 8,8% | 99,96% |
| lt_field_119 | 8 | 611,7 | 608,8 | 576,0 | 569,7 | 449,1 | 412,0 | 32,6% | 32,3% | 8,3% | 99,91% |
| lt_field_12 | 9 | 291,3 | 259,2 | 259,2 | 257,6 | 232,3 | 195,9 | 32,7% | 24,4% | 15,7% | 99,90% |
| lt_field_160 | 4 | 461,6 | 455,9 | 433,0 | 429,0 | 421,9 | 390,8 | 15,3% | 14,3% | 7,4% | 100,00% |
| lt_field_19 | 20 | 961,6 | 802,0 | 761,4 | 754,3 | 618,4 | 604,5 | 37,1% | 24,6% | 2,2% | 99,94% |
| lt_field_20 | 8 | 604,5 | 592,6 | 566,6 | 548,1 | 482,5 | 465,3 | 23,0% | 21,5% | 3,6% | 100,00% |
| lt_field_251 | 13 | 476,8 | 438,6 | 385,5 | 368,7 | 329,3 | 304,4 | 36,2% | 30,6% | 7,6% | 99,96% |
| lt_field_255 | 12 | 555,1 | 485,2 | 456,5 | 444,8 | 357,7 | 344,2 | 38,0% | 29,1% | 3,8% | 99,91% |
| lt_field_269 | 4 | 319,3 | 319,3 | 311,0 | 304,9 | 311,0 | 173,4 | 45,7% | 45,7% | 44,2% | 99,91% |
| lt_field_280 | 6 | 597,3 | 586,8 | 557,8 | 539,8 | 493,8 | 473,0 | 20,8% | 19,4% | 4,2% | 99,92% |
| lt_field_286 | 8 | 238,0 | 231,3 | 224,2 | 220,8 | 194,0 | 163,0 | 31,5% | 29,5% | 16,0% | 99,99% |
| lt_field_289 | 6 | 382,6 | 358,1 | 341,1 | 343,5 | 312,3 | 268,4 | 29,8% | 25,1% | 14,1% | 99,90% |
| lt_field_290 | 4 | 358,5 | 341,9 | 328,8 | 309,9 | 293,2 | 278,2 | 22,4% | 18,6% | 5,1% | 99,98% |
| lt_field_5 | 4 | 167,3 | 153,8 | 144,0 | 138,7 | 129,2 | 122,7 | 26,7% | 20,2% | 5,0% | 99,90% |
| lt_field_76 | 4 | 147,5 | 147,2 | 131,0 | 128,8 | 107,0 | 95,0 | 35,6% | 35,5% | 11,2% | 99,90% |
| lt_field_97 | 12 | 246,1 | 228,9 | 187,7 | 161,9 | 124,8 | 115,0 | 53,3% | 49,8% | 7,9% | 100,00% |
| nl_field_143 | 6 | 768,0 | 768,0 | 706,8 | 667,1 | 636,2 | 575,1 | 25,1% | 25,1% | 9,6% | 99,93% |
| nl_field_17 | 8 | 194,2 | 179,8 | 129,3 | 104,4 | 100,9 | 85,6 | 55,9% | 52,4% | 15,1% | 99,97% |
| nl_field_191476 | 8 | 494,9 | 445,3 | 445,1 | 389,0 | 367,6 | 292,0 | 41,0% | 34,4% | 20,6% | 99,90% |
| nl_field_338399 | 6 | 200,6 | 183,3 | 155,5 | 157,6 | 129,0 | 119,8 | 40,3% | 34,6% | 7,1% | 100,00% |
| nl_field_67 | 6 | 319,8 | 302,1 | 263,1 | 290,5 | 254,8 | 249,7 | 21,9% | 17,3% | 2,0% | 100,00% |
| nl_field_729253 | 6 | 433,1 | 401,8 | 340,3 | 340,3 | 323,1 | 322,0 | 25,7% | 19,9% | 0,3% | 100,00% |
| nl_field_89 | 4 | 372,5 | 368,2 | 321,3 | 316,7 | 309,6 | 302,8 | 18,7% | 17,8% | 2,2% | 100,00% |

### 3 drone cứu nạn, 49 ruộng thật (12 m/s, quay 4 s, dải quét 30 m)

#### Trung bình

| Cách làm | Thời gian chuyến về cuối (s) | Tổng độ dài | Số lần quay | Số đường quét | Số chuyến | Năng lượng | Độ phủ thấp nhất |
|---|---|---|---|---|---|---|---|
| TSP theo ô | 134,1 | 2880 | 29,3 | 13,8 | 2,98 | 3407 | 99,91% |
| GTSP theo ô | 125,9 | 2826 | 25,5 | 13,2 | 2,98 | 3284 | 99,90% |
| TSP, có tỉa | 103,0 | 2437 | 24,0 | 12,0 | 3,00 | 2866 | 99,91% |
| Ít lượt nhất mỗi ô | 100,7 | 2457 | 21,7 | 10,5 | 2,98 | 2846 | 99,93% |
| Một hướng cả ruộng | 90,3 | 2197 | 17,8 | 8,3 | 2,94 | 2518 | 99,90% |
| **Đề xuất** | 85,7 | 2143 | 15,4 | 8,2 | 2,94 | 2423 | 99,90% |

#### Từng ruộng: thời gian chuyến về cuối (s)

| Tên | Ô | TSP theo ô | GTSP theo ô | TSP, có tỉa | Ít lượt nhất mỗi ô | Một hướng cả ruộng | **Đề xuất** | Hơn TSP | Hơn GTSP | Hơn một hướng | Độ phủ đề xuất |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ee_field_117 | 6 | 72,9 | 62,7 | 59,0 | 59,0 | 54,4 | 53,8 | 26,2% | 14,2% | 1,0% | 99,99% |
| ee_field_128 | 4 | 113,7 | 113,7 | 93,7 | 74,1 | 70,0 | 69,1 | 39,2% | 39,2% | 1,4% | 100,00% |
| ee_field_130 | 14 | 122,3 | 109,0 | 95,2 | 90,6 | 67,1 | 58,2 | 52,5% | 46,7% | 13,3% | 100,00% |
| ee_field_132 | 8 | 151,3 | 149,4 | 139,2 | 134,2 | 121,4 | 105,0 | 30,6% | 29,7% | 13,5% | 100,00% |
| ee_field_138 | 6 | 41,3 | 36,4 | 29,9 | 29,4 | 27,5 | 27,4 | 33,6% | 24,7% | 0,1% | 100,00% |
| ee_field_140 | 8 | 69,4 | 49,8 | 46,1 | 46,1 | 52,8 | 46,1 | 33,5% | 7,4% | 12,7% | 100,00% |
| ee_field_141 | 6 | 66,2 | 66,2 | 41,3 | 39,7 | 36,3 | 33,9 | 48,8% | 48,8% | 6,6% | 100,00% |
| ee_field_142 | 8 | 132,4 | 132,4 | 100,6 | 99,0 | 85,2 | 83,4 | 37,0% | 37,0% | 2,1% | 100,00% |
| ee_field_148 | 7 | 162,5 | 162,5 | 128,4 | 130,6 | 112,2 | 112,2 | 31,0% | 31,0% | 0,1% | 99,90% |
| ee_field_155 | 10 | 135,3 | 111,1 | 98,5 | 97,4 | 90,0 | 82,1 | 39,3% | 26,1% | 8,7% | 99,90% |
| ee_field_168 | 10 | 56,5 | 44,3 | 43,0 | 39,7 | 34,2 | 31,0 | 45,1% | 29,9% | 9,3% | 99,95% |
| ee_field_170 | 10 | 101,0 | 96,8 | 77,5 | 79,7 | 66,7 | 61,8 | 38,8% | 36,1% | 7,3% | 99,91% |
| ee_field_175 | 8 | 89,6 | 79,3 | 74,8 | 72,9 | 70,9 | 68,8 | 23,3% | 13,3% | 3,0% | 99,92% |
| ee_field_176 | 8 | 84,3 | 68,1 | 58,2 | 61,6 | 58,4 | 57,8 | 31,4% | 15,1% | 1,0% | 100,00% |
| ee_field_218 | 10 | 113,9 | 113,9 | 99,6 | 77,5 | 75,5 | 68,5 | 39,9% | 39,9% | 9,3% | 100,00% |
| ee_field_26 | 4 | 91,7 | 91,7 | 52,0 | 56,7 | 53,5 | 48,8 | 46,8% | 46,8% | 8,9% | 100,00% |
| ee_field_35 | 23 | 202,1 | 153,8 | 153,7 | 138,5 | 107,8 | 106,6 | 47,3% | 30,7% | 1,1% | 99,94% |
| ee_field_38 | 15 | 154,5 | 132,6 | 115,8 | 122,7 | 116,5 | 101,3 | 34,4% | 23,6% | 13,0% | 99,96% |
| ee_field_45 | 11 | 201,6 | 189,8 | 174,2 | 172,4 | 132,7 | 131,8 | 34,6% | 30,6% | 0,7% | 99,90% |
| ee_field_46 | 10 | 217,6 | 198,0 | 202,3 | 194,8 | 170,5 | 162,8 | 25,2% | 17,8% | 4,5% | 99,91% |
| ee_field_59 | 10 | 57,6 | 48,0 | 41,4 | 41,0 | 31,6 | 31,6 | 45,2% | 34,2% | 0,0% | 100,00% |
| ee_field_64 | 6 | 52,4 | 44,1 | 40,0 | 40,0 | 37,6 | 35,1 | 33,1% | 20,5% | 6,8% | 99,91% |
| ee_field_79 | 9 | 250,1 | 232,5 | 162,2 | 164,2 | 136,2 | 136,8 | 45,3% | 41,2% | -0,5% | 99,95% |
| ee_field_82 | 18 | 194,8 | 166,8 | 150,4 | 154,5 | 138,6 | 123,7 | 36,5% | 25,8% | 10,7% | 99,94% |
| ee_field_9 | 6 | 535,6 | 535,6 | 347,9 | 345,1 | 320,2 | 317,2 | 40,8% | 40,8% | 0,9% | 99,92% |
| ee_field_97 | 10 | 157,2 | 152,7 | 142,0 | 138,6 | 117,1 | 112,2 | 28,6% | 26,5% | 4,2% | 99,91% |
| lt_field_115 | 6 | 119,1 | 119,1 | 89,6 | 84,9 | 75,3 | 69,5 | 41,6% | 41,6% | 7,6% | 100,00% |
| lt_field_119 | 8 | 161,1 | 159,4 | 144,9 | 142,7 | 120,8 | 111,7 | 30,7% | 29,9% | 7,6% | 99,90% |
| lt_field_12 | 9 | 95,1 | 95,1 | 56,4 | 54,5 | 52,0 | 50,8 | 46,6% | 46,6% | 2,4% | 99,90% |
| lt_field_160 | 4 | 150,3 | 150,3 | 124,0 | 120,0 | 116,6 | 116,6 | 22,5% | 22,5% | 0,0% | 99,94% |
| lt_field_19 | 20 | 246,9 | 246,9 | 199,2 | 201,5 | 168,8 | 166,7 | 32,5% | 32,5% | 1,2% | 99,91% |
| lt_field_20 | 8 | 211,0 | 207,4 | 143,2 | 141,5 | 119,2 | 114,5 | 45,8% | 44,8% | 4,0% | 100,00% |
| lt_field_251 | 13 | 125,8 | 115,0 | 100,5 | 93,7 | 86,7 | 76,9 | 38,9% | 33,1% | 11,3% | 99,92% |
| lt_field_255 | 12 | 147,2 | 132,6 | 128,2 | 113,4 | 100,5 | 85,1 | 42,2% | 35,8% | 15,4% | 99,92% |
| lt_field_269 | 4 | 132,3 | 132,3 | 125,3 | 128,3 | 125,4 | 125,4 | 5,3% | 5,3% | 0,0% | 100,00% |
| lt_field_280 | 6 | 173,5 | 149,9 | 141,4 | 138,3 | 130,5 | 113,7 | 34,5% | 24,1% | 12,9% | 99,99% |
| lt_field_286 | 8 | 92,4 | 70,0 | 60,6 | 59,4 | 54,8 | 52,0 | 43,7% | 25,7% | 5,1% | 99,91% |
| lt_field_289 | 6 | 103,5 | 102,3 | 90,4 | 89,3 | 92,0 | 82,4 | 20,4% | 19,4% | 10,4% | 99,90% |
| lt_field_290 | 4 | 125,1 | 125,1 | 76,3 | 76,3 | 68,3 | 64,6 | 48,3% | 48,3% | 5,3% | 99,99% |
| lt_field_5 | 4 | 62,9 | 55,9 | 53,3 | 54,0 | 53,7 | 53,6 | 14,8% | 4,1% | 0,1% | 100,00% |
| lt_field_76 | 4 | 57,6 | 57,6 | 35,3 | 36,3 | 32,9 | 29,5 | 48,8% | 48,8% | 10,6% | 99,98% |
| lt_field_97 | 12 | 71,3 | 66,0 | 55,1 | 51,0 | 40,1 | 39,9 | 44,0% | 39,5% | 0,6% | 100,00% |
| nl_field_143 | 6 | 206,8 | 206,8 | 182,5 | 177,2 | 150,3 | 149,3 | 27,8% | 27,8% | 0,7% | 99,97% |
| nl_field_17 | 8 | 72,6 | 64,4 | 44,7 | 38,5 | 38,6 | 38,4 | 47,0% | 40,4% | 0,3% | 100,00% |
| nl_field_191476 | 8 | 141,4 | 134,3 | 125,8 | 120,1 | 119,0 | 97,1 | 31,3% | 27,6% | 18,3% | 99,92% |
| nl_field_338399 | 6 | 71,2 | 70,6 | 56,0 | 58,7 | 55,5 | 55,2 | 22,5% | 21,8% | 0,5% | 100,00% |
| nl_field_67 | 6 | 115,8 | 105,1 | 61,8 | 61,9 | 62,4 | 61,9 | 46,6% | 41,1% | 0,9% | 99,94% |
| nl_field_729253 | 6 | 154,4 | 154,1 | 87,7 | 90,9 | 87,0 | 86,6 | 43,9% | 43,8% | 0,4% | 99,98% |
| nl_field_89 | 4 | 107,1 | 107,1 | 96,0 | 99,5 | 91,0 | 88,9 | 17,0% | 17,0% | 2,3% | 100,00% |

### Phun thuốc, 1 drone bay nhiều chuyến, 49 ruộng thật (5 m/s, quay 3 s, vệt tròn 6 m, 1 seed)

#### Trung bình

| Cách làm | Thời gian (s) | Tổng độ dài | Số lần quay | Số đường quét | Số chuyến | Năng lượng | Độ phủ thấp nhất |
|---|---|---|---|---|---|---|---|
| TSP theo ô | 1771,6 | 7469 | 92,6 | 46,4 | 2,51 | 7803 | 99,90% |
| GTSP theo ô | 1751,7 | 7433 | 88,3 | 44,9 | 2,45 | 7751 | 99,90% |
| Ít lượt nhất mỗi ô | 1711,9 | 7249 | 87,4 | 44,9 | 2,57 | 7563 | 99,90% |
| Một hướng cả ruộng | 1607,2 | 6761 | 85,0 | 43,5 | 2,37 | 7067 | 99,90% |
| **Đề xuất** | 1585,6 | 6742 | 79,1 | 41,5 | 2,24 | 7027 | 99,90% |

#### Từng ruộng: thời gian (s)

| Tên | Ô | TSP theo ô | GTSP theo ô | Ít lượt nhất mỗi ô | Một hướng cả ruộng | **Đề xuất** | Hơn TSP | Hơn GTSP | Hơn một hướng | Độ phủ đề xuất |
|---|---|---|---|---|---|---|---|---|---|---|
| ee_field_117 | 6 | 890 | 885 | 883 | 859 | 845 | 5,1% | 4,6% | 1,6% | 99,93% |
| ee_field_128 | 4 | 984 | 984 | 898 | 858 | 806 | 18,1% | 18,1% | 6,0% | 99,93% |
| ee_field_130 | 14 | 1371 | 1371 | 1344 | 1072 | 1048 | 23,5% | 23,5% | 2,2% | 99,91% |
| ee_field_132 | 8 | 2597 | 2597 | 2531 | 2392 | 2396 | 7,7% | 7,7% | -0,1% | 99,90% |
| ee_field_138 | 6 | 387 | 384 | 345 | 319 | 301 | 22,1% | 21,5% | 5,6% | 99,92% |
| ee_field_140 | 8 | 515 | 511 | 514 | 454 | 429 | 16,7% | 16,1% | 5,5% | 99,90% |
| ee_field_141 | 6 | 605 | 605 | 587 | 542 | 529 | 12,7% | 12,7% | 2,5% | 100,00% |
| ee_field_142 | 8 | 1852 | 1852 | 1817 | 1603 | 1574 | 15,0% | 15,0% | 1,8% | 99,96% |
| ee_field_148 | 7 | 2636 | 2636 | 2595 | 2428 | 2420 | 8,2% | 8,2% | 0,3% | 99,91% |
| ee_field_155 | 10 | 1649 | 1602 | 1558 | 1481 | 1459 | 11,5% | 8,9% | 1,5% | 99,90% |
| ee_field_168 | 10 | 474 | 443 | 415 | 407 | 373 | 21,3% | 15,7% | 8,2% | 99,93% |
| ee_field_170 | 10 | 1081 | 1053 | 1011 | 884 | 844 | 22,0% | 19,9% | 4,6% | 99,91% |
| ee_field_175 | 8 | 1061 | 1036 | 963 | 883 | 871 | 17,9% | 15,9% | 1,4% | 99,91% |
| ee_field_176 | 8 | 901 | 897 | 848 | 794 | 749 | 16,9% | 16,5% | 5,7% | 99,91% |
| ee_field_218 | 10 | 1274 | 1266 | 1247 | 1160 | 1144 | 10,2% | 9,6% | 1,4% | 99,90% |
| ee_field_26 | 4 | 815 | 815 | 790 | 786 | 744 | 8,7% | 8,7% | 5,3% | 99,90% |
| ee_field_35 | 23 | 2102 | 2045 | 1975 | 1900 | 1818 | 13,5% | 11,1% | 4,3% | 99,91% |
| ee_field_38 | 15 | 2033 | 2020 | 1935 | 1957 | 1948 | 4,2% | 3,5% | 0,4% | 99,90% |
| ee_field_45 | 11 | 3017 | 2994 | 2976 | 2807 | 2814 | 6,7% | 6,0% | -0,3% | 99,91% |
| ee_field_46 | 10 | 3519 | 3501 | 3499 | 3346 | 3344 | 5,0% | 4,5% | 0,1% | 99,91% |
| ee_field_59 | 10 | 425 | 387 | 384 | 332 | 324 | 23,7% | 16,3% | 2,4% | 99,91% |
| ee_field_64 | 6 | 557 | 557 | 519 | 494 | 455 | 18,3% | 18,3% | 7,8% | 99,92% |
| ee_field_79 | 9 | 3051 | 3051 | 3042 | 2849 | 2870 | 5,9% | 5,9% | -0,7% | 99,90% |
| ee_field_82 | 18 | 2643 | 2588 | 2593 | 2451 | 2460 | 7,0% | 5,0% | -0,3% | 99,91% |
| ee_field_9 | 6 | 7969 | 7969 | 8012 | 7800 | 7733 | 3,0% | 3,0% | 0,9% | 99,91% |
| ee_field_97 | 10 | 2626 | 2626 | 2576 | 2274 | 2274 | 13,4% | 13,4% | 0,0% | 99,90% |
| lt_field_115 | 6 | 1439 | 1436 | 1409 | 1368 | 1314 | 8,7% | 8,5% | 4,0% | 99,92% |
| lt_field_119 | 8 | 2480 | 2480 | 2393 | 2193 | 2145 | 13,5% | 13,5% | 2,2% | 99,91% |
| lt_field_12 | 9 | 1061 | 1061 | 991 | 1007 | 971 | 8,4% | 8,4% | 3,6% | 99,91% |
| lt_field_160 | 4 | 2335 | 2335 | 2259 | 2220 | 2223 | 4,8% | 4,8% | -0,1% | 99,94% |
| lt_field_19 | 20 | 3822 | 3739 | 3654 | 3381 | 3384 | 11,5% | 9,5% | -0,1% | 99,92% |
| lt_field_20 | 8 | 2760 | 2760 | 2686 | 2514 | 2506 | 9,2% | 9,2% | 0,3% | 99,91% |
| lt_field_251 | 13 | 1699 | 1650 | 1594 | 1567 | 1505 | 11,4% | 8,8% | 4,0% | 99,91% |
| lt_field_255 | 12 | 1991 | 1965 | 1926 | 1671 | 1587 | 20,3% | 19,2% | 5,0% | 99,90% |
| lt_field_269 | 4 | 1387 | 1386 | 1196 | 1171 | 1170 | 15,6% | 15,6% | 0,1% | 99,99% |
| lt_field_280 | 6 | 2888 | 2836 | 2745 | 2633 | 2633 | 8,8% | 7,1% | 0,0% | 99,90% |
| lt_field_286 | 8 | 1003 | 983 | 946 | 857 | 818 | 18,4% | 16,8% | 4,6% | 99,91% |
| lt_field_289 | 6 | 1501 | 1501 | 1492 | 1422 | 1386 | 7,7% | 7,7% | 2,6% | 99,90% |
| lt_field_290 | 4 | 1532 | 1529 | 1485 | 1467 | 1423 | 7,1% | 6,9% | 2,9% | 99,91% |
| lt_field_5 | 4 | 654 | 653 | 620 | 565 | 558 | 14,7% | 14,7% | 1,3% | 99,90% |
| lt_field_76 | 4 | 551 | 551 | 517 | 493 | 472 | 14,4% | 14,4% | 4,3% | 99,91% |
| lt_field_97 | 12 | 673 | 664 | 630 | 574 | 562 | 16,6% | 15,4% | 2,1% | 99,92% |
| nl_field_143 | 6 | 3642 | 3574 | 3507 | 3284 | 3287 | 9,7% | 8,0% | -0,1% | 99,91% |
| nl_field_17 | 8 | 526 | 526 | 492 | 441 | 428 | 18,5% | 18,5% | 2,9% | 99,99% |
| nl_field_191476 | 8 | 2067 | 1892 | 1834 | 1641 | 1614 | 21,9% | 14,7% | 1,7% | 99,91% |
| nl_field_338399 | 6 | 685 | 685 | 665 | 562 | 555 | 19,0% | 19,0% | 1,3% | 99,92% |
| nl_field_67 | 6 | 1316 | 1300 | 1279 | 1236 | 1235 | 6,1% | 4,9% | 0,1% | 99,92% |
| nl_field_729253 | 6 | 1941 | 1887 | 1882 | 1721 | 1720 | 11,4% | 8,9% | 0,1% | 100,00% |
| nl_field_89 | 4 | 1825 | 1765 | 1823 | 1634 | 1625 | 10,9% | 7,9% | 0,5% | 99,92% |

### Robot cắt cỏ, 49 ruộng thật (1 m/s, quay 5 s, vệt tròn 2 m, 1 seed)

#### Trung bình

| Cách làm | Thời gian (s) | Tổng độ dài | Số lần quay | Số đường quét | Số chuyến | Năng lượng | Độ phủ thấp nhất |
|---|---|---|---|---|---|---|---|
| TSP theo ô | 20202,6 | 19007 | 239,1 | 121,7 | 1,00 | 19294 | 99,90% |
| GTSP theo ô | 20117,6 | 18947 | 234,1 | 119,2 | 1,00 | 19228 | 99,90% |
| Ít lượt nhất mỗi ô | 20027,3 | 18869 | 231,7 | 118,7 | 1,00 | 19147 | 99,90% |
| Một hướng cả ruộng | 19536,1 | 18401 | 227,0 | 116,3 | 1,00 | 18673 | 99,90% |
| **Đề xuất** | 19565,6 | 18445 | 224,1 | 114,8 | 1,00 | 18714 | 99,90% |

#### Từng ruộng: thời gian (s)

| Tên | Ô | TSP theo ô | GTSP theo ô | Ít lượt nhất mỗi ô | Một hướng cả ruộng | **Đề xuất** | Hơn TSP | Hơn GTSP | Hơn một hướng | Độ phủ đề xuất |
|---|---|---|---|---|---|---|---|---|---|---|
| ee_field_117 | 6 | 9744 | 9744 | 9683 | 9515 | 9519 | 2,3% | 2,3% | -0,0% | 99,91% |
| ee_field_128 | 4 | 9939 | 9939 | 9656 | 9586 | 9595 | 3,5% | 3,5% | -0,1% | 99,90% |
| ee_field_130 | 14 | 12501 | 12501 | 12447 | 11616 | 11604 | 7,2% | 7,2% | 0,1% | 99,90% |
| ee_field_132 | 8 | 32180 | 32137 | 32096 | 31211 | 31285 | 2,8% | 2,7% | -0,2% | 99,90% |
| ee_field_138 | 6 | 3411 | 3411 | 3399 | 3352 | 3345 | 1,9% | 1,9% | 0,2% | 99,90% |
| ee_field_140 | 8 | 4147 | 4130 | 3928 | 3652 | 3648 | 12,0% | 11,7% | 0,1% | 99,90% |
| ee_field_141 | 6 | 6260 | 6260 | 6229 | 6116 | 6088 | 2,8% | 2,8% | 0,5% | 99,90% |
| ee_field_142 | 8 | 20877 | 20877 | 20764 | 19889 | 19896 | 4,7% | 4,7% | -0,0% | 99,90% |
| ee_field_148 | 7 | 32470 | 32224 | 32224 | 31845 | 31976 | 1,5% | 0,8% | -0,4% | 99,91% |
| ee_field_155 | 10 | 17526 | 17500 | 17468 | 17033 | 17042 | 2,8% | 2,6% | -0,1% | 99,91% |
| ee_field_168 | 10 | 4505 | 4505 | 4420 | 4119 | 4134 | 8,2% | 8,2% | -0,4% | 99,90% |
| ee_field_170 | 10 | 10843 | 10839 | 10683 | 9895 | 9878 | 8,9% | 8,9% | 0,2% | 99,90% |
| ee_field_175 | 8 | 9615 | 9476 | 9349 | 8696 | 8713 | 9,4% | 8,1% | -0,2% | 99,90% |
| ee_field_176 | 8 | 9469 | 9459 | 9315 | 8950 | 8989 | 5,1% | 5,0% | -0,4% | 99,90% |
| ee_field_218 | 10 | 13463 | 13459 | 13417 | 12797 | 12822 | 4,8% | 4,7% | -0,2% | 99,90% |
| ee_field_26 | 4 | 9556 | 9521 | 9476 | 9450 | 9358 | 2,1% | 1,7% | 1,0% | 99,91% |
| ee_field_35 | 23 | 17741 | 17741 | 17834 | 16784 | 16812 | 5,2% | 5,2% | -0,2% | 99,90% |
| ee_field_38 | 15 | 19814 | 19800 | 19872 | 18903 | 18903 | 4,6% | 4,5% | 0,0% | 99,90% |
| ee_field_45 | 11 | 36190 | 36076 | 36105 | 35484 | 35534 | 1,8% | 1,5% | -0,1% | 99,91% |
| ee_field_46 | 10 | 41974 | 41643 | 41643 | 40952 | 40891 | 2,6% | 1,8% | 0,1% | 99,93% |
| ee_field_59 | 10 | 3841 | 3841 | 3767 | 3511 | 3543 | 7,7% | 7,7% | -0,9% | 99,91% |
| ee_field_64 | 6 | 4890 | 4890 | 4830 | 4823 | 4814 | 1,6% | 1,6% | 0,2% | 99,90% |
| ee_field_79 | 9 | 37694 | 37693 | 37702 | 37343 | 37354 | 0,9% | 0,9% | -0,0% | 99,91% |
| ee_field_82 | 18 | 27990 | 27935 | 27767 | 26722 | 26860 | 4,0% | 3,8% | -0,5% | 99,90% |
| ee_field_9 | 6 | 107497 | 107497 | 107559 | 106412 | 106412 | 1,0% | 1,0% | 0,0% | 99,92% |
| ee_field_97 | 10 | 29034 | 29003 | 28971 | 27576 | 27843 | 4,1% | 4,0% | -1,0% | 99,90% |
| lt_field_115 | 6 | 17169 | 16879 | 17010 | 16638 | 16653 | 3,0% | 1,3% | -0,1% | 99,90% |
| lt_field_119 | 8 | 27281 | 27281 | 27281 | 26091 | 26237 | 3,8% | 3,8% | -0,6% | 99,90% |
| lt_field_12 | 9 | 11658 | 11508 | 11475 | 11400 | 11404 | 2,2% | 0,9% | -0,0% | 99,91% |
| lt_field_160 | 4 | 29052 | 28983 | 28919 | 28739 | 28737 | 1,1% | 0,8% | 0,0% | 99,90% |
| lt_field_19 | 20 | 46279 | 45495 | 45446 | 44262 | 44403 | 4,1% | 2,4% | -0,3% | 99,90% |
| lt_field_20 | 8 | 33834 | 33678 | 33577 | 33312 | 33347 | 1,4% | 1,0% | -0,1% | 99,93% |
| lt_field_251 | 13 | 18436 | 18244 | 18166 | 17862 | 17953 | 2,6% | 1,6% | -0,5% | 99,90% |
| lt_field_255 | 12 | 18782 | 18782 | 18582 | 17724 | 17835 | 5,0% | 5,0% | -0,6% | 99,90% |
| lt_field_269 | 4 | 15468 | 15466 | 15428 | 15400 | 15168 | 1,9% | 1,9% | 1,5% | 99,99% |
| lt_field_280 | 6 | 33670 | 33187 | 32845 | 32975 | 33187 | 1,4% | 0,0% | -0,6% | 99,90% |
| lt_field_286 | 8 | 9855 | 9855 | 9718 | 8996 | 8965 | 9,0% | 9,0% | 0,4% | 99,91% |
| lt_field_289 | 6 | 17844 | 17844 | 17781 | 17430 | 17508 | 1,9% | 1,9% | -0,4% | 99,91% |
| lt_field_290 | 4 | 18669 | 18669 | 18626 | 18475 | 18430 | 1,3% | 1,3% | 0,2% | 99,92% |
| lt_field_5 | 4 | 7228 | 7202 | 7031 | 6813 | 6844 | 5,3% | 5,0% | -0,5% | 99,90% |
| lt_field_76 | 4 | 5549 | 5549 | 5457 | 5471 | 5462 | 1,6% | 1,6% | 0,2% | 99,90% |
| lt_field_97 | 12 | 6371 | 6348 | 6236 | 6095 | 6085 | 4,5% | 4,1% | 0,2% | 99,90% |
| nl_field_143 | 6 | 46407 | 46162 | 45832 | 44731 | 44819 | 3,4% | 2,9% | -0,2% | 99,91% |
| nl_field_17 | 8 | 5478 | 5475 | 5359 | 4883 | 4907 | 10,4% | 10,4% | -0,5% | 99,90% |
| nl_field_191476 | 8 | 18179 | 17583 | 17211 | 16646 | 16737 | 7,9% | 4,8% | -0,5% | 99,91% |
| nl_field_338399 | 6 | 7530 | 7478 | 7401 | 7057 | 7085 | 5,9% | 5,3% | -0,4% | 99,92% |
| nl_field_67 | 6 | 16315 | 16315 | 16201 | 15910 | 15916 | 2,4% | 2,4% | -0,0% | 99,90% |
| nl_field_729253 | 6 | 23342 | 23326 | 23326 | 22934 | 22935 | 1,7% | 1,7% | -0,0% | 99,94% |
| nl_field_89 | 4 | 22359 | 22349 | 21827 | 21196 | 21237 | 5,0% | 5,0% | -0,2% | 99,91% |

### 1 drone, 20 vùng ngẫu nhiên để dành (đơn vị độ dài của vùng)

#### Trung bình

| Cách làm | Chi phí bay (độ dài + 2 bề rộng quét cho mỗi lần quay) | Tổng độ dài | Số lần quay | Số đường quét | Số chuyến | Năng lượng | Độ phủ thấp nhất |
|---|---|---|---|---|---|---|---|
| TSP theo ô | 2523,4 | 1737 | 97,5 | 46,5 | 1,00 | 1973 | 99,91% |
| GTSP theo ô | 2379,3 | 1647 | 90,8 | 47,4 | 1,00 | 1866 | 99,90% |
| TSP, có tỉa | 2245,5 | 1525 | 89,1 | 45,2 | 1,00 | 1742 | 99,91% |
| Ít lượt nhất mỗi ô | 2230,3 | 1526 | 87,2 | 44,5 | 1,00 | 1738 | 99,91% |
| Một hướng cả ruộng | 1852,6 | 1263 | 73,0 | 36,9 | 1,00 | 1440 | 99,90% |
| **Đề xuất** | 1839,1 | 1265 | 71,2 | 37,5 | 1,00 | 1437 | 99,90% |

#### Từng vùng: chi phí bay (độ dài + 2 bề rộng quét cho mỗi lần quay)

| Tên | Ô | TSP theo ô | GTSP theo ô | TSP, có tỉa | Ít lượt nhất mỗi ô | Một hướng cả ruộng | **Đề xuất** | Hơn TSP | Hơn GTSP | Hơn một hướng | Độ phủ đề xuất |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 321_3 | 14 | 2459,1 | 2284,0 | 2151,4 | 2147,6 | 1900,8 | 1870,6 | 23,9% | 18,1% | 1,6% | 99,92% |
| 322_3 | 14 | 2009,6 | 1980,9 | 1929,6 | 1940,5 | 1691,0 | 1684,0 | 16,2% | 15,0% | 0,4% | 99,90% |
| 323_3 | 14 | 2274,2 | 2233,9 | 2137,1 | 2103,3 | 1827,7 | 1785,4 | 21,5% | 20,1% | 2,3% | 99,91% |
| 324_4 | 15 | 2220,7 | 2131,0 | 1959,3 | 1884,1 | 1652,6 | 1595,1 | 28,2% | 25,2% | 3,5% | 99,90% |
| 325_4 | 17 | 2388,3 | 2166,2 | 2071,5 | 2077,4 | 1778,2 | 1763,3 | 26,2% | 18,6% | 0,8% | 99,93% |
| 326_4 | 17 | 2421,0 | 2326,6 | 2227,7 | 2215,5 | 1793,8 | 1766,9 | 27,0% | 24,1% | 1,5% | 99,91% |
| 327_5 | 18 | 2368,3 | 2211,0 | 2166,2 | 2127,6 | 1785,5 | 1767,5 | 25,4% | 20,1% | 1,0% | 99,92% |
| 328_5 | 18 | 2284,7 | 2255,7 | 2127,0 | 2104,8 | 1796,0 | 1794,9 | 21,4% | 20,4% | 0,1% | 99,93% |
| 329_5 | 20 | 2383,8 | 2315,7 | 2151,3 | 2178,5 | 1873,3 | 1863,5 | 21,8% | 19,5% | 0,5% | 99,92% |
| 330_6 | 19 | 2504,7 | 2410,6 | 2217,0 | 2247,8 | 1885,5 | 1862,4 | 25,6% | 22,7% | 1,2% | 99,91% |
| 331_6 | 21 | 2470,7 | 2279,2 | 2134,5 | 2148,7 | 1710,5 | 1710,0 | 30,8% | 25,0% | 0,0% | 99,96% |
| 332_6 | 21 | 2469,6 | 2395,7 | 2298,5 | 2279,4 | 1890,4 | 1895,1 | 23,3% | 20,9% | -0,3% | 99,92% |
| 333_7 | 26 | 2727,6 | 2560,3 | 2351,0 | 2384,8 | 2006,8 | 2019,5 | 26,0% | 21,1% | -0,6% | 99,92% |
| 334_7 | 24 | 2815,8 | 2735,6 | 2609,6 | 2610,2 | 2038,8 | 2046,8 | 27,3% | 25,2% | -0,4% | 99,90% |
| 335_7 | 24 | 2707,7 | 2439,5 | 2280,4 | 2203,0 | 1782,9 | 1765,3 | 34,8% | 27,6% | 1,0% | 99,91% |
| 336_8 | 31 | 3042,0 | 2712,7 | 2586,2 | 2491,2 | 2020,7 | 1962,8 | 35,5% | 27,6% | 2,9% | 99,91% |
| 337_8 | 29 | 2780,6 | 2415,5 | 2233,0 | 2280,3 | 1834,7 | 1830,5 | 34,2% | 24,2% | 0,2% | 99,90% |
| 338_8 | 27 | 2770,8 | 2679,4 | 2519,4 | 2459,7 | 1940,6 | 1953,4 | 29,5% | 27,1% | -0,7% | 99,91% |
| 339_9 | 30 | 2720,8 | 2534,5 | 2363,5 | 2348,2 | 1870,2 | 1872,4 | 31,2% | 26,1% | -0,1% | 99,92% |
| 340_9 | 28 | 2649,0 | 2518,8 | 2396,7 | 2373,4 | 1972,4 | 1973,5 | 25,5% | 21,6% | -0,1% | 99,90% |

### 2, 3, 4 drone trên 12 vùng ngẫu nhiên (mô hình theo ô, 30 seed): độ dài chuyến dài nhất

| Vùng | Ô | 2_drone: Cắt tham lam | 2_drone: Cắt tối ưu | 2_drone: Tối ưu đồng thời | 3_drone: Cắt tham lam | 3_drone: Cắt tối ưu | 3_drone: Tối ưu đồng thời | 4_drone: Cắt tham lam | 4_drone: Cắt tối ưu | 4_drone: Tối ưu đồng thời |
|---|---|---|---|---|---|---|---|---|---|---|
| 101 | 7 | 994 | 772 | 680 | 559 | 559 | 536 | 559 | 536 | 536 |
| 102 | 9 | 906 | 813 | 739 | 906 | 567 | 567 | 849 | 567 | 567 |
| 103 | 14 | 958 | 776 | 702 | 776 | 541 | 509 | 721 | 439 | 434 |
| 104 | 12 | 900 | 855 | 773 | 855 | 574 | 552 | 855 | 533 | 474 |
| 105 | 15 | 892 | 892 | 803 | 892 | 611 | 575 | 892 | 529 | 459 |
| 106 | 17 | 652 | 593 | 567 | 587 | 414 | 400 | 614 | 354 | 330 |
| 107 | 16 | 838 | 805 | 767 | 838 | 609 | 554 | 705 | 537 | 537 |
| 108 | 16 | 915 | 825 | 813 | 840 | 634 | 582 | 933 | 480 | 464 |
| 109 | 21 | 1006 | 934 | 903 | 875 | 692 | 631 | 838 | 561 | 492 |
| 110 | 19 | 953 | 842 | 843 | 780 | 628 | 599 | 801 | 482 | 480 |
| 111 | 24 | 1010 | 932 | 922 | 850 | 664 | 646 | 811 | 521 | 508 |
| 112 | 26 | 972 | 912 | 898 | 884 | 652 | 641 | 850 | 528 | 515 |
| **TB** | | 916 | 829 | 784 | 803 | 595 | 566 | 786 | 506 | 483 |
