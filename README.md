# silvergd-lab — Thích ứng có phá được "tỉ lệ bạc" của gradient descent?

Lab số học chính xác (exact arithmetic) kiểm chứng trên mô hình tự định nghĩa
các hiện tượng quanh lịch bước Silver và chính sách bước thích ứng trong
gradient descent (GD) cho hàm lồi trơn.

**Nguồn cảm hứng (chỉ đọc abstract):** Maxim Divilkovskiy,
*Adaptive Gradient Descent Breaks the Silver Rate*, arXiv:2612.38130
(nộp 23/12/2026), https://arxiv.org/abs/2612.38130. Theo abstract: lịch cố định
tốt nhất đạt Θ(T^-s) với s = log2(1+√2) ≈ 1.2716 và đó là tối ưu trong các
lịch cố định; một chính sách thích ứng xác định đạt O(T^-51/40) = O(T^-1.275)
ở iterate cuối với một oracle bậc nhất mỗi vòng; lịch ngẫu nhiên lấy mẫu trước
đạt cùng mũ kỳ vọng; kèm cải thiện phụ thuộc condition number khi strongly
convex và giới hạn số lần đánh giá hàm.

> **Lab này KHÔNG tái lập chính sách hay chứng minh của tác giả.** Chỉ abstract
> được đối chiếu. Mọi mô hình, chính sách thích ứng và con số dưới đây là tự
> định nghĩa tường minh trong lab, kiểm chứng bằng census hữu hạn và số học
> chính xác. Chúng minh họa cơ chế, không chứng minh hay bác bỏ kết quả của bài báo.

## Mô hình tự định nghĩa

- Hàm quadratic chéo `f(x) = 1/2 Σ λ_i x_i²`, `λ_i ∈ [0,1]` (1-smooth),
  điểm đầu trên lưới hữu tỉ (thường `x0 = (1,…,1)`), `f* = 0`.
- GD bước vô hướng dùng chung mọi tọa độ: `x ← x − h_t ∇f(x)`.
- Lịch cố định: `x_T = p(λ) x_0` theo từng tọa độ với
  `p(λ) = Π_t (1 − h_t λ)` (kiểm chứng đẳng thức chính xác, bảng bench 9).
- **Lịch Silver** độ dài `T = 2^k − 1`, định nghĩa đệ quy chuẩn:
  `π_1 = [√2]`, `π_{k+1} = π_k ++ [1 + ρ^(k−1)] ++ π_k`, `ρ = 1 + √2`.
  Ví dụ `π_2 = [√2, 2, √2]`, bước giữa của `π_3` là `2 + √2`.
- Chính sách thích ứng tự định nghĩa (một oracle gradient/vòng, trừ line search):
  - `bb`: bước secant Barzilai–Borwein `h = ⟨s,s⟩/⟨s,y⟩`, kẹp `[1/2, 8]`, bước đầu `h=1`.
  - `linesearch`: line search chính xác `h = ⟨g,g⟩/⟨g,Λg⟩` — dùng thêm thông tin
    giá trị hàm dọc tia (mô hình hóa chi phí function evaluations phụ).
  - `flip`: tọa độ nào đổi dấu thì `h ← h/2`, không thì `h ← min(4, 3h/2)`.
  - `gradratio`: `h ← kẹp(h·‖g_trước‖²/‖g‖², 1/4, 8)`.
- Oracle lịch cố định trên lưới bước rời rạc: duyệt toàn bộ `lưới_bước^T`,
  tối thiểu hóa worst-case trên lưới λ (census oracle).
- Lịch ngẫu nhiên lấy mẫu trước: chọn lịch theo xác suất hữu tỉ trước khi thấy
  instance; kỳ vọng `E[f(x_T)]` tính chính xác trên tập lịch hữu hạn.

## Chính xác số học

Thư viện chuẩn thuần. Mọi số hữu tỉ là `Fraction`. Bước Silver chứa √2 nên
được biểu diễn chính xác trong **Q(√2)** dạng `a + b√2` (`a, b` là `Fraction`,
lớp `QSqrt2`); so sánh quyết định bằng dấu chính xác (so `a²` với `2b²`).
`float` chỉ dùng để in xấp xỉ (ký hiệu `~`) và mũ hiệu dụng
`log2(err_T/err_2T)`; không bất đẳng thức nào dựa vào float.

## Phát hiện chính (số exact, kiểm chứng bằng test)

1. **Cấu trúc Silver:** lịch là palindrome, bước lớn nhất ở giữa
   (T=31: bước giữa ~15.0711), và `p_k(1) = −ρ^(−k)` chính xác
   (k=3: `7 − 5√2 ≈ −0.071068`). Nhưng worst-case trên lưới λ mịn `i/512`
   không nằm ở λ=1 mà ở λ nhỏ dần: T=3 tại λ=45/512, T=31 tại λ=3/512.
   Mũ hiệu dụng của worst `2f(x_T)` (1-D, x0=1): 2.2888 → 1.3765 → 1.3136 →
   **1.2850**, tiến về s ≈ 1.2716 từ phía trên; hằng `h=1` cho mũ tiến về 1
   (1.3868 → 1.0346). Silver thắng hằng h=1 từ T=3 trên lưới mịn
   (~0.035112 so với ~0.056653).
2. **Census thô thì Silver thua:** với λ ∈ {0, 1/4, 1/2, 1}, d ≤ 3, T=7,
   worst-case của Silver là `297/2 − 105√2 ≈ 0.007576` tại λ=(1,1,1),
   thua hằng h=1 (`14348907/2147483648 ≈ 0.006682`). Lý do: census thô loại
   bỏ vùng λ→0 — đúng vùng Silver được thiết kế cho; khi λ ≥ 1/4 bài toán
   ở chế độ mũ (exponential) chứ không phải đa thức.
3. **Thích ứng trên phổ hữu hạn "phá" Silver dễ dàng — nhưng đó là artefact:**
   census T=7 như trên, `bb` đạt worst ~1.448×10⁻⁷ (Fraction exact) tại
   λ=(1/4,1/2,1), tốt hơn Silver ~52.000 lần. Ở 1-D, `bb` nhận diện λ chính
   xác sau 1 bước (λ=1/4: bước `[1, 4]`, về 0 sau 2 bước). Census chỉ có tối
   đa 3 trị riêng phân biệt nên secant gần như "học thuộc" phổ; đây không phải
   bằng chứng cho mũ 51/40 trên lớp hàm lồi trơn tổng quát.
4. **Line search chính xác tham lam thua secant:** census T=7, `linesearch`
   worst ~1.163×10⁻⁴, kém `bb` ~800 lần dù dùng thêm thông tin giá trị hàm;
   trên instance xấu nhất bước của nó dao động chu kỳ ~1.352/1.959 (zigzag).
   Đổi lại ở 1-D nó về 0 trong đúng 1 bước (`h = 1/λ`).
5. **Thích ứng ngây thơ thì sập:** `gradratio` census T=7 worst ~0.188085
   (vẫn > 3/16), tệ hơn cả hằng h=1 khoảng 28 lần; ở 1-D λ=1/4 nó kẹt tại
   `x = −11/60`, `f = 121/28800` sau 7 bước vì bước bị kẹp ở trần 8.
   Ngược lại `flip` khá tốt: census T=7 worst
   `540156782252196025/4722366482869645213696 ≈ 1.144×10⁻⁴`.
6. **Oracle lưới rời rạc thắng Silver trên lưới hữu hạn:** T=3, oracle trên
   lưới bước {1/2,…,3} chọn `(1,2,3)`, sup lưới λ=i/128 là
   `3932824428225/140737488355328 ≈ 0.027944`, bằng ~0.796 lần Silver
   (~0.035097). T=7 oracle chọn `(1,1,2,3,3,3,3)`, ~0.011006 so với Silver
   ~0.013418 (tỉ lệ ~0.820). Tối ưu tiệm cận ≠ tối ưu trên lưới census hữu hạn.
7. **Ngẫu nhiên hóa lấy mẫu trước thắng cả hai lịch xác định thành phần:**
   T=3, trộn 50/50 lịch hằng `(1,1,1)` và `(3/2,2,3/2)`: worst kỳ vọng
   `E[2f] = 25144405234184249/576460752303423488 ≈ 0.043619` tại λ=29/256,
   nhỏ hơn từng lịch riêng (~0.056648 và đúng `1/16 = 0.0625`). Minimax trên
   tập hữu hạn được cải thiện thật sự bởi trộn xác suất — cơ chế đứng sau
   khẳng định "lịch ngẫu nhiên đạt cùng mũ kỳ vọng" trong abstract, ở quy mô đồ chơi.
8. **Strongly convex: điểm giao nhau theo κ.** T=15, worst `f_T/f_0`:
   κ=4 (μ=1/4) hằng tối ưu `h*=8/5` đạt `205891132094649/931322574615478515625
   ≈ 2.21×10⁻⁷`, Silver chỉ ~8.67×10⁻⁴; nhưng κ=16 Silver ~0.009834 thắng
   hằng tối ưu ~0.023403, và κ=64 Silver ~0.347687 thắng ~0.391576.
   Silver không thiết kế cho strongly convex nhưng vẫn thắng khi κ đủ lớn ở T hữu hạn này.

## Chạy

```bash
python3 -m unittest discover -s tests   # 23 test
python3 -m benchmarks.bench             # 9 bảng census (~22 giây)
```

## Giới hạn mô hình

- Chỉ quadratic chéo, phổ rời rạc hữu hạn trong census; không có hàm lồi trơn
  tổng quát, không nhiễu, không ràng buộc. Kết quả census không suy ra mũ tiệm cận.
- Worst-case là trên lưới λ hữu hạn, không phải sup liên tục trên [0,1]
  (lưới mịn nhất i/512; λ tối ưu thật nằm giữa các điểm lưới).
- Chính sách thích ứng là tự chế; `bb`/`flip`/`gradratio` có kẹp bước tùy chọn,
  đổi kẹp là đổi số. `linesearch` dùng thông tin mạnh hơn một gradient/vòng.
- Số học exact có giá: Fraction của `linesearch` phình rất nhanh
  (worst census T=7 đã dài 3025 ký tự; T=16 không chạy nổi trong bench),
  nên census thích ứng dừng ở T=7 và T lớn chỉ chạy instance xấu nhất.
- Không tái lập chính sách/chứng minh của arXiv:2612.38130 (chỉ đọc abstract).

## English summary

Exact-arithmetic lab inspired by the abstract of arXiv:2612.38130 (adaptive GD
breaking the silver rate). On self-defined diagonal quadratics with scalar
steps, rationals are `Fraction`s and silver steps are exact elements of
Q(√2); floats are display-only. Findings: the silver schedule's grid
worst-case effective exponent decreases toward s = log2(1+√2) ≈ 1.2716
(1.2850 at T=31) while constant-step tends to 1; on a coarse finite-spectrum
census silver loses to constant steps and a Barzilai–Borwein secant policy
crushes it (finite-spectrum artefact, not evidence for the paper's exponent);
greedy exact line search loses to BB despite extra function information; a
naive gradient-ratio policy stalls; a discrete-grid oracle schedule and a
50/50 pre-sampled randomised mix both beat their deterministic counterparts
on finite grids; and silver vs. optimal constant step cross over between
κ=4 and κ=16 at T=15. This lab does not reproduce the paper's policy or proof.
