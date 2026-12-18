# rope-harmonics-lab

Mô phỏng đồ chơi của **Predictable Output Harmonics When Key Quantization
Breaks RoPE Shift Invariance** ([arXiv:2612.27635](https://arxiv.org/abs/2612.27635),
nộp 16/12/2026): RoPE làm attention bất biến theo độ dịch vị trí toàn cục
trong số học chính xác, nhưng lượng tử hoá key phá bất biến đó theo các hài
dự đoán được từ **đối xứng của bộ lượng tử hoá** chứ không chỉ số bit; đổi
hệ quy chiếu lượng tử hoá khôi phục bất biến với cùng chi phí lưu trữ. Bài
báo báo đồng thuận 97,9% (282/288) trên sáu bậc hài đầu ở sáu model (số tác
giả công bố, chưa tái lập nguyên trạng — repo này kiểm chứng cơ chế bằng
mô hình một cặp RoPE giải tích/FFT + attention tổng hợp riêng).

*English summary: one RoPE pair, logit error as a function of the global
position shift, FFT harmonic spectra for symmetric/asymmetric/clipped/
codebook/dynamic-scale key quantizers, selective cancellation, integer-shift
aliasing, and a d=64 attention experiment separating positional stability
from prediction fidelity (pre- vs post-RoPE quantization frames, dither,
stochastic rounding).*

## Mô hình

- Một cặp RoPE: key biên độ `a`, query biên độ `b`, góc tương đối cố định
  `delta`; độ dịch toàn cục xoay cả hai thêm `phi`. Key bị lượng tử hoá
  **sau** khi xoay (layout KV cache thường gặp) theo từng tọa độ; sai số
  logit `e(phi)` được lấy mẫu 8192 điểm trên `[0, 2π)` và FFT.
- Bộ lượng tử hoá: uniform đối xứng, bất đối xứng (zero-point `offset`
  theo đơn vị step), clipping đối xứng, codebook tùy ý, scale động theo
  token, dither (trừ/không trừ), stochastic rounding.
- Attention: `d=64`, 128 key, dịch mọi vị trí `s ∈ {1, 64, 1000}`, đo
  KL so với chính output lượng tử hoá ở `s=0` (ổn định vị trí) và KL so
  với attention chính xác (fidelity) — hai khái niệm bài báo tách riêng.

## Quy tắc chọn hài (suy ra ở đây, kiểm chứng số)

Sai số từng tọa độ `f(x) = Q(x) − x`. Nếu `Q` lẻ (`Q(−x) = −Q(x)`:
uniform đối xứng, clipping đối xứng, codebook đối xứng, sign), sai số mỗi
tọa độ là chuỗi hài lẻ theo `phi`; chiếu lên query cùng xoay chỉ còn hài
**0, 4, 8, 12, ...**. Nếu `Q` bất đối xứng, thành phần chẵn của `f` cộng
thêm hài **lẻ** (1, 3, 5, ...). Hài **≡ 2 (mod 4) bị cấm với mọi** bộ
lượng tử hoá theo tọa độ áp giống nhau cho hai tọa độ của cặp.

## Phát hiện chính (benchmark 12 bảng, ~2 giây)

- **Quy tắc chọn đúng tuyệt đối**: đối xứng (kể cả clipping, codebook lẻ,
  scale động theo token) chỉ có hài 0 mod 4 (phần còn lại < 1e-12);
  offset 0,37 mở hài lẻ chiếm 80% công suất hài ≤12, hài 2 mod 4 vẫn
  ~1e-31. Quét offset: phần hài lẻ 0 → 0,97 ở offset 0,30 rồi **về 0 ở
  offset 0,50** — lưới mid-rise lại đối xứng, hài lẻ biến mất.
- **Số bit quyết định biên độ, không quyết định bậc**: RMS sai số logit
  giảm đúng một nửa mỗi bit (0,250 @1 bit → 0,0022 @8 bit), nhưng phần
  công suất từng hài **di cư không đơn điệu**: h4 chiếm 0,47 @1 bit,
  sụp 0,03 @2 bit, lên 0,34 @5 bit; bậc trội nhảy 4 → 12 → 16 → 4 → 8.
  Quét `a/step`: hệ số c4/c8 đổi dấu nhiều lần (c4: +0,18 @0,6 → −0,097
  @1,5 → +0,024 @4) — "harmonic migration" là hàm của tỉ số biên độ/step,
  không phải của số bit tự thân.
- **Triệt tiêu chọn lọc**: hai cặp cùng tần số lệch pha key π/4 triệt
  tiêu đúng hài 4 (công suất < 1e-12) trong khi hài 8 cộng hưởng ×4;
  lệch π/8 triệt tiêu hài 8, hài 4 còn một nửa công suất cộng hưởng.
  Góc query–key `delta` quay pha c4 và giảm biên độ (0,0077 @δ=0 →
  0,0032 @δ=1,6). Nhiều key pha ngẫu nhiên: biên độ h4 của sai số trung
  bình giảm ~1/√N (0,0174 @N=1 → 0,0002 @N=1024) nhưng thành phần DC
  (+0,0103) **không triệt tiêu** — sàn sai số trung bình còn lại.
- **Aliasing dự đoán được**: dịch nguyên vị trí, đỉnh phổ sai số luôn nằm
  trên tập `{alias(4kθ)}` (kiểm chứng 6 giá trị θ từ 0,1 đến 2,8, sai
  lệch < 0,01 rad) — và đỉnh thường **không** phải alias(4θ) mà bậc cao
  hơn (θ=1,0: đỉnh 2,85 = alias(20θ), không phải 2,28 = alias(4θ)).
- **Đổi hệ quy chiếu khôi phục bất biến chính xác**: lượng tử hoá key
  **trước** RoPE cho KL theo độ dịch = 0 (máy tính ~1e-16) ở mọi shift/
  số bit, trong khi lượng tử hoá sau RoPE cho KL 0,0082 @4 bit/shift
  1000 (0,083 @2 bit). Nhưng ổn định ≠ fidelity: khung trước vẫn có KL
  so với exact 0,0034 @4 bit — chỉ là sai số đó không đổi theo vị trí.
- **Fidelity của hai khung**: step theo từng tọa độ (±3σ) thì MSE hai
  khung bằng nhau (tỉ số 1,00) bất kể tỉ lệ phương sai hai tọa độ của
  cặp tới 64 — đổi khung miễn phí. Chỉ khi **dùng chung một step** cho
  hai tọa độ, khung sau RoPE thắng fidelity (MSE 0,53–0,63× khung trước)
  nhờ xoay cân bằng phương sai — fidelity mua bằng bất ổn vị trí.
- **Dither/stochastic rounding đổi hài lấy jitter**: phổ hài bị san
  phẳng (phần bậc trội trung bình 0,45 → 0,09–0,11) nhưng vì nhiễu vẽ
  lại mỗi lần ghi cache, KL theo độ dịch trong attention còn **tệ hơn**
  hài xác định (dither trừ: 0,0108 vs đối xứng 0,0082 @shift 1000;
  stochastic: 0,0168, RMS logit cao hơn ~1,35×). Hài dự đoán được có
  thể hiệu chỉnh/triệt tiêu; jitter thì không.
- **Scale động theo token** giữ nguyên quy tắc chọn hài và giảm RMS
  (0,043 vs 0,068 ở step danh nghĩa 0,25) — đối xứng scale theo
  `max|cos|,|sin|` có chu kỳ π/2 nên không mở hài mới.
- **Clipping đối xứng** giữ quy tắc chọn nhưng dồn 90% công suất vào DC
  (key bị co về 0 một cách hệ thống): hài nhỏ đi không phải vì tốt hơn
  mà vì sai số thành thiên lệch hằng số, RMS 0,32 gấp 4,6× không clip.

## Chạy

```bash
python -m unittest discover -s tests   # 21 test
python benchmarks/bench_rope_harmonics.py
```

Chỉ cần numpy. Đây là mô hình đồ chơi một cặp/attention tổng hợp để kiểm
chứng cơ chế đối xứng–hài, không phải tái lập số liệu trên model thật của
bài báo.
