# REA: OpenCV 5.1.0 `cv::resize(INTER_LINEAR)`, u8, 1/3/4 channels, Homebrew arm64 (Apple M3)

Clean-room notes: behaviour only, no source code. Sources read: OpenCV 5.1.0 `modules/imgproc/src/resize.cpp`,
`hal/carotene` (resize), and KleidiCV tag 26.09 (`adapters/opencv`, `kleidicv/src/resize`, `include/.../resize_linear.h`).
All of sections 2-5 were reimplemented from this description and compared with the installed library: 30000 random
size pairs x {1 thread, default threads} x cn {1,3,4}, plus 1080p/4K cases: zero differing bytes (except the one
path in section 6 that was not modelled).

Notation: sw, sh, dw, dh sizes; cn channels; rx = dw/sw, ry = dh/sh (f64, the "inverse scales"); `>>` is arithmetic
shift (floor); `/` between integers is truncating division of non-negative values; rdiv(n,d) = (n + d/2) / d.

## 1. What runs
- `dsize == ssize`: plain copy.
- Passing dsize: rx = dw/sw, ry = dh/sh. Passing fx/fy instead: dsize = round-half-even(sw*fx), and rx = fx stays;
  if |rx*sw - dw| > FLT_EPSILON KleidiCV refuses and sections 4/5 apply. These notes assume the dsize form.
- NOT the textbook OpenCV 11-bit fixed point. Order of attempts: (a) KleidiCV HAL, (b) Carotene HAL,
  (c) OpenCV generic code. No IPP; INTER_LINEAR is not redirected to the exact variant.
- KleidiCV declines (single thread only, i.e. `cv::getNumThreads() == 1`), unless rx == ry == 0.5:
  - cn = 1 and rx > 1.4 and not (rx==ry==2) and not (rx==ry==4);
  - cn = 4 and rx > 1.5 (includes exact 2x upscale).
  **So single-threaded OpenCV gives different bytes (observed max difference 3) from multithreaded OpenCV for these
  upscales.** cn = 3 is never affected. Default-thread behaviour is the recommended target.
- KleidiCV accepts a size pair when any of:
  - sw == 2dw and sh == 2dh;
  - cn = 1 and (dw,dh) == (2sw,2sh) or (4sw,4sh);
  - dw >= sw (any dh) and sw*cn >= 16;
  - dw < sw and 3*dw >= sw and dw*cn >= 8 and sw*cn >= M, where M = 16 if (2*dw >= sw and cn != 3) else 32.
  Anything else (horizontal shrink by more than 3, very narrow pictures) goes to Carotene / generic.
  Only the horizontal ratio matters for the choice between up and down paths; vertical ratio is free.

## 2. KleidiCV special cases
- Exact half (sw=2dw, sh=2dh): (p00+p01+p10+p11+2) >> 2 per channel.
- cn=1 exact 2x or 4x upscale (f = 2 or 4): true bilinear in units D = 2f. px = clamp(2x+1-f, 0, (sw-1)*D),
  x0 = px/D, a = px%D, x1 = min(x0+1, sw-1); same for y with b. value =
  ((D-b)*((D-a)*S[y0][x0] + a*S[y0][x1]) + b*((D-a)*S[y1][x0] + a*S[y1][x1]) + D*D/2) / (D*D).
  (One rounding, half up.)

## 3. KleidiCV generic path (the common case, both up and down)
Two-stage: horizontal blend of the two source rows rounded to u8, then vertical blend rounded to u8.

    lerp(a, b, w) = a + (((b - a)*w + 16384) >> 15)        w in 0..32767

result = lerp( lerp(top_left, top_right, wx), lerp(bot_left, bot_right, wx), wy ).

### 3.1 Vertical
    Y  = rdiv(((dy << 16) + 32768) * sh, dh) - 32768 + 1        (signed, 16 fractional bits)
    iy = Y >> 16 ;  wy = (Y & 0xFFFF) >> 1
    rows: clamp(iy, 0, sh-1) and clamp(iy+1, 0, sh-1)

### 3.2 Horizontal: positions depend on where the output byte falls in 16-byte vector blocks
This must be reproduced; a single per-pixel formula is NOT exact. For every output byte compute (left element,
right element, wx = (X & 0xFFFF) >> 1), X being the Q16 position below; source pixel ix = X >> 16, neighbours ix, ix+1.
It is the same for all rows (precompute).

Definitions:
    s(i)     = rdiv((i*sw) << 16, dw)                                  (offset of i pixels)
    A(x)     = rdiv(((x << 16) + 32768)*sw, dw) - 32768 + 1            (direct centre-aligned position)
    C0       = rdiv(sw << 31, dw) - 2^31 + (3 << 15)                   (Q32 anchor)
    up       = dw >= sw

Ratio class r (decides the load window):
    cn=1: r=1 if 14*dw > 15*sw ; cn=3 or 4: r=1 if 2*dw > 3*sw ; (cn=2: 6*dw > 7*sw)
    else if dw >= sw: r=2
    else cn=3: r=2 if (f64)sw/dw < 1.8 else 3 ; other cn: r=2 if 2*dw >= sw else 3
Window sizes in bytes: full block F = 16*r. Half block H = 32 if (not up and (r=3 or cn=3)) else 16.
(For cn=3: H = 16 if up, else 32.)

Number of full 16-byte vectors N = 2 * floor(dw*cn / 32) if sw*cn >= F, else 0.
Remaining bytes rem = dw*cn - 16N, covered by ceil(rem/8) half blocks of 8 bytes. The last half block is pulled back
so it ends at the row end (it overwrites some bytes already produced; its values win).

### 3.2.1 cn = 1 or 4 (cn=2 alike)
Full vector v = 0..N-1, ppv = 16/cn pixels:
    G = (C0 + v*rdiv((sw*ppv) << 32, dw)) >> 16                        (Q16)
    pixel p in 0..ppv-1:  X = G + s(p)
    window base (in pixels) B = clamp(G >> 16, 0, floor(max(0, sw*cn - F)/cn)); window = F bytes from B*cn.
Half blocks, hp = 8/cn pixels each. Start: d = N*ppv, P = A(d). For each half block:
    d' = min(d, dw - hp);  P = P - (d - d')*s(1);  d = d'
    pixel p in 0..hp-1: output pixel d+p, X = P + s(p)
    B = clamp(P >> 16, 0, floor((sw*cn - H)/cn)); window = H bytes from B*cn
    then d += hp;  P += rdiv(((sw*8/cn) << 16), dw)          (8/cn computed first: rdiv(((sw*8)/cn) << 16, dw))
Channel c of the pixel uses elements ix*cn+c and (ix+1)*cn+c.

### 3.2.2 cn = 3
Full vectors come in triples covering 16 pixels (48 bytes). Triple t:
    G = (C0 + t*rdiv((sw*16) << 32, dw)) >> 16
    byte j (0..47) of the triple: pixel p = j/3, channel j%3, X = G + s(p).
N may end in the middle of a triple (N is even, not necessarily a multiple of 3).
Window base per 16-byte vector (in elements): m = smallest left element (after clamping, if up) among that vector's
first three bytes; B = clamp(m, 0, max(0, sw*3 - F)); window = F bytes from B.
Half blocks. Start e = 16N (output byte index). For each:
    e = min(e, dw*3 - 8);  x = e/3;  c0 = e%3
    P0 = A(x), P1 = A(x+1)
    E0 = (P0 >> 16)*3 + c0 ;  B = clamp(min(E0, (P1 >> 16)*3), 0, max(0, sw*3 - H)); window = H bytes from B
    First pixel: X = P0, channels c0..2. Weight = 0 for these bytes if E0 < B (negative position), else normal.
    Each following pixel k=1,2,...: X = P0 + k*s(1)  (NOT A(x+k)), channels 0..2, until 8 bytes are filled.
    e += 8

### 3.2.3 Edges
- up (dw >= sw): clamp both ix and ix+1 to [0, sw-1] (weight unchanged).
- down: no clamping; a neighbour element lying outside the block's window contributes the value 0 (relevant when
  ix+1 == sw; the weight is then normally 0). Implement the window test literally.
- Exception: cn=3, down, r=3 and (f64)sw/dw >= 2.8: in each FULL vector, the right neighbour of byte 15 is read
  from the source row even if outside the window.

## 4. Carotene path (cn = 1 or 4 only)
Reached when KleidiCV refuses (including the single-thread cases) and:
cn=1: sw >= 8, dw >= 8, dh >= 8. cn=4: sw >= 2, dw >= 2, dh >= 8, and not exact half.
(Also sanity conditions (dsize-0.5)/r - 0.5 < ssize, (dsize+0.5)/r + 0.5 >= ssize, |dsize/r - ssize| < 0.1;
true for the dsize form.) cn=3 never.
All f32: wr = (f32)(1/rx), hr = (f32)(1/ry), ox = 0.5*wr - 0.5, oy = 0.5*hr - 0.5.
Positions use a FUSED multiply-add: px = fma(x, wr, ox), py = fma(y, hr, oy).
Vertical first:
    l = floor(py), h = l+1, wl = trunc((h - py)*128)  (computed before clamping); then l = max(l,0), h = min(h, sh-1)
    V(col) = (S[l][col]*wl + S[h][col]*(128-wl) + 64) >> 7
Horizontal second:
    t = trunc(px) (toward zero); hi = t + (t < px ? 1 : 0); lo = hi-1; wlo = trunc((hi - px)*128)
    then hi = min(hi, sw-1), lo = clamp(lo, 0, sw-1)
    out = (V(lo)*wlo + V(hi)*(128-wlo) + 64) >> 7

## 5. Generic OpenCV path (cn=3 when KleidiCV refuses, and tiny pictures)
f32 position fx = (f32)((dx+0.5)*(1.0/rx) - 0.5); i = floor(fx); fx -= i; if i < 0: fx=0, i=0;
if i >= sw-1: fx=0, i=sw-1. Coefficients a0 = round_half_even((1-fx)*2048), a1 = round_half_even(fx*2048).
Vertical: same without resetting fy/i; coefficients b0,b1; rows i and i+1 each clamped to [0, sh-1].
h_k = S[row_k][i]*a0 + S[row_k][min(i+1,sw-1)]*a1   (per channel)
out = sat_u8( ( ((b0*(h0 >> 4)) >> 16) + ((b1*(h1 >> 4)) >> 16) + 2 ) >> 2 )
(rx == ry == 0.5 is redirected to the 2x2 average.)

## 6. Not reproducible / not covered
- Carotene has a separate 8UC1 routine for "x enlarges or keeps (wr<=1), y shrinks by at most 2 (1<hr<=2), sw>=16".
  It is reachable ONLY with one thread (cn=1, rx>1.4, ry<1). It was not analysed. 637 random cases hit it.
- Machines with SVE2/SME (e.g. M4) select other KleidiCV kernels; assumed bit-identical, not verified. x86_64 uses
  entirely different code (OpenCV generic / IPP); none of sections 2-4 applies there.
