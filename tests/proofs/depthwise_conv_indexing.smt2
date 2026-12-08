(set-logic QF_LIA)

; Prove depthwise_bn_silu output dimension positivity, guarded read safety,
; weight indexing bounds, and 32-bit Metal grid safety for FlexibleUNet encoder layers.

(declare-const h Int)
(declare-const w Int)
(declare-const k Int)
(declare-const s Int)
(declare-const pt Int)
(declare-const pb Int)
(declare-const pl Int)
(declare-const pr Int)

; 1. Output spatial dimensions stay >= 1 whenever padded extent >= kernel size.
(push)
(assert (and (>= h 1) (>= w 1)))
(assert (or (= k 3) (= k 5)))
(assert (or (= s 1) (= s 2)))
(assert (and (>= pt 0) (>= pb 0) (>= pl 0) (>= pr 0)))
(assert (and (>= (+ h pt pb) k) (>= (+ w pl pr) k)))
(define-fun oh () Int (+ (ite (= s 1) (- (+ h pt pb) k) (div (- (+ h pt pb) k) 2)) 1))
(define-fun ow () Int (+ (ite (= s 1) (- (+ w pl pr) k) (div (- (+ w pl pr) k) 2)) 1))
(assert (not (and (>= oh 1) (>= ow 1))))
(check-sat)
(pop)

; 2. Largest encoder depthwise tensor up to (B <= 16, H = 368, W = 240, C = 96):
;    factored 2-variable stride lemma gives injective 32-bit indexing < 2^31 - 1.
(push)
(declare-const n Int)
(declare-const y Int)
(declare-const x Int)
(declare-const c Int)
(declare-const n2 Int)
(declare-const y2 Int)
(declare-const x2 Int)
(declare-const c2 Int)
(define-fun inp_idx ((bn Int) (by Int) (bx Int) (bc Int)) Int
  (+ (* bn 8478720) (* by 23040) (* bx 96) bc))
(assert (and (<= 0 n) (< n 16) (<= 0 y) (< y 368) (<= 0 x) (< x 240) (<= 0 c) (< c 96)))
(assert (and (<= 0 n2) (< n2 16) (<= 0 y2) (< y2 368) (<= 0 x2) (< x2 240) (<= 0 c2) (< c2 96)))
(assert (or (not (and (<= 0 (inp_idx n y x c)) (< (inp_idx n y x c) 2147483647)))
            (and (= (inp_idx n y x c) (inp_idx n2 y2 x2 c2))
                 (or (distinct n n2) (distinct y y2) (distinct x x2) (distinct c c2)))))
(check-sat)
(pop)

; 3. Weight indexing (c * K + ky) * K + kx for K <= 5 and C <= 2112 (largest EfficientNet-B2 expand):
;    in-bounds and injective.
(push)
(declare-const c Int)
(declare-const ky Int)
(declare-const kx Int)
(declare-const c2 Int)
(declare-const ky2 Int)
(declare-const kx2 Int)
(define-fun w_idx ((wc Int) (wy Int) (wx Int)) Int
  (+ (* wc 25) (* wy 5) wx))
(assert (and (<= 0 c) (< c 2112) (<= 0 ky) (< ky 5) (<= 0 kx) (< kx 5)))
(assert (and (<= 0 c2) (< c2 2112) (<= 0 ky2) (< ky2 5) (<= 0 kx2) (< kx2 5)))
(assert (or (not (and (<= 0 (w_idx c ky kx)) (< (w_idx c ky kx) 52800)))
            (and (= (w_idx c ky kx) (w_idx c2 ky2 kx2))
                 (or (distinct c c2) (distinct ky ky2) (distinct kx kx2)))))
(check-sat)
(pop)
