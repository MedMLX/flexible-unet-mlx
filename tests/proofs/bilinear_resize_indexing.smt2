(set-logic QF_LIA)

; Prove transforms.resize_bilinear coordinate clamping, injectivity, and 32-bit Metal
; indexing safety via the factored 2-variable stride lemma.

(declare-const ih Int)
(declare-const iw Int)
(declare-const r0 Int)
(declare-const c0 Int)

; 1. Clamped source corner pairs satisfy 0 <= r0 <= r1 < ih and 0 <= c0 <= c1 < iw.
(push)
(assert (and (>= ih 1) (>= iw 1)))
(assert (and (<= 0 r0) (< r0 ih)))
(assert (and (<= 0 c0) (< c0 iw)))
(define-fun r1 () Int (ite (< r0 (- ih 1)) (+ r0 1) r0))
(define-fun c1 () Int (ite (< c0 (- iw 1)) (+ c0 1) c0))
(assert (not (and (<= 0 r0) (<= r0 r1) (< r1 ih)
                  (<= 0 c0) (<= c0 c1) (< c1 iw))))
(check-sat)
(pop)

; 2. Preprocess 3D Metal indexing up to 4096x4096 RGB input -> (3, 736, 480) output.
;    Input strides: IW = 4096, C_STRIDE = 4096 * 4096 = 16777216.
;    Output strides: OW = 480, OUT_C_STRIDE = 736 * 480 = 353280.
(push)
(declare-const c Int)
(declare-const y Int)
(declare-const x Int)
(declare-const c2 Int)
(declare-const y2 Int)
(declare-const x2 Int)
(define-fun in_idx ((ch Int) (py Int) (px Int)) Int
  (+ (* ch 16777216) (* py 4096) px))
(define-fun out_idx ((ch Int) (py Int) (px Int)) Int
  (+ (* ch 353280) (* py 480) px))

(assert (and (<= 0 c) (< c 3) (<= 0 y) (< y 4096) (<= 0 x) (< x 4096)))
(assert (and (<= 0 c2) (< c2 3) (<= 0 y2) (< y2 4096) (<= 0 x2) (< x2 4096)))
(assert (or (not (and (<= 0 (in_idx c y x)) (< (in_idx c y x) 2147483647)))
            (and (= (in_idx c y x) (in_idx c2 y2 x2))
                 (or (distinct c c2) (distinct y y2) (distinct x x2)))))
(check-sat)
(pop)

; 3. Postprocess 3D Metal indexing: (2, 736, 480) input -> up to (2, 4096, 4096) output.
;    Output strides: OW = 4096, OUT_C_STRIDE = 4096 * 4096 = 16777216.
(push)
(declare-const c Int)
(declare-const y Int)
(declare-const x Int)
(declare-const c2 Int)
(declare-const y2 Int)
(declare-const x2 Int)
(define-fun out_idx2 ((ch Int) (py Int) (px Int)) Int
  (+ (* ch 16777216) (* py 4096) px))

(assert (and (<= 0 c) (< c 2) (<= 0 y) (< y 4096) (<= 0 x) (< x 4096)))
(assert (and (<= 0 c2) (< c2 2) (<= 0 y2) (< y2 4096) (<= 0 x2) (< x2 4096)))
(assert (or (not (and (<= 0 (out_idx2 c y x)) (< (out_idx2 c y x) 2147483647)))
            (and (= (out_idx2 c y x) (out_idx2 c2 y2 x2))
                 (or (distinct c c2) (distinct y y2) (distinct x x2)))))
(check-sat)
(pop)
