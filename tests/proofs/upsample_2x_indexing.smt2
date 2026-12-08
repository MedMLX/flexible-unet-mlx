(set-logic QF_LIA)

; Prove 2x decoder upsample_concat2d(..., mode="nearest", skip_first=True) channel partition,
; nearest coordinate bounds, and 32-bit Metal grid safety for FlexibleUNet decoder levels.

(declare-const c Int)
(declare-const ci Int)
(declare-const cs Int)
(declare-const oy Int)
(declare-const ox Int)
(declare-const h Int)
(declare-const w Int)

; 1. Channel partition (skip_first = true): [0, cs) maps to skip channel c and
;    [cs, cs + ci) maps to upsampled channel (c - cs).
(push)
(assert (and (>= ci 1) (>= cs 1)))
(assert (and (<= 0 c) (< c (+ ci cs))))
(define-fun is_skip () Bool (< c cs))
(assert (not (ite is_skip
                  (and (<= 0 c) (< c cs))
                  (and (<= 0 (- c cs)) (< (- c cs) ci)))))
(check-sat)
(pop)

; 1b. Final decoder level (cs = 0, skip=None): every channel [0, ci) maps to inp channel c.
(push)
(assert (>= ci 1))
(assert (and (<= 0 c) (< c ci)))
(assert (not (and (not (< c 0)) (<= 0 (- c 0)) (< (- c 0) ci))))
(check-sat)
(pop)

; 2. Nearest 2x coordinate mapping keeps input indices inside [0, h - 1] x [0, w - 1].
(push)
(assert (and (>= h 1) (>= w 1)))
(assert (and (<= 0 oy) (< oy (* 2 h))))
(assert (and (<= 0 ox) (< ox (* 2 w))))
(define-fun iy () Int (div oy 2))
(define-fun ix () Int (div ox 2))
(assert (not (and (<= 0 iy) (< iy h) (<= 0 ix) (< ix w))))
(check-sat)
(pop)

; 3. Factored 2-variable stride lemma on FlexibleUNet decoder level 0
;    (batch N <= 64, OH = 46, OW = 30, CI = 352, CS = 120 => C = 472)
;    and decoder level 4 (batch N <= 64, OH = 736, OW = 480, CI = 32, CS = 0 => C = 32).
(push)
(declare-const n Int)
(declare-const n2 Int)
(declare-const oy2 Int)
(declare-const ox2 Int)
(declare-const c2 Int)
(define-fun idx0 ((bn Int) (by Int) (bx Int) (bc Int)) Int
  (+ (* bn 651360) (* by 14160) (* bx 472) bc))
(assert (and (<= 0 n) (< n 64) (<= 0 oy) (< oy 46) (<= 0 ox) (< ox 30) (<= 0 c) (< c 472)))
(assert (and (<= 0 n2) (< n2 64) (<= 0 oy2) (< oy2 46) (<= 0 ox2) (< ox2 30) (<= 0 c2) (< c2 472)))
(assert (or (not (and (<= 0 (idx0 n oy ox c)) (< (idx0 n oy ox c) 2147483647)))
            (and (= (idx0 n oy ox c) (idx0 n2 oy2 ox2 c2))
                 (or (distinct n n2) (distinct oy oy2) (distinct ox ox2) (distinct c c2)))))
(check-sat)
(pop)

(push)
(declare-const n Int)
(declare-const n2 Int)
(declare-const oy2 Int)
(declare-const ox2 Int)
(declare-const c2 Int)
(define-fun idx4 ((bn Int) (by Int) (bx Int) (bc Int)) Int
  (+ (* bn 11304960) (* by 15360) (* bx 32) bc))
(assert (and (<= 0 n) (< n 64) (<= 0 oy) (< oy 736) (<= 0 ox) (< ox 480) (<= 0 c) (< c 32)))
(assert (and (<= 0 n2) (< n2 64) (<= 0 oy2) (< oy2 736) (<= 0 ox2) (< ox2 480) (<= 0 c2) (< c2 32)))
(assert (or (not (and (<= 0 (idx4 n oy ox c)) (< (idx4 n oy ox c) 2147483647)))
            (and (= (idx4 n oy ox c) (idx4 n2 oy2 ox2 c2))
                 (or (distinct n n2) (distinct oy oy2) (distinct ox ox2) (distinct c c2)))))
(check-sat)
(pop)
