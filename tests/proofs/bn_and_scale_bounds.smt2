(set-logic QF_LRA)

; Prove real-arithmetic invariants for FlexibleUNet BatchNorm epsilon safety and
; transforms.scale_intensity numerator ordering and bounds.

(declare-const running_var Real)
(declare-const low Real)
(declare-const high Real)
(declare-const x Real)
(declare-const x1 Real)
(declare-const x2 Real)

; 1. FlexibleUNet BN epsilon (1e-3): non-negative running_var keeps denominator strictly positive.
(push)
(assert (>= running_var 0.0))
(assert (not (>= (+ running_var 0.001) 0.001)))
(check-sat)
(pop)

; 2. scale_intensity numerator bounds and monotonicity:
;    low < high and low <= x <= high => 0 <= x - low <= high - low, and x1 <= x2 preserves order.
(push)
(assert (< low high))
(assert (and (<= low x) (<= x high)))
(assert (and (<= low x1) (<= x1 x2) (<= x2 high)))
(assert (not (and (<= 0.0 (- x low))
                  (<= (- x low) (- high low))
                  (<= (- x1 low) (- x2 low)))))
(check-sat)
(pop)

; 3. Constant-frame shortcut: when low == high, multiplying by 0.0 maps every value to 0.0.
(push)
(assert (= low high))
(assert (= x low))
(assert (not (= (* x 0.0) 0.0)))
(check-sat)
(pop)
