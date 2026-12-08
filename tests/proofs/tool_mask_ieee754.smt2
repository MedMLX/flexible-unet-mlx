(set-logic QF_FP)

; Prove IEEE-754 binary32 equivalence between transforms.tool_mask and (argmax([bg, tl]) == 1),
; covering ties (-0.0 vs +0.0, +-inf), finite ordering, subnormals, and NaN precedence.

(declare-const bg Float32)
(declare-const tl Float32)

; NumPy argmax comparison on [bg, tl]: index 1 beats index 0 iff tl >_argmax bg,
; where NaN strictly beats non-NaN and non-NaN uses IEEE-754 strict greater-than.
(define-fun argmax_is_tool ((b Float32) (t Float32)) Bool
  (or (and (fp.isNaN t) (not (fp.isNaN b)))
      (and (not (fp.isNaN b)) (not (fp.isNaN t)) (fp.gt t b))))

; Implementation in transforms.tool_mask:
;   mask = np.greater(tool, background)
;   unordered = np.isnan(tool) & ~np.isnan(background)
;   return mask | unordered
(define-fun tool_mask_impl ((b Float32) (t Float32)) Bool
  (or (fp.gt t b)
      (and (fp.isNaN t) (not (fp.isNaN b)))))

; 1. Exact equivalence across all 2^64 pairs of IEEE-754 binary32 values.
(push)
(assert (distinct (tool_mask_impl bg tl) (argmax_is_tool bg tl)))
(check-sat)
(pop)

; 2. Ties (including -0.0 vs +0.0, +inf vs +inf, -inf vs -inf) select class 0 (false).
(push)
(assert (fp.eq bg tl))
(assert (tool_mask_impl bg tl))
(check-sat)
(pop)

; 3. NaN background always selects class 0 (false).
(push)
(assert (fp.isNaN bg))
(assert (tool_mask_impl bg tl))
(check-sat)
(pop)

; 4. NaN tool against non-NaN background always selects class 1 (true).
(push)
(assert (fp.isNaN tl))
(assert (not (fp.isNaN bg)))
(assert (not (tool_mask_impl bg tl)))
(check-sat)
(pop)
