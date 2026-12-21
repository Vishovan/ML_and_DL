(declare-fun x () Int)
(declare-fun upper () Int)
(declare-fun lower () Int)
(assert (let ((a!1 (ite (< (- x lower) 0)
                lower
                (ite (> (- x lower) (- upper lower))
                     (+ lower (- upper lower))
                     (+ lower (- x lower))))))
(let ((a!2 (= a!1 (ite (< x lower) lower (ite (> x upper) upper x)))))
  (and (<= lower upper) (or (not a!2))))))

(check-sat)
