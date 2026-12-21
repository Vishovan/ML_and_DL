(declare-fun upper () Int)
(declare-fun x () Int)
(declare-fun lower () Int)
(assert (let ((a!1 (ite (< (- x lower) 0)
                0
                (ite (> (- x lower) (- upper lower)) (- upper lower) x))))
(let ((a!2 (and (=> (< x lower) (= a!1 lower))
                (=> (> x upper) (= a!1 upper))
                (=> (and (>= x lower) (<= x upper)) (= a!1 x))
                (>= a!1 lower)
                (<= a!1 upper))))
  (and (<= lower upper) (not a!2)))))

(check-sat)
