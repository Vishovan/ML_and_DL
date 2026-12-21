(declare-fun upper () Int)
(declare-fun lower () Int)
(assert (not (= (<= lower upper) true)))

(check-sat)
