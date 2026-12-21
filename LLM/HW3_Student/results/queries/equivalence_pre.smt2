(declare-fun upper () Int)
(declare-fun lower () Int)
(assert (<= lower upper))

(check-sat)
