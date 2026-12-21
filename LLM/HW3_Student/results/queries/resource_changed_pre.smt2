(declare-fun capacity () Int)
(declare-fun used () Int)
(assert (and (>= capacity 0) (>= used 0) (<= used capacity)))

(check-sat)
