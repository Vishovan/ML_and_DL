(declare-fun capacity () Int)
(declare-fun used () Int)
(declare-fun request () Int)
(assert (not (= (and (>= capacity 0) (>= used 0) (<= used capacity) (>= request 0))
        (and (>= capacity 0) (>= used 0) (<= used capacity)))))

(check-sat)
