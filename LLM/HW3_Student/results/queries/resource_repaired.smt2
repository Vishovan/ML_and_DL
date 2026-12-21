(declare-fun capacity () Int)
(declare-fun used () Int)
(declare-fun request () Int)
(assert (let ((a!1 (ite (<= (+ used request) capacity) (+ used request) used)))
(let ((a!2 (=> (not (<= (+ used request) capacity)) (= a!1 used))))
(let ((a!3 (and (= (<= (+ used request) capacity)
                   (<= (+ used request) capacity))
                (=> (<= (+ used request) capacity) (= a!1 (+ used request)))
                a!2
                (>= a!1 0)
                (<= a!1 capacity))))
  (and (>= capacity 0) (>= used 0) (<= used capacity) (>= request 0) (not a!3))))))

(check-sat)
