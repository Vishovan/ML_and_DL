(declare-fun capacity () Int)
(declare-fun used () Int)
(declare-fun request () Int)
(assert (let ((a!1 (=> (<= request capacity)
               (= (ite (<= request capacity) (+ used request) used)
                  (+ used request))))
      (a!2 (=> (not (<= request capacity))
               (= (ite (<= request capacity) (+ used request) used) used))))
(let ((a!3 (and (= (<= request capacity) (<= (+ used request) capacity))
                a!1
                a!2
                (>= (ite (<= request capacity) (+ used request) used) 0)
                (<= (ite (<= request capacity) (+ used request) used) capacity))))
  (and (>= capacity 0) (>= used 0) (<= used capacity) (>= request 0) (not a!3)))))

(check-sat)
