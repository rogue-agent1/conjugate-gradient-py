#!/usr/bin/env python3
"""Conjugate gradient — iterative solver for symmetric positive definite Ax=b."""
import math

def cg_solve(A, b, tol=1e-10, max_iter=1000):
    n = len(b); x = [0]*n
    r = list(b); p = list(r)
    rs_old = sum(ri*ri for ri in r)
    for _ in range(max_iter):
        Ap = [sum(A[i][j]*p[j] for j in range(n)) for i in range(n)]
        pAp = sum(p[i]*Ap[i] for i in range(n))
        if abs(pAp) < 1e-15: break
        alpha = rs_old / pAp
        x = [x[i]+alpha*p[i] for i in range(n)]
        r = [r[i]-alpha*Ap[i] for i in range(n)]
        rs_new = sum(ri*ri for ri in r)
        if math.sqrt(rs_new) < tol: break
        p = [r[i]+(rs_new/rs_old)*p[i] for i in range(n)]
        rs_old = rs_new
    return x

def main():
    A = [[4,1],[1,3]]; b = [1,2]
    x = cg_solve(A, b)
    print(f"Solution: {[f'{v:.6f}' for v in x]}")

if __name__ == "__main__": main()
