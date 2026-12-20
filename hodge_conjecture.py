"""호지 추측 — 수치해석 · 선형대수 · 산술 텐서 기하 세 관점 검증기
실행: python3 hodge_conjecture.py
출력: 화면 + 호지_추측_결과.txt

계산 대상
 - 페르마 곡면 X_d: x0^d + x1^d + x2^d + x3^d = 0 의 호지 수와 피카르 수(호지류의 개수)
 - 페르마 초곡면의 호지 수 분포 (독립 균등변수의 합 → 정규분포)
 - 아벨 곡면 E×E 에서 매개변수 τ 에 따른 유리 (1,1)류의 차원 (호지 자취)
"""
import itertools, math
import numpy as np
from math import gcd, comb

LOG = []
def P(s=""):
    print(s); LOG.append(s)

def fermat_chars(d, n=4):
    """α=(a_0..a_{n-1}), 1≤a_i≤d-1, Σa_i ≡ 0 mod d  (곡면이면 n=4)"""
    return [a for a in itertools.product(range(1, d), repeat=n) if sum(a) % d == 0]
def level(a, d): return sum(a)//d          # |α| : 1 → H^{2,0}, 2 → H^{1,1}, 3 → H^{0,2}
def units(d): return [t for t in range(1, d) if gcd(t, d) == 1]
def orbit(a, d): return frozenset(tuple((t*x) % d for x in a) for t in units(d))

# ════════════════════════════════════════════════════════════════
P("■ 1. 수치해석 관점")
# ════════════════════════════════════════════════════════════════
P("\n[1-1] 페르마 곡면의 호지 수: 지표를 세어 구하고 닫힌식과 비교")
P("  d   h20(셈)  h20=C(d-1,3)   h11(셈)  h11=(2d³-6d²+7d)/3   b2=d³-4d²+6d-2")
for d in range(3, 11):
    A = fermat_chars(d)
    h20 = sum(1 for a in A if level(a, d) == 1); h02 = sum(1 for a in A if level(a, d) == 3)
    h11 = sum(1 for a in A if level(a, d) == 2) + 1
    P(f"  {d:2d}  {h20:6d}  {comb(d-1,3):8d}     {h11:7d}   {(2*d**3-6*d**2+7*d)//3:10d}         {h20+h02+h11:6d} = {d**3-4*d**2+6*d-2}")
P("\n[1-2] 독립 부분의 규칙: 초곡면 호지 수 = 독립 균등변수 a_i 의 합의 분포 → 정규분포로 수렴")
for d, n in [(3, 10), (3, 30), (5, 20), (5, 60)]:
    # h^{n-q,q}_prim = #{α ∈ {1..d-1}^{n+2}: Σa = (q+1)d} : 다항식 거듭제곱으로 셈
    poly = np.array([0]+[1]*(d-1), dtype=object); tot = np.array([1], dtype=object)
    for _ in range(n+2): tot = np.convolve(tot, poly)
    h = np.array([tot[(q+1)*d] if (q+1)*d < len(tot) else 0 for q in range(n+1)], dtype=float)
    qs = np.arange(n+1); pr = h/h.sum()
    mu = (pr*qs).sum(); var = (pr*(qs-mu)**2).sum()
    sk = (pr*(qs-mu)**3).sum()/var**1.5; ku = (pr*(qs-mu)**4).sum()/var**2-3
    var_th = (n+2)*(d-2)/(12*d)
    P(f"  d={d}, dim={n:2d}: 평균 {mu:.4f} (대칭 중심 {n/2}), 분산 {var:.4f} (이론 ≈ {var_th:.4f}), 왜도 {sk:+.1e}, 첨도초과 {ku:+.4f}")
P("  → 차원이 커질수록 첨도초과 → 0: 호지 수의 모양은 중심극한정리의 규칙을 따른다")

# ════════════════════════════════════════════════════════════════
P("\n■ 2. 선형대수 관점")
# ════════════════════════════════════════════════════════════════
P("\n[2-1] 베유 연산자 C 는 H^{p,q} 에서 i^{p−q} 로 작용 — (p,p) 칸은 90° 회전에 불변")
tau = 0.3 + 1.1j                                   # 타원곡선 C/(Z+τZ)
Pm = np.array([[1, tau.real], [0, tau.imag]])       # 격자 기저 → R² 좌표
Jm = np.linalg.inv(Pm) @ np.array([[0, -1], [1, 0]]) @ Pm   # 복소구조를 유리 기저로 본 행렬
P(f"  E_τ (τ={tau}): H¹ 위 복소구조 J 의 고윳값 = {np.round(np.linalg.eigvals(Jm), 10)}  (±i: H^{{1,0}}, H^{{0,1}})")
P("  H² = Λ²H¹ 위에서는 J∧J 의 고윳값 = (i)(−i) = 1 → H^{1,1} 은 회전 불변 칸")
P("\n[2-2] 매개변수가 특수값일 때 교집합이 커진다: E×E 의 유리 (1,1)류 차원")
basis = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]       # Λ²Q⁴, 좌표 (x1,y1,x2,y2)
def wedge_sign(a, b):
    idx = list(a)+list(b)
    if len(set(idx)) < 4: return 0
    perm = idx; s = 1
    for i in range(4):
        for j in range(i+1, 4):
            if perm[i] > perm[j]: s = -s
    return s
# Ω = dz1∧dz2 = (x1+τy1)∧(x2+τy2) = x1∧x2 + τ(x1∧y2 + y1∧x2) + τ² y1∧y2
Om = {0: {(0,2): 1}, 1: {(0,3): 1, (1,2): 1}, 2: {(1,3): 1}}
rows = {k: [sum(c*wedge_sign(b, e) for e, c in Om[k].items()) for b in basis] for k in Om}
A_, B_, C_ = (np.array(rows[k], float) for k in (0, 1, 2))
cases = {"일반 τ (1, τ, τ² 이 Q 위 독립)": np.vstack([A_, B_, C_]),
         "τ = i      (τ² = −1, CM)":       np.vstack([A_-C_, B_]),
         "τ = e^{iπ/3} (τ² = τ − 1, CM)":   np.vstack([A_-C_, B_+C_])}
for name, Mx in cases.items():
    rk = np.linalg.matrix_rank(Mx)
    P(f"  {name}: 조건 행렬 계수 {rk} → 유리 (1,1)류 차원 ρ = 6 − {rk} = {6-rk}")
P("  (알려진 값: 일반 E×E 는 ρ=3, CM 이면 ρ=4)")

# ════════════════════════════════════════════════════════════════
P("\n■ 3. 산술 텐서 기하 관점")
# ════════════════════════════════════════════════════════════════
P("\n[3-1] 매개변수끼리 교집합 없음: 지표 α 의 갈루아 궤도 {tα : t∈(Z/d)*} 는 서로 겹치지 않는 분할")
P("      호지류 판정은 궤도 위에서 일정 → 피카르 수 ρ = 1 + #{α : 모든 t 에 대해 |tα| = 2}")
P("  d   지표 수  궤도 수  궤도 겹침  ρ(셈)   기대값")
known = {4: 20, 6: 86}
for d in range(3, 13):
    A = fermat_chars(d); Aset = set(A)
    orbs = {}
    for a in A: orbs.setdefault(orbit(a, d), None)
    covered = sum(len(o) for o in orbs)                  # 궤도가 분할이면 = 지표 수
    hodge = [a for a in A if all(level(tuple((t*x) % d for x in a), d) == 2 for t in units(d))]
    const_on_orbit = all(len({all(level(tuple((t*x) % d for x in b), d) == 2 for t in units(d)) for b in o}) == 1 for o in orbs)
    rho = 1+len(hodge)
    if gcd(d, 6) == 1: ref = f"3(d-1)(d-2)+1 = {3*(d-1)*(d-2)+1}"
    elif d in known: ref = f"문헌값 {known[d]}"
    else: ref = ""
    P(f"  {d:2d}  {len(A):6d}  {len(orbs):6d}   {covered-len(Aset):6d}    {rho:5d}   {ref}   (궤도 위 일정: {const_on_orbit})")
P("\n[3-2] 유리수와 초월수: 페르마 곡면에서 지표 α 칸의 주기는 Π Γ(a_i/d) / Γ(|α|) 에 비례한다")
from math import gamma, pi
def gprod(a, d):
    v = 1.0
    for x in a: v *= gamma(x/d)
    return v/gamma(sum(a)/d)
for a, tag in [((1, 3, 1, 3), "호지류 (|tα|=2, t=1,3)"), ((1, 1, 3, 3), "호지류"), ((1, 1, 1, 1), "H^{2,0} 칸 (호지류 아님)")]:
    v = gprod(a, 4)
    P(f"  d=4, α={a} {tag}: ΠΓ/Γ = {v:.12f},  ÷(2π)² = {v/(2*pi)**2:.12f}")
P("  → 호지류 칸은 Γ(x)Γ(1−x) = π/sin(πx) 로 짝지어져 (2π)² 의 유리수배(1/2)로 떨어진다.")
P("    호지류가 아닌 칸에는 Γ(1/4)⁴ 이 남는다 (Γ(1/4) 는 초월수, 추드노프스키 1976).")

open("호지_추측_결과.txt", "w", encoding="utf-8").write("\n".join(LOG)+"\n")
