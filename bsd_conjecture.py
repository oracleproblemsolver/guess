"""BSD 추측 — 수치해석 · 선형대수 · 산술 텐서 기하 세 관점 검증기
실행: python3 bsd_conjecture.py [X]   (X = 소수 상한, 기본 200000, 약 2분)
출력: 화면 + BSD_추측_결과.txt

곡선(크레모나 최소 모형, a1=0):  y² + a3·y = x³ + a2·x² + a4·x + a6
  11a1(계수 0), 37a1(1), 389a1(2), 5077a1(3), 32a2: y²=x³−x(계수 0, CM 곡선)
"""
import sys, numpy as np

LOG = []
def P(s=""):
    print(s); LOG.append(s)

X = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
curves = {"11a1": (0, -1, 1, -10, -20, 11), "37a1": (1, 0, 1, -1, 0, 37),
          "389a1": (2, 1, 1, -2, 0, 389), "5077a1": (3, 0, 1, -7, 6, 5077),
          "32a2(CM)": (0, 0, 0, -1, 0, 32)}
sieve = np.ones(X+1, bool); sieve[:2] = False
for i in range(2, int(X**0.5)+1):
    if sieve[i]: sieve[i*i::i] = False
primes = np.nonzero(sieve)[0]; primes = primes[primes > 2]

ap = {c: [] for c in curves}; ps = {c: [] for c in curves}
for p in primes:
    p = int(p); x = np.arange(p, dtype=np.int64)
    sq = np.zeros(p, bool); sq[(x*x) % p] = True
    x2 = (x*x) % p; x3 = (x2*x) % p
    for c, (r, a2, a3, a4, a6, N) in curves.items():
        if N % p == 0: continue
        f = (x3 + a2*x2 + a4*x + a6) % p
        d = (4*f + a3*a3) % p
        s = np.where(d == 0, 0, np.where(sq[d], 1, -1)).sum()
        ap[c].append(-int(s)); ps[c].append(p)        # a_p = p+1-N_p = -Σ(·/p)
for c in curves: ap[c] = np.array(ap[c]); ps[c] = np.array(ps[c])

# ════════════════════════════════════════════════════════════════
P(f"■ 1. 수치해석 관점  (좋은 홀수 소수 p ≤ {X})")
# ════════════════════════════════════════════════════════════════
P("\n[1-1] 오일러 곱의 성장률로 계수 읽기: Π N_p/p ≈ C (log x)^r")
for c in ["11a1", "37a1", "389a1", "5077a1"]:
    Np = ps[c]+1-ap[c]; logprod = np.cumsum(np.log(Np/ps[c])); ll = np.log(np.log(ps[c]))
    m = ps[c] >= 2000
    slope = np.polyfit(ll[m], logprod[m], 1)[0]
    P(f"  {c:7s} 알려진 계수 {curves[c][0]}  →  기울기 {slope:.3f}   (log Π at p≤{ps[c][-1]} = {logprod[-1]:.3f})")
P("  (C 판본 bsd.c 는 같은 범위를 로그 간격 점 35개로 맞춰 0.03, 0.98, 2.19, 3.12 — 맞춤 점을 고르는 방식에 따라 기울기가 0.1~0.3 흔들린다)")
P("  수렴은 log log x 속도라 느리다. 이 기울기는 근거이며 계수를 정하는 방법은 아니다.")

# ════════════════════════════════════════════════════════════════
P("\n■ 2. 선형대수 관점")
# ════════════════════════════════════════════════════════════════
P("\n[2-1] 프로베니우스는 2×2 행렬: 특성다항식 T² − a_p T + p, 고윳값 √p·e^{±iθ_p}")
viol = 0; worst = 0
for c in curves:
    r = np.abs(ap[c])/(2*np.sqrt(ps[c])); worst = max(worst, r.max()); viol += (r > 1).sum()
P(f"  모든 곡선·소수에서 |a_p| ≤ 2√p (고윳값 절댓값 = √p) 위반 수 = {viol},  최대 |a_p|/2√p = {worst:.6f}")
p0 = int(ps['37a1'][10]); a0 = int(ap['37a1'][10])
ev = np.linalg.eigvals(np.array([[0, -p0], [1, a0]], float))
P(f"  예: 37a1, p={p0}, a_p={a0}: 동반행렬 고윳값 {ev[0]:.4f}, {ev[1]:.4f}, 절댓값 {abs(ev[0]):.6f} = √p {np.sqrt(p0):.6f}")
P("\n[2-2] 국소 인자 = 행렬식: L_p(s)^{-1} = det(1 − Frob_p · p^{-s})")
s_ = 1.0
detv = np.linalg.det(np.eye(2) - np.array([[0, -p0], [1, a0]], float)*p0**-s_)
P(f"  p={p0}, s=1: det = {detv:.10f},  1 − a_p/p + 1/p = {1-a0/p0+1/p0:.10f}  (= N_p/p)")

# ════════════════════════════════════════════════════════════════
P("\n■ 3. 산술 텐서 기하 관점")
# ════════════════════════════════════════════════════════════════
P("\n[3-1] 매개변수끼리 교집합 없음: 소수마다 a_p 는 E mod p 에만 의존 → 서로 다른 소수의 각 θ_p 는 서로 겹치지 않는다")
P("  분포 수준의 독립성 점검: 연속한 소수의 정규화 값 x_p = a_p/(2√p) 의 상관")
for c in curves:
    xp = ap[c]/(2*np.sqrt(ps[c]))
    P(f"  {c:9s} corr(x_p, x_next) = {np.corrcoef(xp[:-1], xp[1:])[0,1]:+.4f}   표본 {len(xp)}개 (1/√n ≈ {1/np.sqrt(len(xp)):.4f})")
P("\n[3-2] 분포에서 독립적인 부분의 규칙성: (a_p/√p)^{2k} 의 평균")
P("  비CM 곡선 → 사토-테이트(SU(2) 하르) → 카탈랑 수 1, 2, 5, 14, 42")
P("  CM 곡선   → 절반은 a_p=0, 나머지는 각이 균등 → C(2k,k)/2 = 1, 3, 10, 35, 126")
cat = [1, 2, 5, 14, 42]; cm = [1, 3, 10, 35, 126]
for c in ["11a1", "37a1", "389a1", "5077a1", "32a2(CM)"]:
    t = ap[c]/np.sqrt(ps[c])
    moms = [np.mean(t**(2*k)) for k in range(1, 6)]
    ref = cm if "CM" in c else cat
    P(f"  {c:9s} " + "  ".join(f"{m:7.3f}({r})" for m, r in zip(moms, ref)))
P("\n[3-3] CM 곡선의 규칙: p ≡ 3 (mod 4) 이면 a_p = 0")
c = "32a2(CM)"; m3 = ps[c] % 4 == 3
P(f"  p≡3 mod 4 인 {m3.sum()}개 소수 중 a_p≠0 인 수 = {(ap[c][m3] != 0).sum()}")
P("\n[3-4] 각의 히스토그램 vs (2/π)sin²θ  (11a1, 10칸)")
th = np.arccos(np.clip(ap['11a1']/(2*np.sqrt(ps['11a1'])), -1, 1))
hist, ed = np.histogram(th, bins=10, range=(0, np.pi))
for i in range(10):
    a, b = ed[i], ed[i+1]
    exp_ = len(th)*((b-a) - (np.sin(2*b)-np.sin(2*a))/2)/np.pi
    P(f"  [{a:.2f},{b:.2f}) 관측 {hist[i]:5d}  기대 {exp_:8.1f}")

open("BSD_추측_결과.txt", "w", encoding="utf-8").write("\n".join(LOG)+"\n")
