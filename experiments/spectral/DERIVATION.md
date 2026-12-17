# Sampling rank C for the spectral Born machine kernel

## Kernel

Data rows are x in Z_d^n (here d = 16, n = 36). A character k in Z_d^n gives the per-row feature
chi_k(x) = omega^(k.x), with omega = exp(2 pi i / d) and |chi_k(x)| = 1. The loss draws characters from the product law
P(k) = prod_j P_1(k_j). For the complete-graph heat kernel, P_1(0) = pi_0 and P_1(u) = (1 - pi_0) / (d - 1) for u != 0,
with pi_0 = 1 / (1 + (d - 1) e^(-t d)). tcdq draws the identity k = 0 too, so it stays in the law.

The kernel is the mean of chi_k(x) conj(chi_k(y)) over P. It factorizes over sites,

    K(x, y) = prod_j kappa_1(x_j - y_j),   kappa_1(0) = 1,   kappa_1(u != 0) = r = pi_0 - (1 - pi_0) / (d - 1),

so K = r^Hamming(x, y). K is real because P_1 is symmetric under k -> -k. The paper's setting, mean drawn weight
n (1 - pi_0) = 3, gives pi_0 = 11/12, t = ln(165)/16 = 0.3191 and r = 41/45 = 0.9111.

The loss is MMD^2 = E_k |mu_p(k) - mu_q(k)|^2. With R drawn characters it equals w^T K_R w, with
K_R = (1/R) sum_r chi_(k_r) chi_(k_r)^* and w the real difference of the two empirical weight vectors. Only Re K_R enters.

## The identity with complex characters

Let H be the centring matrix on the N training rows and g_k = H chi_k the centred feature vector. Then

    Var_k = |g_k|^2 / N = 1 - |t_k|^2,   Cov(k, k') = g_k^* g_k' / N,   t_k = (1/N) sum_x chi_k(x).

The draws are independent with E[g g^*] = HKH, so

    E ||H (K_R - K) H||_F^2 = (1/R) (E ||g g^*||_F^2 - ||HKH||_F^2) = (1/R) (N^2 E[Var^2] - ||HKH||_F^2),

and ||HKH||_F^2 = E_(k,k') |g_k^* g_k'|^2 = N^2 E[|Cov|^2]. The relative Gram-matrix error is therefore C / R with

    C + 1 = E[Var^2] / E[|Cov|^2] = E[(1 - |t_k|^2)^2] / (||HKH||_F^2 / N^2).

This is the binary identity with |.|^2 in Var and Cov. It holds unchanged for the complex Gram matrix K_R.

## The real part, which the loss uses

Re(g g^*) = (g g^* + conj(g) g^T) / 2, so ||Re(g g^*)||_F^2 = (|g|^4 + |g^T g|^2) / 2. Here g^T g / N = t_2k - t_k^2 is the
pseudo-variance (chi_k^2 = chi_2k). The relative error of Re K_R is C_re / R with

    C_re + 1 = E[((1 - |t_k|^2)^2 + |t_2k - t_k^2|^2) / 2] / (||HKH||_F^2 / N^2).

C_re lies between (C - 1)/2 and C. It is (C - 1)/2 when the characters' phases are spread evenly over the rows, so that
each complex character acts like two uncorrelated real features (cos and sin). It equals C for real characters, which
for d = 2 recovers the paper's C.

## Closed-form pair term

||HKH||_F^2 = sum K^2 - (2/N) sum_x (sum_y K(x, y))^2 + (sum K)^2 / N^2. With one-hot rows, Hamming = n - onehot(x).onehot(y),
so blocks of K are one matrix product followed by r^(.). N = 10^4 takes 20 s on a CPU (potts.gram_rank). Only the
single term E[Var^2] is drawn, a mean of numbers in [0, 1].

## Check on an enumerable case (identity_check.py)

d = 4, 4 sites (all 256 characters), mean weight 1, N = 300 rows from the 4-site clock ring at T = 0.7:

- K built from the characters equals r^Hamming to 4e-15, and its imaginary part is 1e-16.
- Enumerated C = 10.68 and C_re = 6.42. gram_rank with 4 x 20 000 draws gives 10.72 and 6.45.
- The relative Gram error over 4000 Monte Carlo draws of R characters:

| R  | complex, MC | C / R  | real part, MC | C_re / R |
|----|-------------|--------|---------------|----------|
| 4  | 2.660       | 2.670  | 1.600         | 1.606    |
| 16 | 0.665       | 0.668  | 0.398         | 0.402    |
| 64 | 0.167       | 0.167  | 0.101         | 0.100    |

## The clock-model training rows

N = 10^4, mean weight 3: C = 3104 and **C_re = 1572** (`potts.py --rank`, 5 seeds of 4096 characters, 0.4% spread in
C + 1). The guideline runs use the fixed draw seed 0, which gives C_re = 1561.1 and R = 1562. C_re / N = 0.16.

C is large because most drawn characters have a nonzero net charge sum_j k_j mod 16. The data moment of such a
character vanishes by the global rotation symmetry, so Var is close to 1. Rows with different global angles differ at
about 34 sites, so their kernel values are near r^34 = 0.04. Together this gives ||HKH||_F^2 / N^2 = 3e-4.

## Which constant sets R

The guideline arm uses R = ceil(C_re) (decided 2026-12-06). The loss estimates Re K, not the complex K, so C_re is the
constant for which the Gram-matrix error of the loss estimator is C_re / R, the sense of the binary identity. For binary
data the characters are real and C_re = C, so this is the paper's guideline unchanged. Here C_re is about C / 2,
because each complex character acts like two uncorrelated real features.
