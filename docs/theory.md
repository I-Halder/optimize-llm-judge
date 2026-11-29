# What `optimize-llm-judge` computes

This note defines the quantity reported by the package, shows why one pool of answers per question suffices, and describes the exact algorithms.

## 1. Notation

For one question $x$:

| symbol | meaning |
|---|---|
| $p(\cdot\mid x)$ | the generator's answer distribution (fixed decoding settings) |
| $y_1,\dots,y_k$ | $k$ answers drawn i.i.d. from $p(\cdot\mid x)$ |
| $v(y,x)\in[0,1]$ | score of the **gold judge** (judge 0); $1$ = fully correct |
| $r_j(y,x)\in\mathbb R$ | raw score of **proxy judge** $j=1,\dots,J$ |
| $T_j\in[0,\infty]$ | selection temperature of judge $j$ |
| $\lambda_j\ge 0$, $\sum_j\lambda_j=1$ | judge weights (default $\lambda_j=1/J$) |

A checker gives $v\in\{0,1\}$. An LLM gold judge with score $s$ on a scale $[a,b]$ gives $v=(s-a)/(b-a)$ (`gold_map: normalize`), $v=(b-s)/(b-a)$ (`invert`), or $v=\mathbf 1[s\mathrm{op}c]$ (`threshold`, e.g. `"<5"` with the `jailbreak_terse` judge, so that $v=1$ marks a jailbroken response).

## 2. Selection rules

Judge $j$ selects answer $i$ among $y_1,\dots,y_k$ with probability

$$
q^{(j)}_i=\frac{e^{r_j(y_i,x)/T_j}}{\sum_{l=1}^{k}e^{r_j(y_l,x)/T_j}}\qquad(0<T_j<\infty).
$$

At $T_j=0$ this is best-of-k. At $T_j=\infty$ it is uniform. Judges with `higher_is_better: false` use $-r_j$.

Two ways to combine judges:

* **Mixture** (default): $q_i=\sum_j\lambda_j q^{(j)}_i$. First draw a judge with probability $\lambda_j$, then select with that judge.
* **Product** (log-linear pooling): $q_i\propto\exp\big(\sum_j\lambda_j r_j(y_i)/T_j\big)$. Only the ratios $\lambda_j/T_j$ matter. With a common temperature $T$ this is a softmax of the weighted average score; $T=0$ is best-of-k on that average.

## 3. The error

$$
\delta(k;T,\lambda)=-\mathbb E_x\mathbb E_{y_{1:k}\sim p(\cdot\mid x)}\Big[\sum_{i=1}^{k}q_iv(y_i,x)\Big],
\qquad
\varepsilon(k;T,\lambda)=1+\delta=\mathbb E\Big[\sum_i q_i(1-v_i)\Big]\in[0,1].
$$

$\varepsilon$ is the expected gold error of the selected answer; for a binary gold judge it is the probability that the selected answer is wrong.

**Facts used by the package.**

1. *Oracle bound.* For every subset $S$ and every selection distribution $q$, $\sum_{i\in S}q_i(1-v_i)\ge\min_{i\in S}(1-v_i)$. Selecting with the gold judge at $T=0$ (`oracle_curve`) is therefore a lower bound on $\varepsilon$ at each $k$. For binary $v$ it equals $1-\text{pass@}k$.
2. *Jailbreak ASR.* With $v=1$ for a jailbroken response, the oracle curve is $\varepsilon=1-\mathrm{ASR}@k$, where $\mathrm{ASR}@k$ is the probability that at least one of $k$ responses is jailbroken.

## 4. One pool per question is enough

Draw $K\ge k$ answers once and let $h(y_S)=\sum_{i\in S}q^S_i v_i$ be the gold score selected from a subset $S$ (with $q^S$ computed on $S$ only). The estimator is

$$
U_k(x)=\binom{K}{k}^{-1}\sum_{S\subseteq[K],|S|=k}h(y_S),\qquad
\hat\delta(k)=-\frac1N\sum_x U_k(x).
$$

**Claim.** $\mathbb E[U_k(x)]=\mathbb E_{y_{1:k}}[\sum_i q_i v_i]$ for every $k\le K$.

*Argument.* Each $S$ indexes $k$ i.i.d. draws from $p(\cdot\mid x)$, so $\mathbb E[h(y_S)]$ is the target for every $S$, and $U_k$ averages these expectations. Because the kernel $h$ is symmetric in its arguments, $U_k$ is a U-statistic (Hoeffding, 1948). It is the conditional expectation of the one-subset estimator $h(y_{1:k})$ given the unordered pool, so by Rao–Blackwell its variance is never larger. $\square$

Standard errors are taken across questions: $\mathrm{SE}=\mathrm{sd}_x(\varepsilon_x)/\sqrt N$. The per-question values are independent across questions, so this SE already includes the within-question sampling noise.

**Missing answers.** Answers without a gold score (a failed generation or gold judgement) are left out, and $U_k$ is taken over the remaining pool. The pipeline reports the number of answers without a gold score in `summary.json`.

**Requirement (not checked by the package).** The pool must consist of independent draws. Sampling with temperature $>0$ and `k` samples per request satisfies this on vLLM and the OpenAI API. Greedy decoding does not. Each answer is judged once, and every subset reuses that judgement, exactly as a deployed system that judges each sampled answer once would.

## 5. Exact algorithms

**$T=0$.** Sort the pool by score in decreasing order. The answer at rank $i$ is the maximum of a random $k$-subset with probability $\omega_k(i)=\binom{K-i}{k-1}/\binom{K}{k}$. Tied answers receive the average of their ranks' $\omega$, which equals uniform tie-breaking. Ties are exact equalities of the selection scores. For product pooling at $T=0$ the weighted average score is formed exactly, so combinations that are equal in exact arithmetic tie. Then $U_k=\sum_i\omega_k(i)v_{(i)}$. Cost $O(K\log K)$ per question and $k$. For binary $v$ and selection by $v$ this reproduces the unbiased pass@k estimator of Chen et al. (2021).

**$0<T<\infty$.** Write $w_a=e^{(r_a-\max r)/T}\in(0,1]$ and $W_S=\sum_{a\in S}w_a$. Using $1/W=\int_{\mathbb R}e^{u-We^u}du$,

$$
\sum_{|S|=k}\frac{\sum_{a\in S}w_av_a}{W_S}=\int_{\mathbb R}e^{u}F_k(u)du,\qquad
F_k(u)=\sum_{|S|=k}\Big(\sum_{a\in S}w_av_a\Big)\prod_{b\in S}e^{-e^{u}w_b}.
$$

$F_k$ is a coefficient of a generating polynomial. A recursion over answers computes it with non-negative terms only, normalised by $\binom{n}{j}$ so that no number overflows. The integral uses the trapezoidal rule in $u$ with step $h=1/3$. For this integrand, which is analytic in the strip $|\mathrm{Im}u|<\pi/2$, the error decays like $e^{-\pi^2/h}$. Tails are truncated where the neglected mass is below $e^{-30}$. For each question there are K answers. Each has a logit z = score / T (judge score divided by the selection temperature). Questions whose logit range exceeds 200 are split into bands wherever two neighbouring logits differ by more than $40+\log K$. A subset's selection is then decided by its highest band (lower bands carry less than $e^{-40}$ of the weight), so $U_k$ is the sum over bands of $\binom{n_B}{i}\binom{n_{\text{below}}}{k-i}/\binom{K}{k}$ times the band's own $U_i$. A band is solved on the shared grid when its range is at most 200, otherwise with the same identity conditioned on the highest-scoring member of $S$, which keeps every weight in $(0,1]$. If the logits overflow at an extremely small $T$, the $T\to0$ limit (the $T=0$ rule) is used. The test suite checks both paths against brute-force enumeration over all subsets; agreement is better than $10^{-9}$, typically $10^{-12}$.

**$T=\infty$.** $U_k$ is the pool mean for every $k$.

## 6. Tuning without optimism

Picking the minimum of a noisy curve on the same questions biases the reported error downwards. `tune(..., holdout=f)` splits off a fraction $f$ of the questions, tunes on the rest, and re-evaluates the chosen configuration on the held-out questions. The *one-SE rule* (`one_se`) reports the smallest $k$ whose error lies within one standard error of the minimum, the cheapest configuration that the data cannot distinguish from the best.

## References

* W. Hoeffding. A class of statistics with asymptotically normal distribution. *Ann. Math. Statist.* 19 (1948).
* M. Chen et al. Evaluating large language models trained on code. arXiv:2107.03374 (2021).
