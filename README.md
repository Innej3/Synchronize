# Anticipating synchronization
 
Can a machine trained only on data from *before* a synchronization transition predict where the transition happens, when all it sees is the network's average signal? This project reproduces a published reservoir-computing result, tests it on a 50-node chaotic network observed through its mean field, and traces the failures to a physical cause.
 
**Short answer.** The method reproduces on two coupled maps, but 10 to 17% of random reservoirs fail past the transition. On a 50-node Rössler network observed through its mean field, a parameter-aware reservoir does not reliably anticipate complete synchronization. The main reason is physical. Below the threshold the network flickers in and out of synchrony (on-off intermittency), so two runs at the same coupling can behave very differently, and ε controls the state only loosely. The mean field still reads each run's hidden state well (per-run correlation up to 0.98), so the information is there. Predictions depend strongly on which training trajectories happen to be drawn. Training on several runs per coupling helped with one set of training seeds and hurt with another, so it does not yet count as a fix.
 
---
 
## Repository
 
| file | contents |
|---|---|
| `ESN_Synchronization_Logistic.ipynb` | reproduction on two coupled logistic maps, reliability across reservoirs, escape mechanism |
| `ESN_rossler.ipynb` | Rössler network, master stability function, mean-field reservoir, intermittency analysis, runs-per-coupling tests |
 
## Background
 
Fan, Kong, Lai and Wang (2021), *Anticipating synchronization with machine learning*, Phys. Rev. Research 3, 023237 ([arXiv:2103.13358](https://arxiv.org/abs/2103.13358)), feed a reservoir computer the control parameter ε as an extra input. They train it on a few desynchronized states and sweep ε in closed loop to predict the onset of synchronization. Their systems are small (two coupled maps or oscillators, a 4-node star), the reservoir sees every node's full state, and each figure shows a single reservoir. Their discussion names large systems as an open problem.
 
This project asks two questions:
 
1. How reliable is the method across random reservoirs?
2. Does it work on a larger network when only an aggregate signal is observed, as with EEG?
## 1. Reproduction: two coupled logistic maps
 
**Setup.** $x_1' = F(x_1) + \epsilon\,[F(x_2) - F(x_1)]$, and symmetrically for $x_2$, with $F(x) = 4x(1-x)$. Complete synchronization begins at $\epsilon_1 \approx 0.25$. Reservoir: 100 neurons, spectral radius $10^{-5}$, ridge $\lambda = 10^{-5}$, half the neurons squared so the readout can build even functions. Trained on ε = 0.20, 0.22, 0.24.
 
**Result.** A single reservoir reproduces Fan et al.'s Fig. 2(a). The predicted synchronization error falls to about 0 at ε ≈ 0.25 (RC 0.0033, true 0.0010).
 
**Reliability across reservoirs.** Over 30 to 50 random reservoirs, each one either works (error about 0.002) or fails completely (outputs down to −20). The failure rate grows with distance past the training range:
 
| ε | 0.25 | 0.255 | 0.26 | 0.27 |
|---|---|---|---|---|
| reservoirs that fail | 0% | ~3% | 6–10% | 10–17% |
 
**Mechanism.** At r = 4 the logistic map sends [0, 1] onto itself with no margin: F(0.5) = 1, and anything above 1 maps below 0, after which the orbit runs to −∞. Before synchronization the coupled map averages two values and rarely reaches the edges, so the training data seldom constrains the learned map there. After synchronization each map is the plain F, whose orbit spends much of its time near 0 and 1. A reservoir whose learned peak is 1.0003 instead of 1 escapes. Failing reservoirs stay synchronized while they escape (largest $|x_1 - x_2|$ before escape: 0.009 to 0.056).
 
**Accuracy versus reliability.** Training further from the transition (ε = 0.18 to 0.22) gave 0 failures in 50, because the learned peak sat about 0.3% below 1 (median 0.9974). Sparse data at the edges created that safety margin. Training closer (0.20 to 0.24) fitted the peak almost exactly (median 0.9995) and failed in 5 of 50 reservoirs. Other settings, at ε = 0.27:
 
| change | failure rate | cost |
|---|---|---|
| baseline (λ = 1e-5, 100 neurons) | 10% | none |
| weaker ridge, λ = 1e-7 | 26% | none |
| stronger ridge, λ = 1e-3 | 0% | error floor about 10× higher |
| 300 neurons | 4% | none; more accurate |
| clip outputs to the training range | 0% | assumes the system lives in a box |
 
*Note: the ridge, neuron-count and peak-margin runs above are not yet saved in the notebook.*
 
## 2. The network: 50 Rössler oscillators
 
**System.** Identical Rössler oscillators (a = b = 0.2, c = 5.7), coupled diffusively through x on a Watts–Strogatz graph (M = 50, k = 6, p = 0.15). RK4 integration, dt = 0.02, with a transient of 200 to 300 time units discarded.
 
$$
\begin{aligned}
\dot x_i &= -y_i - z_i - \epsilon \textstyle\sum_j L_{ij} x_j \\
\dot y_i &= x_i + a\,y_i \\
\dot z_i &= b + z_i (x_i - c)
\end{aligned}
$$
 
**Master stability function.** The largest Lyapunov exponent of the variational equation with coupling matrix diag(1, 0, 0) is negative for roughly 0.155 < σ < 4.31, computed with RK4 for both the trajectory and the tangent vector. The Laplacian eigenvalues are λ₂ = 0.819 and λ_N = 10.826, so complete synchronization is stable for **0.189 < ε < 0.398**.
 
*An earlier version integrated the tangent vector with forward Euler and got 0.143 < σ < 4.440, or 0.175 < ε < 0.410. The notebook's `msf()` still uses Euler and should be updated.*
 
**Simulation (10 runs per ε).**
 
- Phase synchronization comes early: the Kuramoto order parameter R rises from 0.14 at ε = 0 to 0.98 by ε = 0.04.
- Complete synchronization matches the MSF window. The synchronization error falls to 0.039 at ε = 0.22 and reaches 0 by 0.32. It comes back at 0.40 (0.054) and 0.42 (0.506), consistent with the upper bound of 0.398.
- At ε ≥ 0.44 trajectories leave the Rössler basin and diverge.
- With a 1% frequency mismatch, the error levels off at 0.10 to 0.15 instead of reaching 0.
## 3. Predicting from the mean field
 
**Observation.** The reservoir sees only the mean field of the 50 oscillators: 3 numbers instead of 150. Complete synchronization is detected through the standard deviation of the mean-field z. Under complete synchrony the oscillators spike together, so the average reproduces a full spike. Note that this signal is small: it rises from about 2.3 below the threshold to about 2.8 above it.
 
**Reservoir.** 600 neurons, spectral radius 0.9, leak 0.5, density 0.05, input scale 0.3, parameter-channel scale 0.2, ε scaled as 5ε + bias, ridge 1e-4, training-input noise 0.02. Trained on ε = 0.10, 0.12, 0.14, 0.16, then run in closed loop for 3000 steps after a 300-step warm-up on the true mean field at the test ε. Each prediction is labelled blowup, collapse (z std < 0.3) or runaway (above 1.5 × the truth).
 
**Findings, in the order they were tested.**
 
1. *Apparent success was luck.* With 20 reservoirs, two disjoint halves of 10 disagreed: medians of 2.75 and 2.45 at ε = 0.20 (truth 2.77). Individual predictions at 0.20 ranged from 0.76 to 6.39.
2. *Bigger reservoirs made it worse.* No size from 600 to 3000 neurons captured the rise at ε = 0.18 (medians 2.34 to 2.43, truth 2.68). The fraction of sensible predictions at ε = 0.30 fell from 0.55 to 0.20 as size grew.
3. *A hand-tuned setting looked good but failed a fair test.* A bias of −0.25 had been chosen by looking at the test curve, and it appeared to work. With fresh simulations, a fixed bias rule and three training windows (0.06–0.10, 0.08–0.12, 0.10–0.14), no window anticipated the level the signal holds after the transition.
## 4. Why: on-off intermittency below the threshold
 
The synchronization error over time at ε = 0.16 shows the network switching between long nearly-synchronized stretches and bursts of desynchrony. The one training run used at ε = 0.16 spent only 7% of its time with error below 0.5, against an ensemble average of 51%. Fraction of time with error below 1.0, over 20 runs per ε:
 
| ε | 0.04 | 0.08 | 0.10 | 0.11 | 0.12 | 0.13 | 0.14 | 0.16 | 0.17 |
|---|---|---|---|---|---|---|---|---|---|
| time near sync | 0.00 | 0.05 | 0.11 | 0.18 | 0.24 | 0.31 | 0.39 | 0.59 | 0.68 |
 
Intermittency grows steadily from ε ≈ 0.08, well below the MSF threshold. Runs at the same ε differ greatly (standard deviations of 0.2 to 0.4), so ε controls the network's state only loosely.
 
**The mean field reads each run's state.** The table below gives the correlation, at fixed ε across 20 runs, between each run's near-sync time and a statistic computed from the mean field alone:
 
| ε | 0.08 | 0.10 | 0.11 | 0.12 | 0.13 | 0.14 | 0.16 | 0.17 |
|---|---|---|---|---|---|---|---|---|
| std of mean-field z | 0.85 | 0.87 | 0.95 | 0.96 | 0.98 | 0.97 | 0.97 | 0.90 |
| fraction of z spikes above 12 | 0.83 | 0.81 | 0.90 | 0.94 | 0.96 | 0.94 | 0.90 | 0.93 |
| std of mean-field x | −0.64 | −0.83 | −0.90 | −0.90 | −0.94 | −0.92 | −0.90 | −0.61 |
 
Averaged over runs, the z standard deviation looked flat across 0.10 to 0.16 (2.33, 2.24, 2.41, 2.31), because the average mixes strongly and weakly intermittent runs. Per run, the signal is strong. The tall-spike count does no better than the plain standard deviation, so the claim is that the mean field carries the state, not that any single statistic is special.
 
## 5. Several runs per coupling: depends on the training draw
 
If the failure comes from the loose link between ε and the state, a reservoir trained on one run per ε mostly learns which random run it happened to see. Training on several runs per ε should average that out. This was tested with the same training window (0.10 to 0.16), a fixed bias rule (bias = −5 × mean training ε), fresh test simulations and 20 reservoirs, repeated for two independent sets of training seeds. Each entry is the median predicted std of mean-field z:
 
| ε | 0.14 | 0.16 | 0.18 | 0.20 | 0.22 |
|---|---|---|---|---|---|
| truth | 2.59 | 2.72 | 2.85 | 2.78 | 2.89 |
| set A, 1 run per ε | 2.06 | 2.94 | 3.25 | 2.94 | 1.10 |
| set A, 3 runs per ε | 2.40 | 2.54 | 2.69 | 2.97 | 2.38 |
| set A, 5 runs per ε | 2.36 | 2.50 | 2.65 | 2.75 | 2.27 |
| set B, 1 run per ε | 2.60 | 2.95 | 3.00 | 2.92 | 2.96 |
| set B, 3 runs per ε | 2.45 | 2.94 | 3.16 | 3.28 | 3.30 |
| set B, 5 runs per ε | 2.38 | 2.55 | 2.54 | 2.38 | 2.11 |
 
With set A, more runs per ε looked like a fix: one run was wrong even at the training value 0.14 and collapsed by 0.22, while three runs gave a smooth rise whose halves agreed through 0.18. Set B reverses this. A single run per ε gave the best curve, three runs overshot steadily, and five runs drooped and fell away by 0.20. In every row the two halves of the reservoir ensemble agree, so the variation comes from the training trajectories, not from the random reservoirs.
 
So with 3 to 5 runs per ε, the training draw still dominates. The variance in the result now comes from the data more than from the reservoir.
 
## Conclusions
 
1. Fan et al.'s logistic-map result reproduces, but 10 to 17% of random reservoirs blow up past the transition because the synchronized map has no margin at its edges. A single reservoir is not evidence.
2. On a 50-node Rössler network observed through its mean field, a parameter-aware reservoir does not reliably anticipate complete synchronization. Apparent successes came from luck, tuning, or a favourable training draw.
3. Below the stability threshold the network shows on-off intermittency, growing from ε ≈ 0.08, with large variation from run to run.
4. Simple mean-field statistics track each run's hidden near-sync time (|r| = 0.81 to 0.98). The information is in the aggregate signal. What fails is learning a clean dependence on ε from a few intermittent runs.
5. Training on 3 to 5 runs per coupling does not reliably fix this: it helped for one set of training seeds and hurt for another.
