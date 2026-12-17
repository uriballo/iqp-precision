# Observable refresh at C/4

From the repository root, run `uv run --locked python -m analysis.refresh`. The script reloads the three
final parameter vectors at steps 14000, 15000 and 16000, computes squared MMD by enumeration against the
training sample and the population, and checks scores.csv. It averages each fit's three scores before
calculating the percentage change relative to redrawing every step and the median across five paired seeds.

Use the Fig. 5b command in the root README with mode Ck0.25, dataset ising or teacher, seeds 0–4 and
REFRESH set to 1, 4, 16, 64 or 16000. The last choice keeps the first set throughout. Files without a
refresh suffix are the every-step baselines from Fig. 5b. Both datasets use 16 qubits, a complete 2-local
student, Gaussian mean weight 4, S = N = 5000 and cosine decay from 0.01. Ising uses R = 11 and teacher
R = 51. A candidate set is drawn at every step to pair the random streams, then used only on refresh steps.
All arms draw fresh reference samples and use targets computed from the same training data.
