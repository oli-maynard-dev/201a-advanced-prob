import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import hypergeom

#Q5 code
#First P(Data | N) with variable N

#values
R = 20
n = 30
r = 7

N_min = R + n - 7
N_max = 500 #for practicality, we limit the upper bound, it can be infinite 
N_range = np.arange(N_min, N_max + 1, 5)

likelihood = hypergeom.pmf(r, N_range, R, n)
posterior = likelihood / np.sum(likelihood)

N_map = N_range[np.argmax(posterior)]
print(f"Estimate of N for the maximum posterior probability: {N_map}")

#plotting
plt.figure(figsize=(8,4))
plt.plot(N_range, posterior, lw=1)
plt.title("Posterior distribution of N (Capture-Recapture)")
plt.xlabel("Population size N")
plt.ylabel("Posterior Probability")
plt.xlim(N_min, 500) 
plt.show()
plt.savefig("posterior_plot.png", dpi=300, bbox_inches="tight")

#I want a more specific answer so I am refining my intervak

N_new_min = N_min
N_new_max = 120
N_new_range = np.arange(N_new_min, N_new_max + 1, 1)
likelihood_new = hypergeom.pmf(r, N_new_range, R, n)
posterior_new = likelihood_new / np.sum(likelihood_new)
N_map_new = N_new_range[np.argmax(posterior_new)]
print(f"Refined estimate of N for the maximum posterior probability: {N_map_new}")

