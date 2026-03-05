#Project Scenario/Background:
# I have been tasked with marking 1000 MECHENG 235 Project Reports and determining what the best one is as best I can, 
# and give only that paper a passing grade.
# Rules:
    # I mark reports one at a time:
    # I then either pass it or fail it immediately. If I fail it I cannot look at it again.
    # Goal is to, again, maximise probability of choosing highest scoring paper
    # After what number test should I start actively selecting for a reports with mark better than the ones prior to it?

# Variables:
    # n: Total number of reports
    # k: Position to stop observing after 
    # X_1, X_2, ..., X_n: Report ranking
    # P(k): Probability of selecting best report
    # k*: Optimal Stopping position


# Theoretical Optimal Stopping Ratio (k*):


import numpy as np
import matplotlib.pyplot as plt

# Parameters
n = 250    # Number of reports
trials = 5000   # Simulation Runs

def simulate_strategy(n, k, trials):

    successRate = 0

    for _ in range(trials):

        # generate a random ranking of reports 
        reports = np.random.permutation(n)

        # best observed during observation phase 
        best_seen = np.max(reports[:k])

        chosen = None 

        # Selection Phase
        for r in reports[k:]:
            if r > best_seen:
                chosen = r
                break

        # if none selected, choose last report 
        if chosen is None:
            chosen = reports[-1]

        # check if we selected best report
        if chosen == np.max(reports):
            successRate += 1

    return successRate / trials

# test all k values
k_values = np.arange(1, n)
probabilities = []

for k in k_values:
    prob = simulate_strategy(n, k, trials)
    probabilities.append(prob)


# find optimal k*
optimal_index = np.argmax(probabilities)
k_star = k_values[optimal_index]


print("Optimal stopping point k* =", k_star)
print("Optimal ratio =", k_star / n)


# plot results
plt.plot(k_values/n, probabilities)
plt.xlabel("Observation Ratio (k / n)")
plt.ylabel("Probability of Selecting Best Report")
plt.title("Monte Carlo Simulation of Optimal Stopping Rule")
plt.show()


import math
print("Theoretical ratio ≈", 1/math.e)