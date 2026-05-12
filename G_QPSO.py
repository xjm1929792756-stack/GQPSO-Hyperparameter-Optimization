import numpy as np
import matplotlib.pyplot as plt

def GQPSO(fun, D, nPop, lb, ub, maxit, maxeval):
    # QPSO parameters:
    w1 = 0.5
    w2 = 1.0

    c1 = 1.5
    c2 = 1.5

    # Initializing solution (nPop particles, D dimensions)
    x = np.random.uniform(lb, ub, (nPop, D))  # Particle positions

    # Evaluate initial population
    pbest = np.copy(x)
    f_x = np.apply_along_axis(fun, 1, x)  # Evaluate the objective function
    f_pbest = np.copy(f_x)

    # Find global best (gbest)
    g = np.argmin(f_pbest)
    gbest = pbest[g, :]
    f_gbest = f_pbest[g]

    histout = np.zeros((maxit+1, 2))  # To record history of function evaluations and fitness

    fval = nPop  # Function evaluations
    it = 0

    # Save the initial history
    histout[it, 0] = fval
    histout[it, 1] = f_gbest

    # Main loop
    while it < maxit and fval < maxeval:
        alpha = (w2 - w1) * (maxit - it) / maxit + w1
        mbest = np.mean(pbest, axis=0)  # Mean of all pbest

        for i in range(nPop):
            # Gaussian random behavior (fi and u)
            fi = np.abs(np.random.randn(D))  # Gaussian QPSO (Coelho, 2010)
            u = np.abs(np.random.randn(D))  # Gaussian random variable

            # Update particle position direction
            p = (c1 * fi * pbest[i, :] + c2 * (1 - fi) * gbest) / (c1 + c2)

            b = alpha * np.abs(x[i, :] - mbest)
            v = np.log(1. / u)

            # Quantum position update
            if np.random.rand() < 0.5:
                x[i, :] = p + b * v
            else:
                x[i, :] = p - b * v

            # Keep particle within bounds
            x[i, :] = np.maximum(x[i, :], lb)
            x[i, :] = np.minimum(x[i, :], ub)

            # Evaluate objective function at the new position
            f_x[i] = fun(x[i, :])
            fval += 1

            # Update personal best if new position is better
            if f_x[i] < f_pbest[i]:
                pbest[i, :] = x[i, :]
                f_pbest[i] = f_x[i]

            # Update global best if new personal best is better
            if f_pbest[i] < f_gbest:
                gbest = pbest[i, :]
                f_gbest = f_pbest[i]

        it += 1
        # print(it)
        histout[it, 0] = fval
        histout[it, 1] = f_gbest

    # Final best solution and function value
    xmin = gbest
    fmin = f_gbest

    # Remove extra rows from histout if iterations stop early
    histout = histout[:it+1, :]

    # Plot the convergence graph
    plt.semilogy(histout[:, 0], histout[:, 1])
    plt.title('Gaussian Q-PSO Convergence')
    plt.xlabel('Function evaluations')
    plt.ylabel('Fitness')
    plt.grid(True)
    plt.show()

    return xmin, fmin, histout
