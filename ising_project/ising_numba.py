import numpy as np
import numba as nb

def initialize_grid(N):
    if N <= 0:
        raise ValueError('N musi być dodatnie.')
    return np.random.choice(np.array([-1, 1]), (N, N))
    

@nb.njit
def sum_neighbours(grid, i, j):
    N = grid.shape[0]
    suma = 0
    for di, dj in ((0, 1), (1, 0), (1, 1), (-1, 0), (0, -1), (-1, -1), (-1, 1), (1, -1)):
        ni = (i + di) % N
        nj = (j + dj) % N
        suma += grid[ni, nj]
    return suma


@nb.njit
def delta_E(grid, i, j, J=1.0, B=1.0):
    s = grid[i, j]
    sum_nn = sum_neighbours(grid, i, j)
    dE = 2 * s * (J * sum_nn + B)
    return dE


@nb.njit
def metropolis(grid, beta, J=1.0, B=1.0):
    N = grid.shape[0]
    i = np.random.randint(0, N)
    j = np.random.randint(0, N)
    dE = delta_E(grid, i, j, J, B)

    if dE < 0:
        grid[i, j] *= -1
    else:
        p = np.exp(-beta * dE)
        if np.random.rand() < p:
            grid[i, j] *= -1


@nb.njit
def macrostep(grid, beta, J=1.0, B=1.0):
    N = grid.shape[0]
    for _ in range(N * N):
        metropolis(grid, beta, J, B)


@nb.njit
def total_energy(grid, J=1.0, B=1.0):
    N = grid.shape[0]
    E_J = 0.0
    E_B = 0.0

    for i in range(N):
        for j in range(N):
            s = grid[i, j]
            sum_nn = sum_neighbours(grid, i, j)
            E_J += -J * s * sum_nn
            E_B += -B * s

    E_c = E_J / 2 + E_B
    return E_c


def magnetization(grid):
    return np.sum(grid) / (grid.shape[0] * grid.shape[1])


def validate_parameters(N, M, beta):
    if N <= 0:
        raise ValueError('N musi być dodatnie.')
    if M <= 0:
        raise ValueError('M musi być dodatnie.')
    if beta < 0:
        raise ValueError('beta nie może być ujemna.')
    

def simulate(N=100, M=500, beta=0.4, J=1.0, B=0.0):
    validate_parameters(N, M, beta)

    grid = initialize_grid(N)
    magnetizations = []
    energies = []
    states = []

    for _ in range(M):
        macrostep(grid, beta, J, B)
        magnetizations.append(magnetization(grid))
        energies.append(total_energy(grid, J, B))
        states.append(grid.copy())

    return np.array(magnetizations), np.array(energies), states
