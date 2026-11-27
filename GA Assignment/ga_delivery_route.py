"""Genetic Algorithm for delivery route optimisation (AI assignment).

A delivery van starts at depot A, visits B-G exactly once and returns to A.
The GA searches for the visiting order with the shortest total distance.

Run from any folder:

    python ga_delivery_route.py
"""
import itertools
import random

# Distance matrix in kilometres (symmetric). Row = from, column = to.
LOCATIONS = ["A", "B", "C", "D", "E", "F", "G"]
DISTANCE_ROWS = {
    "A": [0, 4, 8, 6, 7, 9, 5],
    "B": [4, 0, 5, 7, 3, 8, 6],
    "C": [8, 5, 0, 4, 6, 3, 7],
    "D": [6, 7, 4, 0, 5, 6, 8],
    "E": [7, 3, 6, 5, 0, 4, 6],
    "F": [9, 8, 3, 6, 4, 0, 5],
    "G": [5, 6, 7, 8, 6, 5, 0],
}
DIST = {a: dict(zip(LOCATIONS, DISTANCE_ROWS[a])) for a in LOCATIONS}
for a in LOCATIONS:
    for b in LOCATIONS:
        assert DIST[a][b] == DIST[b][a], f"matrix not symmetric at {a}-{b}"

DEPOT = "A"
DELIVERIES = [loc for loc in LOCATIONS if loc != DEPOT]  # B..G, each must appear once

# GA settings
SEED = 42              # fixed seed so the run can be reproduced
POP_SIZE = 60
GENERATIONS = 100      # the brief asks for at least 50
TOURNAMENT_SIZE = 3
MUTATION_RATE = 0.2
ELITE_COUNT = 2


def route_distance(order):
    """Total km for depot -> deliveries in 'order' -> depot."""
    route = [DEPOT] + list(order) + [DEPOT]
    return sum(DIST[a][b] for a, b in zip(route, route[1:]))


def random_route(rng):
    """A valid chromosome: a shuffled permutation of B..G."""
    order = DELIVERIES[:]
    rng.shuffle(order)
    return order


def tournament_select(population, rng):
    """Pick TOURNAMENT_SIZE random routes and return the shortest one."""
    contenders = rng.sample(population, TOURNAMENT_SIZE)
    return min(contenders, key=route_distance)


def order_crossover(parent_a, parent_b, rng):
    """Order crossover (OX): keep a slice of parent A, fill the rest in parent B's order.

    The child is always a valid permutation, so no location is repeated or missing.
    """
    n = len(parent_a)
    start, end = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[start:end + 1] = parent_a[start:end + 1]
    kept = set(parent_a[start:end + 1])
    fill = [gene for gene in parent_b if gene not in kept]
    positions = [i for i in range(n) if child[i] is None]
    for i, gene in zip(positions, fill):
        child[i] = gene
    return child


def swap_mutation(order, rng):
    """With probability MUTATION_RATE, swap two delivery stops."""
    child = order[:]
    if rng.random() < MUTATION_RATE:
        i, j = rng.sample(range(len(child)), 2)
        child[i], child[j] = child[j], child[i]
    return child


def run_ga(seed=SEED):
    """Evolve routes and return the best route found and its history."""
    rng = random.Random(seed)
    population = [random_route(rng) for _ in range(POP_SIZE)]
    history = []

    for generation in range(1, GENERATIONS + 1):
        population.sort(key=route_distance)           # best first
        history.append(route_distance(population[0]))

        # Elitism: the best routes survive unchanged.
        next_population = population[:ELITE_COUNT]

        # Fill the rest with children of tournament-selected parents.
        while len(next_population) < POP_SIZE:
            parent_a = tournament_select(population, rng)
            parent_b = tournament_select(population, rng)
            child = order_crossover(parent_a, parent_b, rng)
            next_population.append(swap_mutation(child, rng))

        population = next_population

    best = min(population, key=route_distance)
    return best, history


def exhaustive_check():
    """Brute-force all 720 routes to confirm the GA result (only feasible for 6 stops)."""
    return min(itertools.permutations(DELIVERIES), key=route_distance)


if __name__ == "__main__":
    best_order, history = run_ga()
    best_route = [DEPOT] + best_order + [DEPOT]

    print(f"Seed: {SEED} | population: {POP_SIZE} | generations: {GENERATIONS}")
    for gen in (1, 10, 25, 50, 75, 100):
        print(f"  generation {gen:3d}: best distance {history[gen - 1]:.1f} km")

    print("\nBest route:", " -> ".join(best_route))
    print(f"Total distance: {route_distance(best_order):.1f} km")

    optimum = exhaustive_check()
    print(f"\nCheck (exhaustive search of 720 routes): "
          f"{' -> '.join([DEPOT] + list(optimum) + [DEPOT])} = {route_distance(optimum):.1f} km")
