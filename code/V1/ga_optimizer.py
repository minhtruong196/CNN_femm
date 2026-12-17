"""Conventional real-valued GA operators for the two NGNet tooth heads."""

from dataclasses import dataclass

import numpy as np


OUTER_CENTERS = (8, 4)
INNER_CENTERS = (6, 4)
OUTER_WEIGHTS = 32
DESIGN_VARIABLES = 56


@dataclass(frozen=True)
class GAConfig:
    population_size: int = 60
    generations: int = 40
    seed: int = 628
    crossover_rate: float = 0.9
    mutation_rate: float = 1 / DESIGN_VARIABLES
    mutation_sigma: float = 0.2
    tournament_size: int = 3
    elitism: int = 2
    torque_penalty: float = 2.0


def initial_population(config, rng):
    return rng.uniform(-1, 1, (config.population_size, DESIGN_VARIABLES)).tolist()


def fitness(torque, pf, baseline_torque, baseline_pf, penalty):
    torque_ratio = torque / baseline_torque
    return 0.5 * torque_ratio + 0.5 * pf / baseline_pf - penalty * max(0, 1 - torque_ratio)


def selection_score(row):
    return float('-inf') if row['fitness'] is None else row['fitness']


def next_population(ranked, config, rng):
    """Breed from evaluated candidates ranked by decreasing fitness."""
    parents = np.asarray([row['weights'] for row in ranked])
    children = parents[:config.elitism].tolist()

    def select():
        entrants = rng.choice(len(parents), config.tournament_size, replace=False)
        winner = max(entrants, key=lambda index: selection_score(ranked[index]))
        return parents[winner]

    while len(children) < config.population_size:
        first, second = select(), select()
        if rng.random() <= config.crossover_rate:
            spread = 0.5 * np.abs(first - second)
            low = np.minimum(first, second) - spread
            high = np.maximum(first, second) + spread
            pair = np.clip(rng.uniform(low, high, size=(2, DESIGN_VARIABLES)), -1, 1)
        else:
            pair = np.array([first, second])
        for child in pair:
            selected = rng.random(DESIGN_VARIABLES) < config.mutation_rate
            child[selected] += rng.normal(0, config.mutation_sigma, selected.sum())
            children.append(np.clip(child, -1, 1).tolist())
    # The checkpoint looks up successful results by the final weight vector.
    # Children carry only weights, so changed genes cannot inherit fitness.
    return children[:config.population_size]
