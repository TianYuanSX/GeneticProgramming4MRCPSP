"""
A template for GP algorithms.
"""

from abc import ABC, abstractmethod
from deap import creator

class AbstractAlgorithm(ABC):
    """
    A template for GP algorithms.
    """
    @abstractmethod
    def __init__(self, problem, **kwargs):
        """
        Initializes the algorithm.

        Parameters:
            problem (Problem): The problem to be solved.
            **kwargs: Additional arguments.
        """
        pass

    @abstractmethod
    def solve(self, **kwargs):
        """
        Runs the algorithm.

        Parameters:
            **kwargs: Additional arguments.

        Returns:
            Solution: The best solution found.
        """
        pass

    def write_result(self, log, elapsed, filepath):
        import json
        import datetime
        import os

        config: dict = {
            "simulator": str(self.parameters.simulator.type),
            "pop_size": self.parameters.gp.population_size,
            "gen": self.parameters.gp.n_generations,
            "selection": ".".join(
                [self.toolbox.select.func.__module__, self.toolbox.select.func.__name__]
            ),
            "cx_operator": ".".join(
                [self.toolbox.mate.func.__module__, self.toolbox.mate.func.__name__]
            ),
            "mut_operator": ".".join(
                [
                    self.toolbox.mutate.func.__module__,
                    self.toolbox.mutate.func.__name__,
                ]
            ),
            "cx_rate": self.parameters.gp.crossover_rate,
            "mut_rate": self.parameters.gp.mutation_rate,
            "tournament_size": self.parameters.gp.tournament_size,
            "tree_type": creator.Individual.reduce_args[1].__name__,
            "pset": list(self.pset.mapping.keys()),
        }

        content: dict = {
            "configuration": config,
            "datetime": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed": elapsed,
            "population": log.chapters["population_archive"],
            "fitness": log.chapters["fitness"],
            "generation_best": log.chapters["generation_best"],
        }
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        json.dump(content, open(filepath, "w"))