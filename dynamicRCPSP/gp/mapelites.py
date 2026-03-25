from typing import List
import random
from functools import partial
from dynamicRCPSP.problem.scenario_manager import BatchProvider
from deap import tools
from deap.gp import PrimitiveSet
import warnings
import pandas as pd


class Grid:
    def __init__(self, max_items_per_bin: int = 1, generation_penalty: float = 1.01):
        self.active_grid: dict = {}
        self.archive_grid: dict = {}
        self.reject_grid: dict = {}
        self._generation_penalty: float = generation_penalty
        self._max_generation_added_since_last_improvement: int = 0
        self.max_items_per_bin = max_items_per_bin
        self._global_solution_index = 0

    def index_grid(self, GPIndividual) -> tuple:
        binary_tuple = tuple(tuple(d.tolist()) for d in GPIndividual.decision_vector)
        return tuple(int("".join(map(str, b)), 2) for b in binary_tuple)

    @property
    def number_of_cells(self) -> int:
        return len(self.active_grid)

    @property
    def number_of_solutions_in_active_grid(self) -> int:
        return sum(len(cell_inds) for cell_inds in self.active_grid.values())

    @property
    def number_of_solutions_in_archive_grid(self) -> int:
        return sum(len(cell_inds) for cell_inds in self.archive_grid.values())

    @property
    def grid_history(self) -> pd.DataFrame:
        records = []

        for cell, inds in self.active_grid.items():
            for ind in inds:
                records.append(
                    {
                        "cell": cell,
                        "fitness": ind.fitness.values[0],
                        "evaluated_gen": ind.evaluated_gen,
                        "removed_gen": getattr(ind, "removed_gen", None),
                        "global_solution_index": ind.global_solution_index,
                        "status": "active",
                    }
                )
        for cell, inds in self.archive_grid.items():
            for ind in inds:
                records.append(
                    {
                        "cell": cell,
                        "fitness": ind.fitness.values[0],
                        "evaluated_gen": ind.evaluated_gen,
                        "removed_gen": getattr(ind, "removed_gen", None),
                        "global_solution_index": ind.global_solution_index,
                        "status": "archived",
                    }
                )

        for cell, inds in self.reject_grid.items():
            for ind in inds:
                records.append(
                    {
                        "cell": cell,
                        "fitness": ind.fitness.values[0],
                        "evaluated_gen": ind.evaluated_gen,
                        "removed_gen": getattr(ind, "removed_gen", None),
                        "global_solution_index": ind.global_solution_index,
                        "status": "rejected",
                    }
                )

        return pd.DataFrame(records)

    def best_solution(
        self,
        fitness_normalized: bool = False,
        generation_filter: int = None,
        include_archive: bool = False,
    ):
        best_ind = None
        best_fitness = float("inf")
        grids_to_check = [self.active_grid]
        if include_archive:
            grids_to_check.append(self.archive_grid)
        for grid in grids_to_check:
            for cell_inds in grid.values():
                for ind in cell_inds:
                    if (
                        generation_filter is not None
                        and ind.evaluated_gen != generation_filter
                    ):
                        continue
                    fit_value = ind.fitness.values[0]
                    if fitness_normalized:
                        cur_max_gen = self._max_generation_added_since_last_improvement
                        fit_value *= self._generation_penalty ** (
                            cur_max_gen - ind.evaluated_gen
                        )
                    if fit_value < best_fitness:
                        best_fitness = fit_value
                        best_ind = ind
        return best_ind

    def get_all_active_solutions(self):
        all_individuals = []
        for cell_inds in self.active_grid.values():
            all_individuals.extend(cell_inds)
        return all_individuals

    def get_archive_solutions(self, cell: tuple):
        all_individuals = []
        if cell in self.archive_grid:
            all_individuals.extend(self.archive_grid[cell])
        return all_individuals

    def get_all_solutions(self, cell: tuple):
        all_individuals = []
        if cell in self.active_grid:
            all_individuals.extend(self.active_grid[cell])
        if cell in self.archive_grid:
            all_individuals.extend(self.archive_grid[cell])
        return all_individuals

    def add_individuals(self, individuals) -> List[bool]:
        # Find the cells for each solution
        return [self.add_single_individual(ind) for ind in individuals]

    def add_single_individual(self, ind) -> bool:
        success: bool = False
        cell_index = self.index_grid(ind)
        # TODO: Use decorator to add curiosity score
        ind.curiosity_score = 1.0
        ind.global_solution_index = self._global_solution_index
        self._global_solution_index += 1
        # Check if cell is occupied
        if cell_index in self.active_grid:
            # Add solution to the cell
            self.active_grid[cell_index].append(ind)
            if len(self.active_grid[cell_index]) > self.max_items_per_bin:
                # if exceeds max items, find the worst solution and move it to archive
                existing_solutions = self.active_grid[cell_index]
                cur_max_gen = max(
                    self._max_generation_added_since_last_improvement, ind.evaluated_gen
                )
                ## Compute penalised fitnesses
                penalised_fitnesses = [
                    (self._generation_penalty ** (cur_max_gen - s.evaluated_gen))
                    * s.fitness.values[0]
                    for s in existing_solutions
                ]
                ## Find worst solution
                worst_index = penalised_fitnesses.index(max(penalised_fitnesses))
                worst_solution = existing_solutions.pop(worst_index)
                worst_solution.removed_gen = cur_max_gen
                ## If the worst solution is the new one, we reject it
                if (
                    str(worst_solution) == str(ind)
                    and worst_solution.fitness.values == ind.fitness.values
                    and worst_solution.evaluated_gen == ind.evaluated_gen
                ):  # chech whether exactly the same (str, fitness, gen)
                    ### Reject the new solution because it is the worst
                    if cell_index not in self.reject_grid:
                        self.reject_grid[cell_index] = []
                    ind.removed_gen = ind.evaluated_gen
                    self.reject_grid[cell_index].append(ind)
                else:
                    ### Accept the new solution and archive the worst
                    if cell_index not in self.archive_grid:
                        self.archive_grid[cell_index] = []
                    self.archive_grid[cell_index].append(worst_solution)
                    success = True
                    self._max_generation_added_since_last_improvement = max(
                        ind.evaluated_gen,
                        self._max_generation_added_since_last_improvement,
                    )
        else:
            # Add new solution to this cell
            self.active_grid[cell_index] = [ind]
            success = True
            self._max_generation_added_since_last_improvement = max(
                ind.evaluated_gen, self._max_generation_added_since_last_improvement
            )
        return success

    def to_dict(self) -> dict:
        """Export grid to dictionary.

        Returns:
            Dictionary representation of the grid.
        """

        def sol2str(ind):
            return {
                "tree": str(ind),
                "fitness": ind.fitness.values[0],
                "evaluated_gen": ind.evaluated_gen,
                "removed_gen": getattr(ind, "removed_gen", None),
                "global_solution_index": ind.global_solution_index,
            }

        data = {
            "active_grid": {
                str(k): [sol2str(ind) for ind in v] for k, v in self.active_grid.items()
            },
            "archive_grid": {
                str(k): [sol2str(ind) for ind in v]
                for k, v in self.archive_grid.items()
            },
            "reject_grid": {
                str(k): [sol2str(ind) for ind in v] for k, v in self.reject_grid.items()
            },
            "generation_penalty": self._generation_penalty,
            "max_items_per_bin": self.max_items_per_bin,
        }
        return data

    def to_json(self, filepath: str = None) -> str:
        """Export grid to JSON file or string.

        Args:
            filepath: Optional file path. If None, returns JSON string.
            indent: JSON indentation level.

        Returns:
            JSON string if filepath is None, otherwise None.
        """
        import json
        import os

        data = self.to_dict()

        if filepath is None:
            return json.dumps(data, indent=indent)
        else:
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            with open(filepath, "w") as f:
                json.dump(data, f)
            return None

    @classmethod
    def from_json(
        cls, source: str, is_filepath: bool = True, pset: "PrimitiveSet" = None
    ) -> "Grid":
        """Load grid from JSON file or string.

        Args:
            source: File path or JSON string.
            is_filepath: True if source is a file path, False if JSON string.

        Returns:
            Grid instance.
        """
        import json

        if is_filepath:
            with open(source, "r") as f:
                data = json.load(f)
        else:
            data = json.loads(source)

        grid = cls.create_grid_from_dictionary(data, pset)

        return grid

    @classmethod
    def create_grid_from_dictionary(cls, data, pset=None) -> "Grid":
        max_items_per_bin = data.get("max_items_per_bin", None)
        generation_penalty = data.get("generation_penalty", None)
        grid = cls(
            max_items_per_bin=max_items_per_bin, generation_penalty=generation_penalty
        )
        if pset is None:
            warnings.warn(
                "pset is None, individuals will be created as fake individuals with only 'tree' attribute."
            )
            # construct a fake individual constructor
            GPIndividualConstructor = lambda tree_str, pset: type(
                "GPFakeIndividual", (), {"tree": tree_str}
            )
        else:
            from dynamicRCPSP.gp.representation.multitreegp import MultiPrimitiveTree

            GPIndividualConstructor = MultiPrimitiveTree.from_string
        from deap.base import Fitness

        Fitness.weights = (-1.0,)
        max_gen_in_active = 0
        for k, v in data["active_grid"].items():
            cell = []
            for ind_data in v:
                ind = GPIndividualConstructor(ind_data["tree"], pset=pset)
                ind.fitness = Fitness((ind_data["fitness"],))
                ind.evaluated_gen = ind_data["evaluated_gen"]
                ind.removed_gen = ind_data.get("removed_gen", None)
                ind.global_solution_index = ind_data.get("global_solution_index", None)
                # update max_gen_in_active
                if ind.evaluated_gen > max_gen_in_active:
                    max_gen_in_active = ind.evaluated_gen
                cell.append(ind)
            grid.active_grid[eval(k)] = cell
        for k, v in data["archive_grid"].items():
            for ind_data in v:
                ind = GPIndividualConstructor(ind_data["tree"], pset=pset)
                ind.fitness = Fitness((ind_data["fitness"],))
                ind.evaluated_gen = ind_data["evaluated_gen"]
                ind.removed_gen = ind_data.get("removed_gen", None)
                ind.global_solution_index = ind_data.get("global_solution_index", None)
                cell.append(ind)
            grid.archive_grid[eval(k)] = cell

        for k, v in data["reject_grid"].items():
            for ind_data in v:
                ind = GPIndividualConstructor(ind_data["tree"], pset=pset)
                ind.fitness = Fitness((ind_data["fitness"],))
                ind.evaluated_gen = ind_data["evaluated_gen"]
                ind.removed_gen = ind_data.get("removed_gen", None)
                ind.global_solution_index = ind_data.get("global_solution_index", None)
                cell.append(ind)
            grid.reject_grid[eval(k)] = cell

        grid._max_generation_added_since_last_improvement = max_gen_in_active
        return grid


def random_selection(grid: Grid, num_solutions: int) -> List:
    all_individuals = grid.get_all_active_solutions()
    return random.choices(population=all_individuals, k=num_solutions)


def curiosity_based_selection(grid: Grid, num_solutions: int) -> List:
    all_individuals = grid.get_all_active_solutions()
    return random.choices(
        population=all_individuals,
        weights=[ind.curiosity_score for ind in all_individuals],
        k=num_solutions,
    )


def generation_penalised_fitness_transformer(
    individuals: List,
    fit_attr="transformed_fitness",
    grid_generation_penalty: float = 1.01,
):
    from copy import deepcopy

    max_gen_in_population = max(ind.evaluated_gen for ind in individuals)
    for ind in individuals:
        new_fitness = deepcopy(ind.fitness)
        new_fitness.values = (
            ind.fitness.values[0]
            * (grid_generation_penalty ** (max_gen_in_population - ind.evaluated_gen)),
        )
        setattr(ind, fit_attr, new_fitness)


def tournament_selection(
    grid: Grid, num_solutions: int, tournsize: int = 7, fitness_transformer=None
) -> List:
    """
    Tournament selection from all active solutions in the grid.
    Args:
        grid: The MAP-Elites grid.
        num_solutions: Number of solutions to select.
        tournsize: Tournament size.
        fitness_transformer: Optional fitness transformer function to apply before selection.
        
    Returns: 
        List of selected individuals.
    """
    from deap.tools import selTournament

    all_individuals = grid.get_all_active_solutions()
    if fitness_transformer is not None:
        fitness_transformer(all_individuals)
        fit_attr = "transformed_fitness"
    else:
        fit_attr = "fitness"
    selected = selTournament(
        all_individuals, num_solutions, tournsize, fit_attr=fit_attr
    )
    return selected


def novelty_based_selection(grid: Grid, num_solutions: int) -> List:
    pass


def generate_offspring(
    parents: List,
    cxpb: float,
    mutpb: float,
    toolbox,
):
    offspring: List = [toolbox.clone(ind) for ind in parents]
    num_parents: int = len(parents)
    cur: int = 0
    while cur < num_parents:
        op_choice = random.random()
        if op_choice < cxpb:  # Apply crossover
            if cur == num_parents - 1:  # odd number of parents, cannot do crossover
                continue
            offspring[cur], offspring[cur + 1] = toolbox.mate(
                offspring[cur], offspring[cur + 1]
            )
            del offspring[cur].fitness.values, offspring[cur + 1].fitness.values
            # init curiosity_score
            offspring[cur].curiosity_score = 1.0
            offspring[cur + 1].curiosity_score = 1.0
            cur += 2
        elif op_choice < cxpb + mutpb:  # Apply mutation
            (offspring[cur],) = toolbox.mutate(offspring[cur])
            del offspring[cur].fitness.values
            # init curiosity_score
            offspring[cur].curiosity_score = 1.0
            cur += 1

    return offspring, parents


def evolution_process(
    grid: Grid,
    population,
    toolbox,
    cxpb,
    mutpb,
    pop_size,
    ngen,
    batch_provider: BatchProvider,
    stats: tools.Statistics = None,
    verbose: bool = True,
):
    logbook = tools.Logbook()
    logbook.header = ["gen"] + (stats.fields if stats else [])
    # evaluate the initial population
    evaluate = partial(toolbox.evaluate, batch_provider=batch_provider)
    fitnesses = toolbox.map(evaluate, population)
    for ind, fit in zip(population, fitnesses):
        ind.fitness.values = fit
        ind.evaluated_gen = 0

    # Compute and assign the PC vector for the population
    decision_vectors = toolbox.map(toolbox.PC_encode, population)
    for ind, v in zip(population, decision_vectors):
        ind.decision_vector = v

    # Insert initial population into the grid
    grid.add_individuals(population)

    # Add current best in the logbook
    best_ind_record = {}
    best_ind_so_far = grid.best_solution(fitness_normalized=True)
    best_ind_record["tree"] = str(best_ind_so_far)
    best_ind_record["training_fitness"] = best_ind_so_far.fitness.values[0]

    record = stats.compile(population) if stats else {}
    record["best_individual"] = best_ind_record
    logbook.record(gen=0, **record)
    if verbose:
        print(logbook.stream)

    for gen in range(1, ngen + 1):
        parents = toolbox.select(grid, pop_size)
        # generate offspring
        offspring, parents = generate_offspring(parents, cxpb, mutpb, toolbox)
        # evaluate offspring
        ## change batch for evaluation
        batch_provider.rotate_batch()
        fitnesses = toolbox.map(evaluate, offspring)
        for ind, fit in zip(offspring, fitnesses):
            ind.fitness.values = fit
            ind.evaluated_gen = gen

        # Compute and assign the PC vector for the offspring
        decision_vectors = toolbox.map(toolbox.PC_encode, offspring)
        for ind, v in zip(offspring, decision_vectors):
            ind.decision_vector = v
        # update curiosity for parent
        success_flags = [grid.add_single_individual(child) for child in offspring]
        reward = 1.0
        penalty = 0.5
        for parent, success in zip(parents, success_flags):
            parent.curiosity_score += reward if success else -penalty
            parent.curiosity_score = max(parent.curiosity_score, 0)

        # update the best individual found so far
        best_ind_record = {}
        best_ind_so_far = grid.best_solution(fitness_normalized=True)
        best_ind_record["tree"] = str(best_ind_so_far)
        best_ind_record["training_fitness"] = best_ind_so_far.fitness.values[0]
        # replace population with offspring
        population[:] = offspring

        # Append the current generation statistics to the logbook
        record = stats.compile(population) if stats else {}
        # Add other records to logbook
        record["generation_best"] = best_ind_record

        logbook.record(gen=gen, **record)
        if verbose:
            print(logbook.stream)
    logbook.chapters["grid"] = grid.to_dict()

    return population, logbook
