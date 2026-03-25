from functools import partial
from enum import Enum
from dynamicRCPSP.simulator.base_simulator import (
    abs_operator,
    add_operator,
    FeatureEnum,
    max_operator,
    min_operator,
    mul_operator,
    neg_operator,
    protected_div_operator,
    Simulator,
    sub_operator,
)

import deap.gp as deapgp
from deap.base import Toolbox, Fitness
from deap import creator, tools
from omegaconf import DictConfig


class SpeciesType(Enum):
    SELECTION = "selection"
    ORDERING = "ordering"


class CoEvolutionGP:

    def init_feature_set():
        set_feature = {
            SpeciesType.SELECTION.value: [
                FeatureEnum.GROUP_EARLIEST_START_DATE,
                FeatureEnum.GROUP_EARLIEST_FINISH_DATE,
                FeatureEnum.GROUP_LATEST_START_DATE,
                FeatureEnum.GROUP_LATEST_FINISH_DATE,
                FeatureEnum.GROUP_SLACK,
                FeatureEnum.GROUP_DURATION,
                FeatureEnum.GROUP_OPTIMISTIC_TASK_DURATION,
                FeatureEnum.GROUP_PESSIMISTIC_TASK_DURATION,
                FeatureEnum.GROUP_GREATEST_RANK_POSITIONAL_WEIGHT,
                FeatureEnum.GROUP_GREATEST_RANK_POSITIONAL_WEIGHT_ALL,
                FeatureEnum.GROUP_TOTAL_PREDECESSOR_COUNT,
                FeatureEnum.GROUP_IMMEDIATE_PREDECESSOR_COUNT,
                FeatureEnum.GROUP_TOTAL_SUCCESSOR_COUNT,
                FeatureEnum.GROUP_IMMEDIATE_SUCCESSOR_COUNT,
                FeatureEnum.GROUP_RESOURCE_REQUIRED,
                FeatureEnum.GROUP_GREATEST_RESOURCE_DEMAND,
                FeatureEnum.GROUP_AVG_RESOURCE_REQUIREMENT,
                FeatureEnum.GROUP_MAX_RESOURCE_REQUIREMENT,
                FeatureEnum.GROUP_MIN_RESOURCE_REQUIREMENT,
                FeatureEnum.GROUP_MAX_RESOURCE_REMAINING,
                FeatureEnum.GROUP_MIN_RESOURCE_REMAINING,
                FeatureEnum.GROUP_AVG_RESOURCE_REMAINING,
                FeatureEnum.DYNAMIC_AVG_RESOURCE_CAPACITY,
                FeatureEnum.DYNAMIC_MAX_RESOURCE_CAPACITY,
                FeatureEnum.DYNAMIC_MIN_RESOURCE_CAPACITY,
            ],
            SpeciesType.ORDERING.value: [
                # CPM related
                FeatureEnum.DYNAMIC_EARLIEST_START_DATE,
                FeatureEnum.DYNAMIC_LATEST_START_DATE,
                FeatureEnum.DYNAMIC_EARLIEST_FINISH_DATE,
                FeatureEnum.DYNAMIC_LATEST_FINISH_DATE,
                FeatureEnum.DYNMAIC_SLACK,
                # Precedence related
                FeatureEnum.GREATEST_RANK_POSITIONAL_WEIGHT,
                FeatureEnum.GREATEST_RANK_POSITIONAL_WEIGHT_ALL,
                FeatureEnum.IMMEDIATE_PREDECESSOR_COUNT,
                FeatureEnum.TOTAL_PREDECESSOR_COUNT,
                FeatureEnum.IMMEDIATE_SUCCESSOR_COUNT,
                FeatureEnum.TOTAL_SUCCESSOR_COUNT,
                FeatureEnum.TASK_DURATION,
                FeatureEnum.OPTIMISTIC_TASK_DURATION,
                FeatureEnum.PESSIMISTIC_TASK_DURATION,
                # Time related
                # FeatureEnum.TIME_TO_WAIT, # NOT need to use in non-delayed version
                # FeatureEnum.CURRENT_TIME, # removed, because we use time-invariant attributes
                # FeatureEnum.FINISH_TIME_FROM_NOW, # NOT need to use in non-delayed version
                # Resource related
                FeatureEnum.RESOURCE_REQUIRED,
                FeatureEnum.GREATEST_RESOURCE_DEMAND,
                FeatureEnum.AVG_RESOURCE_REQUIREMENT,
                FeatureEnum.MAX_RESOURCE_REQUIREMENT,
                FeatureEnum.MIN_RESOURCE_REQUIREMENT,
                # use dynamic resource capacity instead
                FeatureEnum.DYNAMIC_AVG_RESOURCE_CAPACITY,
                FeatureEnum.DYNAMIC_MAX_RESOURCE_CAPACITY,
                FeatureEnum.DYNAMIC_MIN_RESOURCE_CAPACITY,
                FeatureEnum.DYNAMIC_AVG_RESOURCE_REMAINING,
                FeatureEnum.DYNAMIC_MAX_RESOURCE_REMAINING,
                FeatureEnum.DYNAMIC_MIN_RESOURCE_REMAINING,
            ],
        }
        return set_feature

    def __init__(self, parameters: DictConfig, **kwargs):
        self.parameters: DictConfig = parameters

        # Initialize the simulator
        self.simulator = Simulator.get_simulator(
            simulator_type="group",
            eligible_option="ndelay",
            group_selection_type=parameters["gp"]["simulator"]["group_choose_option"],
            group_maximised=parameters["gp"]["simulator"]["group_maximised"],
        )
        # Initialize the primitive set
        self.pset = {
            SpeciesType.ORDERING.value: deapgp.PrimitiveSet("ordering", 0),
            SpeciesType.SELECTION.value: deapgp.PrimitiveSet("selection", 0),
            "all": deapgp.PrimitiveSet("all", 0),
        }
        for feature in CoEvolutionGP.init_feature_set()[SpeciesType.ORDERING.value]:
            self.pset[SpeciesType.ORDERING.value].addTerminal(
                self.simulator.feature_function_map[feature], feature.value
            )
        for feature in CoEvolutionGP.init_feature_set()[SpeciesType.SELECTION.value]:
            self.pset[SpeciesType.SELECTION.value].addTerminal(
                self.simulator.feature_function_map[feature], feature.value
            )

        # Add the operators to the primitive set
        for tree_type in SpeciesType:
            self.pset[tree_type.value].addPrimitive(add_operator, 2, name="add")
            self.pset[tree_type.value].addPrimitive(sub_operator, 2, name="sub")
            self.pset[tree_type.value].addPrimitive(mul_operator, 2, name="mul")
            self.pset[tree_type.value].addPrimitive(
                protected_div_operator, 2, name="div"
            )
            self.pset[tree_type.value].addPrimitive(neg_operator, 1, name="neg")
            self.pset[tree_type.value].addPrimitive(abs_operator, 1, name="abs")
            self.pset[tree_type.value].addPrimitive(max_operator, 2, name="max")
            self.pset[tree_type.value].addPrimitive(min_operator, 2, name="min")
        for feature in FeatureEnum:
            self.pset["all"].addTerminal(
                self.simulator.feature_function_map[feature], name=feature.value
            )
        self.pset["all"].addPrimitive(add_operator, 2, name="add")
        self.pset["all"].addPrimitive(sub_operator, 2, name="sub")
        self.pset["all"].addPrimitive(mul_operator, 2, name="mul")
        self.pset["all"].addPrimitive(protected_div_operator, 2, name="div")
        self.pset["all"].addPrimitive(neg_operator, 1, name="neg")
        self.pset["all"].addPrimitive(abs_operator, 1, name="abs")
        self.pset["all"].addPrimitive(max_operator, 2, name="max")
        self.pset["all"].addPrimitive(min_operator, 2, name="min")
        # Initialize the components of the algorithm
        self.toolbox = Toolbox()
        # Fitness
        creator.create("FitnessMin", Fitness, weights=(-1.0,))
        # multi-process map
        if self.parameters.general.cpu_cores > 1:
            import multiprocessing

            pool = multiprocessing.Pool(self.parameters.general.cpu_cores)
            self.toolbox.register("map", pool.map)
        # representation
        creator.create("Individual", deapgp.PrimitiveTree, fitness=creator.FitnessMin)
        # define individual generation method
        self.toolbox.register(
            "or_expr",
            deapgp.genHalfAndHalf,
            pset=self.pset["ordering"],
            min_=self.parameters.gp.init_min_tree_depth,
            max_=self.parameters.gp.init_max_tree_depth,
        )
        self.toolbox.register(
            "sel_expr",
            deapgp.genHalfAndHalf,
            pset=self.pset["selection"],
            min_=self.parameters.gp.init_min_tree_depth,
            max_=self.parameters.gp.init_max_tree_depth,
        )
        self.toolbox.register(
            "or_individual", tools.initIterate, creator.Individual, self.toolbox.or_expr
        )
        self.toolbox.register(
            "sel_individual",
            tools.initIterate,
            creator.Individual,
            self.toolbox.sel_expr,
        )
        self.toolbox.register(
            "or_population", tools.initRepeat, list, self.toolbox.or_individual
        )
        self.toolbox.register(
            "sel_population", tools.initRepeat, list, self.toolbox.sel_individual
        )
        self.toolbox.register(
            "compile", deapgp.compile, pset=self.pset["all"]
        )  # selection 集合包含了所有的terminal
        # evaluation function
        from dynamicRCPSP.evaluator import batch_evaluate_heuristic_ordering, batch_evaluate_heuristic_selection

        self.toolbox.register(
            "or_evaluate",
            batch_evaluate_heuristic_ordering,
            compile_func=self.toolbox.compile,
            simulator=self.simulator,
            normailized=True,
        )
        self.toolbox.register(
            "sel_evaluate",
            batch_evaluate_heuristic_selection,
            compile_func=self.toolbox.compile,
            simulator=self.simulator,
            normailized=True,
        )

        # genetic operators
        self.toolbox.register("mate", deapgp.cxOnePointLeafBiased, termpb=0.1)
        self.toolbox.expr_mut = {
            SpeciesType.ORDERING.value: partial(
                deapgp.genGrow,
                pset=self.pset[SpeciesType.ORDERING.value],
                min_=self.parameters.gp.mut_min_tree_depth,
                max_=self.parameters.gp.mut_max_tree_depth,
            ),
            SpeciesType.SELECTION.value: partial(
                deapgp.genGrow,
                pset=self.pset[SpeciesType.SELECTION.value],
                min_=self.parameters.gp.mut_min_tree_depth,
                max_=self.parameters.gp.mut_max_tree_depth,
            ),
        }
        from dynamicRCPSP.gp.evolution_framework import mutBiased

        self.toolbox.register(
            "mutate",
            mutBiased,
            nonterminal_prob=0.9,
            terminal_prob=0.1,
            root_prob=0,
        )
        self.toolbox.register(
            "select",
            tools.selTournament,
            tournsize=self.parameters.gp.tournament_size,
        )
        import operator

        self.toolbox.decorate(
            "mate",
            deapgp.staticLimit(
                key=operator.attrgetter("height"),
                max_value=self.parameters.gp.max_program_depth,
            ),
        )
        self.toolbox.decorate(
            "mutate",
            deapgp.staticLimit(
                key=operator.attrgetter("height"),
                max_value=self.parameters.gp.max_program_depth,
            ),
        )

        self.toolbox.pset = self.pset

    def solve(self, training_set_provider, test_set_provider, output_filepath: str):
        from deap import tools
        import numpy as np
        import time
        from dynamicRCPSP.utils.supports import RefreshHallOfFame

        stats_fit = tools.Statistics(lambda ind: ind.fitness.values)
        stats_size = tools.Statistics(len)
        mstats = tools.MultiStatistics(fitness=stats_fit, size=stats_size)
        mstats.register("avg", np.mean)
        mstats.register("std", np.std)
        mstats.register("min", np.min)
        mstats.register("max", np.max)
        pop = {
            "ordering": self.toolbox.or_population(
                self.parameters.gp.population_size // 2
            ),
            "selection": self.toolbox.sel_population(
                self.parameters.gp.population_size // 2
            ),
        }
        hof = RefreshHallOfFame(1)
        from dynamicRCPSP.gp.evolution_framework import coevolution

        start = time.time()
        pop, log = coevolution(
            pop,
            self.toolbox,
            self.parameters.gp.crossover_rate,
            self.parameters.gp.mutation_rate,
            self.parameters.gp.elitism,
            self.parameters.gp.n_generations,
            training_set_provider,
            stats=mstats,
            halloffame=hof,
            verbose=True,
        )
        elapsed = time.time() - start
        # test the best individual on the test set
        for entry in log.chapters["generation_best"]:
            entry["test_fitness"] = self.toolbox.or_evaluate(
                ordering_individual=creator.Individual.from_string(
                    entry["ordering"], self.pset["ordering"]
                ),
                selection_individual=creator.Individual.from_string(
                    entry["selection"], self.pset["selection"]
                ),
                batch_provider=test_set_provider,
            )[0]

        self.write_result(log, elapsed, output_filepath)

    def write_result(self, log, elapsed, filepath):
        import json
        import datetime
        import os

        config: dict = {
            "simulator": str(self.parameters.gp.simulator.type),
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
            "pset": {k: list(v.mapping.keys()) for k, v in self.pset.items()},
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
