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


class GroupMultiTreeType(Enum):
    SELECTION = "selection"
    ORDERING = "ordering"



class GroupMultiTreeGP:

    def init_feature_set(parameters: DictConfig):
        set_feature = {
            GroupMultiTreeType.SELECTION.value: [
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
            GroupMultiTreeType.ORDERING.value: [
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
            activity_ordering_method=parameters["gp"]["simulator"]["activity_ordering_method"],
            group_selection_method=parameters["gp"]["simulator"]["group_selection_method"],
            group_remove_subsets=parameters["gp"]["simulator"]["group_remove_subsets"],
        )
        # Initialize the primitive set
        self.pset = {
            GroupMultiTreeType.ORDERING.value: deapgp.PrimitiveSet("ordering", 0),
            GroupMultiTreeType.SELECTION.value: deapgp.PrimitiveSet("selection", 0),
            'all': deapgp.PrimitiveSet("all", 0)
        }
        for feature in GroupMultiTreeGP.init_feature_set(parameters)[GroupMultiTreeType.ORDERING.value]:
            self.pset[GroupMultiTreeType.ORDERING.value].addTerminal(
                self.simulator.feature_function_map[feature], feature.value
            )
            self.pset['all'].addTerminal(
                self.simulator.feature_function_map[feature], feature.value
            )
        for feature in GroupMultiTreeGP.init_feature_set(parameters)[
            GroupMultiTreeType.SELECTION.value
        ]:
            self.pset[GroupMultiTreeType.SELECTION.value].addTerminal(
                self.simulator.feature_function_map[feature], feature.value
            )
            self.pset['all'].addTerminal(
                self.simulator.feature_function_map[feature], feature.value
            )

        # Add the operators to the primitive set
        for tree_type in GroupMultiTreeType:
            self.pset[tree_type.value].addPrimitive(add_operator, 2, name="add")
            self.pset[tree_type.value].addPrimitive(sub_operator, 2, name="sub")
            self.pset[tree_type.value].addPrimitive(mul_operator, 2, name="mul")
            self.pset[tree_type.value].addPrimitive(protected_div_operator, 2, name="div")
            self.pset[tree_type.value].addPrimitive(neg_operator, 1, name="neg")
            self.pset[tree_type.value].addPrimitive(abs_operator, 1, name="abs")
            self.pset[tree_type.value].addPrimitive(max_operator, 2, name="max")
            self.pset[tree_type.value].addPrimitive(min_operator, 2, name="min")

        self.pset['all'].addPrimitive(add_operator, 2, name="add")
        self.pset['all'].addPrimitive(sub_operator, 2, name="sub")
        self.pset['all'].addPrimitive(mul_operator, 2, name="mul")
        self.pset['all'].addPrimitive(protected_div_operator, 2, name="div")
        self.pset['all'].addPrimitive(neg_operator, 1, name="neg")
        self.pset['all'].addPrimitive(abs_operator, 1, name="abs")
        self.pset['all'].addPrimitive(max_operator, 2, name="max")
        self.pset['all'].addPrimitive(min_operator, 2, name="min")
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
        # 因为兼容性原因使用factorGP
        from dynamicRCPSP.gp.representation import multitreegp

        creator.create(
            "Individual", multitreegp.MultiPrimitiveTree, fitness=creator.FitnessMin
        )
        # define individual generation method
        self.toolbox.register(
            "expr",
            lambda: {
                tree_type.value: deapgp.genHalfAndHalf(
                    pset=self.pset[tree_type.value],
                    min_=self.parameters.gp.init_min_tree_depth,
                    max_=self.parameters.gp.init_max_tree_depth,
                )
                for tree_type in GroupMultiTreeType
            },
        )
        self.toolbox.register(
            "individual", tools.initIterate, creator.Individual, self.toolbox.expr
        )
        self.toolbox.register(
            "population", tools.initRepeat, list, self.toolbox.individual
        )
        self.toolbox.register("compile", deapgp.compile, pset=self.pset['all']) # selection 集合包含了所有的terminal
        # evaluation function
        from dynamicRCPSP.evaluator import (
            batch_evaluate_heuristic_multi_tree,
        ) 

        self.toolbox.register(
            "evaluate",
            batch_evaluate_heuristic_multi_tree,
            compile_func=self.toolbox.compile,
            simulator=self.simulator,
            normailized=True,
        )

        # genetic operators
        self.toolbox.register("mate", multitreegp.cxOnePoint_type_wise_leaf_biased)
        expr_mut = {
            GroupMultiTreeType.ORDERING.value: partial(
                deapgp.genGrow,
                min_=self.parameters.gp.mut_min_tree_depth,
                max_=self.parameters.gp.mut_max_tree_depth,
            ),
            GroupMultiTreeType.SELECTION.value: partial(
                deapgp.genGrow,
                min_=self.parameters.gp.mut_min_tree_depth,
                max_=self.parameters.gp.mut_max_tree_depth,
            ),
        }
        from dynamicRCPSP.gp.evolution_framework import mutBiased
        self.toolbox.register(
            "mutate",
            multitreegp.multi_tree_mutate,
            expr=expr_mut,
            pset=self.pset,
            mutate_func=partial(
                    mutBiased,
                    nonterminal_prob=0.9,
                    terminal_prob=0.1,
                    root_prob=0,
                ),

        )
        self.toolbox.register(
            "select",
            tools.selTournament,
            tournsize=self.parameters.gp.tournament_size,
        )
        import operator

        self.toolbox.decorate(
            "mate",
            multitreegp.staticLimit(
                key=operator.attrgetter("height"),
                max_value={
                    GroupMultiTreeType.SELECTION.value: self.parameters.gp.max_program_depth,
                    GroupMultiTreeType.ORDERING.value: self.parameters.gp.max_program_depth,
                }
            ),
        )
        self.toolbox.decorate(
            "mutate",
            multitreegp.staticLimit(
                key=operator.attrgetter("height"),
                max_value={
                    GroupMultiTreeType.SELECTION.value: self.parameters.gp.max_program_depth,
                    GroupMultiTreeType.ORDERING.value: self.parameters.gp.max_program_depth,
                }
            ),
        )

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
        pop = self.toolbox.population(self.parameters.gp.population_size)
        hof = RefreshHallOfFame(1)
        from dynamicRCPSP.gp.evolution_framework import standard_gp
        if self.parameters.general.get("checkpoint", False):
            checkpoint_filepath = output_filepath + ".pkl"
        else:
            checkpoint_filepath = None
        start = time.time()
        pop, log = standard_gp(
            pop,
            self.toolbox,
            self.parameters.gp.crossover_rate,
            self.parameters.gp.mutation_rate,
            self.parameters.gp.elitism,
            self.parameters.gp.population_size,
            self.parameters.gp.n_generations,
            training_set_provider,
            stats=mstats,
            halloffame=hof,
            verbose=True,
            checkpoint=checkpoint_filepath
        )
        elapsed = time.time() - start
        # test the best individual on the test set
        if self.parameters.general.cpu_cores == 1:
            for entry in log.chapters["generation_best"]:
                ind = creator.Individual.from_string(entry["tree"], self.pset)

                entry["test_fitness"] = self.toolbox.evaluate(
                    individual=ind, batch_provider=test_set_provider
                )[0]
        else:
            individuals = [
                creator.Individual.from_string(entry["tree"], self.pset)
                for entry in log.chapters["generation_best"]
            ]
            fitnesses = self.toolbox.map(
                partial(self.toolbox.evaluate, batch_provider=test_set_provider),
                individuals,
            )
            for entry, fitness in zip(log.chapters["generation_best"], fitnesses):
                entry["test_fitness"] = fitness[0]
        self.write_result(log, elapsed, output_filepath)
        if self.parameters.general.checkpoint:
            import os
            if os.path.exists(checkpoint_filepath):
                os.remove(checkpoint_filepath)

    def write_result(self, log, elapsed, filepath):
        import json
        import datetime
        import os
        from omegaconf import OmegaConf

        content: dict = {
            "configuration": OmegaConf.to_container(self.parameters, resolve=True),
            "datetime": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed": elapsed,
            "population": log.chapters["population_archive"],
            "fitness": log.chapters["fitness"],
            "generation_best": log.chapters["generation_best"],
        }
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        json.dump(content, open(filepath, "w"))
