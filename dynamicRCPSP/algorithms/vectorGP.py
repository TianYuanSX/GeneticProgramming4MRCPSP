from functools import partial
from typing import Union
from dynamicRCPSP.simulator.dynamic_simulator import DynamicSimulator
from dynamicRCPSP.simulator.base_simulator import (
    abs_operator,
    add_operator,
    agg_max,
    agg_mean,
    agg_min,
    agg_sum,
    EligbleOptionEnum,
    FeatureEnum,
    max_operator,
    min_operator,
    mul_operator,
    neg_operator,
    protected_div_operator,
    Simulator,
    SimulatorEnum,
    sub_operator,
    multiply_with_resource_vector,
)
from dynamicRCPSP.utils.parameter_control import ParameterBase
import deap.gp as deapgp
from deap import creator, tools
from deap.base import Toolbox, Fitness
from omegaconf import DictConfig

class VectorGP:

    def init_pset(self):
        pass

    def init_feature_set():
        set_feature = [
            # CPM related
            # FeatureEnum.EARLIEST_START_DATE,
            # FeatureEnum.LATEST_START_DATE,
            # FeatureEnum.EARLIEST_FINISH_DATE,
            # FeatureEnum.LATEST_FINISH_DATE,
            FeatureEnum.DYNAMIC_EARLIEST_START_DATE,
            FeatureEnum.DYNAMIC_LATEST_START_DATE,
            FeatureEnum.DYNAMIC_EARLIEST_FINISH_DATE,
            FeatureEnum.DYNAMIC_LATEST_FINISH_DATE,
            FeatureEnum.DYNMAIC_SLACK,
            # FeatureEnum.DYNAMIC_EARLIEST_FEASIBLE_FINISH_TIME, # time depedent feature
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
            FeatureEnum.TIME_TO_WAIT,
            # FeatureEnum.CURRENT_TIME, # removed, because we use time-invariant attributes
            FeatureEnum.FINISH_TIME_FROM_NOW,
            # Resource related
            # FeatureEnum.RESOURCE_REQUIRED,
            # FeatureEnum.GREATEST_RESOURCE_DEMAND,
            # FeatureEnum.MAX_RESOURCE_REQUIREMENT,
            # FeatureEnum.MIN_RESOURCE_REQUIREMENT,
            # FeatureEnum.AVG_RESOURCE_REQUIREMENT,
            # remove those static features
            # FeatureEnum.AVG_RESOURCE_CAPACITY,
            # FeatureEnum.MAX_RESOURCE_CAPACITY,
            # FeatureEnum.MIN_RESOURCE_CAPACITY,
            # use dynamic resource capacity instead
            # FeatureEnum.DYNAMIC_AVG_RESOURCE_CAPACITY,
            # FeatureEnum.DYNAMIC_MAX_RESOURCE_CAPACITY,
            # FeatureEnum.DYNAMIC_MIN_RESOURCE_CAPACITY,
            # Vector-based resource attributes
            # FeatureEnum.RESOURCE_REQUIRED_VECTOR,
            FeatureEnum.RESOURCE_REQUIREMENT_VECTOR,
            FeatureEnum.DYNAMIC_RESOURCE_CAPACITY_VECTOR,
        ]

        return set_feature

    def __init__(self, parameters: DictConfig, **kwargs):
        self.parameters: DictConfig = parameters

        # Initialize the simulator
        self.simulator = Simulator.get_simulator(
            simulator_type=self.parameters.simulator.type, 
            eligible_option=self.parameters.simulator.eligible_option
        )
        # Initialize the primitive set
        # Three primitive sets are defined: main, root, and body
        # Main is the primitive set that contains all the primitives
        # Root is the primitive set that contains the primitives that can be used as the root of the tree
        # Body is the primitive set that contains the primitives that can be used as the body of the tree
        ## Initialize the main primitive set
        self.pset = deapgp.PrimitiveSet("main", 0)
        for feature in VectorGP.init_feature_set():
            self.pset.addTerminal(
                self.simulator.feature_function_map[feature],
                feature.value
            )
        # Add the operators to the primitive set
        self.pset.addPrimitive(add_operator, 2, name="add")
        self.pset.addPrimitive(sub_operator, 2, name="sub")
        self.pset.addPrimitive(mul_operator, 2, name="mul")
        self.pset.addPrimitive(protected_div_operator, 2, name="div")
        self.pset.addPrimitive(neg_operator, 1, name="neg")
        self.pset.addPrimitive(abs_operator, 1, name="abs")
        self.pset.addPrimitive(max_operator, 2, name="max")
        self.pset.addPrimitive(min_operator, 2, name="min")
        self.pset.addPrimitive(agg_max, 1, name="agg_max")
        self.pset.addPrimitive(agg_min, 1, name="agg_min")
        self.pset.addPrimitive(agg_sum, 1, name="agg_sum")
        self.pset.addPrimitive(agg_mean, 1, name="agg_mean")
        ## Initialize the root primitive set
        self.pset_root = deapgp.PrimitiveSet("root", 0)
        self.pset_root.addPrimitive(agg_max, 1, name="agg_max")
        self.pset_root.addPrimitive(agg_min, 1, name="agg_min")
        self.pset_root.addPrimitive(agg_sum, 1, name="agg_sum")
        # self.pset_root.addPrimitive(agg_mean, 1, name="agg_mean")
        ## Initialize the body primitive set
        self.body_pset = deapgp.PrimitiveSet("body", 0)
        for feature in VectorGP.init_feature_set():
            self.body_pset.addTerminal(
                self.simulator.feature_function_map[feature], feature.value
            )
        # Add the operators to the primitive set
        self.body_pset.addPrimitive(add_operator, 2, name="add")
        self.body_pset.addPrimitive(sub_operator, 2, name="sub")
        self.body_pset.addPrimitive(mul_operator, 2, name="mul")
        self.body_pset.addPrimitive(protected_div_operator, 2, name="div")
        self.body_pset.addPrimitive(neg_operator, 1, name="neg")
        self.body_pset.addPrimitive(abs_operator, 1, name="abs")
        self.body_pset.addPrimitive(max_operator, 2, name="max")
        self.body_pset.addPrimitive(min_operator, 2, name="min")
        self.body_pset.addPrimitive(agg_max, 1, name="agg_max")
        self.body_pset.addPrimitive(agg_min, 1, name="agg_min")
        self.body_pset.addPrimitive(agg_sum, 1, name="agg_sum")
        self.body_pset.addPrimitive(agg_mean, 1, name="agg_mean")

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
        # 因为兼容性原因使用factorGP，但我们实际上factor永远是固定值
        from dynamicRCPSP.gp.representation import factorgp_vector

        creator.create(
            "Individual", factorgp_vector.NonDelayFactorGP, fitness=creator.FitnessMin
        )
        # define individual generation method
        self.toolbox.register(
            "expr",
            factorgp_vector.VectorGPgenHalfAndHalf,
            pset_root=self.pset_root,
            pset_body=self.body_pset,
            min_=self.parameters.gp.init_min_tree_depth,
            max_=self.parameters.gp.init_max_tree_depth,
            constant_factor=self.parameters.gp.constant_factor,
        )
        self.toolbox.register(
            "individual", tools.initIterate, creator.Individual, self.toolbox.expr
        )
        self.toolbox.register(
            "population", tools.initRepeat, list, self.toolbox.individual
        )
        self.toolbox.register("compile", deapgp.compile, pset=self.pset)
        # evaluation function
        from dynamicRCPSP.evaluator import batch_evaluate_heuristic

        self.toolbox.register(
            "evaluate",
            batch_evaluate_heuristic,
            compile_func=self.toolbox.compile,
            simulator=self.simulator,
            normailized=True,
        )
        # genetic operators
        self.toolbox.register("mate", factorgp_vector.cxOnePoint)
        self.toolbox.register(
            "expr_mut",
            deapgp.genFull,
            min_=self.parameters.gp.mut_min_tree_depth,
            max_=self.parameters.gp.mut_max_tree_depth,
        )
        if parameters.gp.tree_mutation_only:
            self.toolbox.register(
                "mutate",
                factorgp_vector.mutUniformTreeOnly,
                expr=self.toolbox.expr_mut,
                pset=self.body_pset,
            )
        else:
            self.toolbox.register(
                "mutate",
                factorgp_vector.mutUniformTreeFactorHalf,
                expr=self.toolbox.expr_mut,
                pset=self.body_pset,
            )
        self.toolbox.register(
            "select",
            tools.selTournament,
            tournsize=self.parameters.gp.tournament_size,
        )
        import operator

        self.toolbox.decorate(
            "mate",
            factorgp_vector.staticLimit(
                key=operator.attrgetter("height"),
                max_value=self.parameters.gp.max_program_depth,
            ),
        )
        self.toolbox.decorate(
            "mutate",
            factorgp_vector.staticLimit(
                key=operator.attrgetter("height"),
                max_value=self.parameters.gp.max_program_depth,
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

        start = time.time()
        pop, log = standard_gp(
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
