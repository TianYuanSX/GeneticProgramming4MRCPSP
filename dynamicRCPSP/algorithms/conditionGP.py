from functools import partial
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
    if_then_else,
    greater_equal_than,
    less_equal_than,
    return_10_percent,
    return_20_percent,
    return_30_percent,
    return_40_percent,
    return_50_percent,
    return_60_percent,
    return_70_percent,
    return_80_percent,
    return_90_percent,
    simulator_status,
    percentage_value,
    priority_value,
)
import deap.gp as deapgp
from deap import creator, tools
from deap.base import Toolbox, Fitness
from omegaconf import DictConfig

class ConditionGP:
    percent_features = [
        # return_10_percent,
        return_20_percent,
        return_30_percent,
        return_40_percent,
        return_50_percent,
        return_60_percent,
        return_70_percent,
        return_80_percent,
        # return_90_percent,
    ]
    comparison_operators = [greater_equal_than, less_equal_than]
    arithmetic_operators = [
        add_operator,
        sub_operator,
        mul_operator,
        protected_div_operator,
        neg_operator,
        abs_operator,
        max_operator,
        min_operator,
    ]
    status_features = [
        FeatureEnum.STATUS_AVG_RESOURCE_AVAILABILITY_RATIO,
        FeatureEnum.STATUS_MAX_RESOURCE_AVAILABILITY_RATIO,
        FeatureEnum.STATUS_MIN_RESOURCE_AVAILABILITY_RATIO,
    ]
    arithmetic_features = [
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
        FeatureEnum.RESOURCE_REQUIRED,
        FeatureEnum.GREATEST_RESOURCE_DEMAND,
        FeatureEnum.MAX_RESOURCE_REQUIREMENT,
        FeatureEnum.MIN_RESOURCE_REQUIREMENT,
        FeatureEnum.AVG_RESOURCE_REQUIREMENT,
        # remove those static features
        # FeatureEnum.AVG_RESOURCE_CAPACITY,
        # FeatureEnum.MAX_RESOURCE_CAPACITY,
        # FeatureEnum.MIN_RESOURCE_CAPACITY,
        # use dynamic resource capacity instead
        FeatureEnum.DYNAMIC_AVG_RESOURCE_CAPACITY,
        FeatureEnum.DYNAMIC_MAX_RESOURCE_CAPACITY,
        FeatureEnum.DYNAMIC_MIN_RESOURCE_CAPACITY,
        FeatureEnum.DYNAMIC_AVG_RESOURCE_REMAINING,
        FeatureEnum.DYNAMIC_MAX_RESOURCE_REMAINING,
        FeatureEnum.DYNAMIC_MIN_RESOURCE_REMAINING,
    ]

    def __init__(self, parameters: DictConfig, **kwargs):
        self.parameters: DictConfig = parameters

        # Initialize the simulator
        self.simulator = Simulator.get_simulator(
            simulator_type=self.parameters.simulator.type,
            eligible_option=self.parameters.simulator.eligible_option,
        )
        # Initialize the primitive set
        self.pset = deapgp.PrimitiveSet("main", 0)
        for feature in ConditionGP.arithmetic_features:
            self.pset.addTerminal(
                self.simulator.feature_function_map[feature], feature.value
            )
        for value in ConditionGP.percent_features:  # 10%, 20%,...
            self.pset.addTerminal(value)
        for status in ConditionGP.status_features:  # avg, max, min RA ratio
            self.pset.addTerminal(
                self.simulator.feature_function_map[status], status.value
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
        # Add the conditional primitives in full pset
        self.pset.addPrimitive(if_then_else, 3, name="if_then_else")
        self.pset.addPrimitive(greater_equal_than, 2, name="greater_equal_than")
        # self.pset.addPrimitive(less_equal_than, 2, name="less_equal_than")
        # initialize the root primitive set
        self.root_pset = deapgp.PrimitiveSet("root", 0)
        self.root_pset.addPrimitive(if_then_else, 3, name="if_then_else")
        # initialize the condition primitive set
        self.condition_pset = deapgp.PrimitiveSetTyped("condition", [], bool, "ARG")
        self.condition_pset.addPrimitive(
            greater_equal_than, [simulator_status, percentage_value], bool
        )
        self.condition_pset.addPrimitive(
            less_equal_than, [simulator_status, percentage_value], bool
        )
        for value in ConditionGP.percent_features:  # 10%, 20%, ..
            self.condition_pset.addTerminal(value, percentage_value)
        for status in ConditionGP.status_features:  # avg, max, min RA ratio
            self.condition_pset.addTerminal(
                self.simulator.feature_function_map[status], simulator_status
            )
        # Initialize the arithmetic primitive set
        self.arithmetic_pset = deapgp.PrimitiveSet("arithmetic", 0)
        for feature in ConditionGP.arithmetic_features:
            self.arithmetic_pset.addTerminal(
                self.simulator.feature_function_map[feature], feature.value
            )

        # Add the operators to the primitive set
        self.arithmetic_pset.addPrimitive(add_operator, 2, name="add")
        self.arithmetic_pset.addPrimitive(sub_operator, 2, name="sub")
        self.arithmetic_pset.addPrimitive(mul_operator, 2, name="mul")
        self.arithmetic_pset.addPrimitive(protected_div_operator, 2, name="div")
        self.arithmetic_pset.addPrimitive(neg_operator, 1, name="neg")
        self.arithmetic_pset.addPrimitive(abs_operator, 1, name="abs")
        self.arithmetic_pset.addPrimitive(max_operator, 2, name="max")
        self.arithmetic_pset.addPrimitive(min_operator, 2, name="min")

        # 尝试只用一个PSET
        self.full_pset = deapgp.PrimitiveSetTyped("full", [], priority_value)
        self.full_pset.addPrimitive(if_then_else, [bool, float, float], priority_value)
        # operators to calculate condition values
        for operator in ConditionGP.comparison_operators:  # >=, <=
            self.full_pset.addPrimitive(
                operator, [simulator_status, percentage_value], bool
            )
        # attributes about simulator status
        for status in ConditionGP.status_features:  # avg, max, min RA ratio
            self.full_pset.addTerminal(
                self.simulator.feature_function_map[status],
                simulator_status,
                feature.value,
            )
        # attributes to compare with percentage values
        for value in ConditionGP.percent_features:  # 10%, 20%, ..
            self.full_pset.addTerminal(value, percentage_value)
        # atrributes to calculate priority values
        for feature in ConditionGP.arithmetic_features:
            self.full_pset.addTerminal(
                self.simulator.feature_function_map[feature], float, feature.value
            )
        # operators to calculate priority values
        self.full_pset.addPrimitive(add_operator, [float, float], float, "add")
        self.full_pset.addPrimitive(sub_operator, [float, float], float, "sub")
        self.full_pset.addPrimitive(mul_operator, [float, float], float, "mul")
        self.full_pset.addPrimitive(
            protected_div_operator, [float, float], float, "div"
        )
        self.full_pset.addPrimitive(neg_operator, [float], float, "neg")
        self.full_pset.addPrimitive(abs_operator, [float], float, "abs")
        self.full_pset.addPrimitive(max_operator, [float, float], float, "max")
        self.full_pset.addPrimitive(min_operator, [float, float], float, "min")

        self.pset = self.full_pset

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
        from dynamicRCPSP.gp.representation import condition_gp

        creator.create(
            "Individual", condition_gp.NonDelayFactorGP, fitness=creator.FitnessMin
        )
        # define individual generation method
        self.toolbox.register(
            "expr",
            condition_gp.ConditionGenHalfAndHalf,
            pset=self.pset,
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
        self.toolbox.register("mate", condition_gp.cxOnePoint)
        self.toolbox.register(
            "expr_mut",
            condition_gp.genFull,
            min_=self.parameters.gp.mut_min_tree_depth,
            max_=self.parameters.gp.mut_max_tree_depth,
        )
        if parameters.gp.tree_mutation_only:
            self.toolbox.register(
                "mutate",
                condition_gp.mutUniformTreeOnly,
                expr=self.toolbox.expr_mut,
                pset=self.pset,
            )
        else:
            self.toolbox.register(
                "mutate",
                condition_gp.mutUniformTreeFactorHalf,
                expr=self.toolbox.expr_mut,
                pset=self.pset,
            )
        self.toolbox.register(
            "select",
            tools.selTournament,
            tournsize=self.parameters.gp.tournament_size,
        )
        import operator

        self.toolbox.decorate(
            "mate",
            condition_gp.staticLimit(
                key=operator.attrgetter("height"),
                max_value=self.parameters.gp.max_program_depth,
            ),
        )
        self.toolbox.decorate(
            "mutate",
            condition_gp.staticLimit(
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



