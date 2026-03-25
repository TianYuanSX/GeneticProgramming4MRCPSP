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
)
import deap.gp as deapgp
from deap import creator, tools
from deap.base import Toolbox, Fitness
from omegaconf import DictConfig



class ReuseGP:

    def init_pset(self):
        pass

    # From individual terminals to group terminals
    terminal_name_map = {
        FeatureEnum.DYNAMIC_EARLIEST_START_DATE.value: FeatureEnum.GROUP_EARLIEST_START_DATE.value,
        FeatureEnum.DYNAMIC_EARLIEST_FINISH_DATE.value: FeatureEnum.GROUP_EARLIEST_FINISH_DATE.value,
        FeatureEnum.DYNAMIC_LATEST_START_DATE.value: FeatureEnum.GROUP_LATEST_START_DATE.value,
        FeatureEnum.DYNAMIC_LATEST_FINISH_DATE.value: FeatureEnum.GROUP_LATEST_FINISH_DATE.value,
        FeatureEnum.DYNMAIC_SLACK.value: FeatureEnum.GROUP_SLACK.value,
        FeatureEnum.TASK_DURATION.value: FeatureEnum.GROUP_DURATION.value,
        FeatureEnum.OPTIMISTIC_TASK_DURATION.value: FeatureEnum.GROUP_OPTIMISTIC_TASK_DURATION.value,
        FeatureEnum.PESSIMISTIC_TASK_DURATION.value: FeatureEnum.GROUP_PESSIMISTIC_TASK_DURATION.value,
        FeatureEnum.GREATEST_RANK_POSITIONAL_WEIGHT.value: FeatureEnum.GROUP_GREATEST_RANK_POSITIONAL_WEIGHT.value,
        FeatureEnum.GREATEST_RANK_POSITIONAL_WEIGHT_ALL.value: FeatureEnum.GROUP_GREATEST_RANK_POSITIONAL_WEIGHT_ALL.value,
        FeatureEnum.TOTAL_PREDECESSOR_COUNT.value: FeatureEnum.GROUP_TOTAL_PREDECESSOR_COUNT.value,
        FeatureEnum.IMMEDIATE_PREDECESSOR_COUNT.value: FeatureEnum.GROUP_IMMEDIATE_PREDECESSOR_COUNT.value,
        FeatureEnum.TOTAL_SUCCESSOR_COUNT.value: FeatureEnum.GROUP_TOTAL_SUCCESSOR_COUNT.value,
        FeatureEnum.IMMEDIATE_SUCCESSOR_COUNT.value: FeatureEnum.GROUP_IMMEDIATE_SUCCESSOR_COUNT.value,
        FeatureEnum.RESOURCE_REQUIRED.value: FeatureEnum.GROUP_RESOURCE_REQUIRED.value,
        FeatureEnum.GREATEST_RESOURCE_DEMAND.value: FeatureEnum.GROUP_GREATEST_RESOURCE_DEMAND.value,
        FeatureEnum.AVG_RESOURCE_REQUIREMENT.value: FeatureEnum.GROUP_AVG_RESOURCE_REQUIREMENT.value,
        FeatureEnum.MAX_RESOURCE_REQUIREMENT.value: FeatureEnum.GROUP_MAX_RESOURCE_REQUIREMENT.value,
        FeatureEnum.MIN_RESOURCE_REQUIREMENT.value: FeatureEnum.GROUP_MIN_RESOURCE_REQUIREMENT.value,
        FeatureEnum.DYNAMIC_AVG_RESOURCE_REMAINING.value: FeatureEnum.GROUP_AVG_RESOURCE_REMAINING.value,
        FeatureEnum.DYNAMIC_MAX_RESOURCE_REMAINING.value: FeatureEnum.GROUP_MAX_RESOURCE_REMAINING.value,
        FeatureEnum.DYNAMIC_MIN_RESOURCE_REMAINING.value: FeatureEnum.GROUP_MIN_RESOURCE_REMAINING.value,
    }


    individual_features = [
        FeatureEnum.DYNAMIC_EARLIEST_START_DATE,
        FeatureEnum.DYNAMIC_EARLIEST_FINISH_DATE,
        FeatureEnum.DYNAMIC_LATEST_START_DATE,
        FeatureEnum.DYNAMIC_LATEST_FINISH_DATE,
        FeatureEnum.DYNMAIC_SLACK,
        FeatureEnum.TASK_DURATION,
        FeatureEnum.OPTIMISTIC_TASK_DURATION,
        FeatureEnum.PESSIMISTIC_TASK_DURATION,
        FeatureEnum.GREATEST_RANK_POSITIONAL_WEIGHT,
        FeatureEnum.GREATEST_RANK_POSITIONAL_WEIGHT_ALL,
        FeatureEnum.TOTAL_PREDECESSOR_COUNT,
        FeatureEnum.IMMEDIATE_PREDECESSOR_COUNT,
        FeatureEnum.TOTAL_SUCCESSOR_COUNT,
        FeatureEnum.IMMEDIATE_SUCCESSOR_COUNT,
        FeatureEnum.RESOURCE_REQUIRED,
        FeatureEnum.GREATEST_RESOURCE_DEMAND,
        FeatureEnum.AVG_RESOURCE_REQUIREMENT,
        FeatureEnum.MAX_RESOURCE_REQUIREMENT,
        FeatureEnum.MIN_RESOURCE_REQUIREMENT,
        FeatureEnum.DYNAMIC_AVG_RESOURCE_REMAINING,
        FeatureEnum.DYNAMIC_MAX_RESOURCE_REMAINING,
        FeatureEnum.DYNAMIC_MIN_RESOURCE_REMAINING,
        FeatureEnum.DYNAMIC_AVG_RESOURCE_CAPACITY,
        FeatureEnum.DYNAMIC_MAX_RESOURCE_CAPACITY,
        FeatureEnum.DYNAMIC_MIN_RESOURCE_CAPACITY,
    ]

    group_features = [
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
    ]

    def __init__(self, parameters: DictConfig, **kwargs):
        self.parameters: DictConfig = parameters

        # Initialize the simulator
        self.simulator = Simulator.get_simulator(
            simulator_type="group",
            eligible_option="ndelay",
            group_selection_type=parameters["gp"]["simulator"]["group_choose_option"],
            group_remove_subsets = parameters["gp"]["simulator"]["group_maximised"],
        )
        # Initialize the primitive set
        self.pset = deapgp.PrimitiveSet("main", 0)
        for feature in ReuseGP.individual_features:
            self.pset.addTerminal(
                self.simulator.feature_function_map[feature], feature.value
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
        # Create the full primitive set
        self.full_pset = deapgp.PrimitiveSet("main", 0)
        for feature in ReuseGP.group_features+ReuseGP.individual_features:
            self.full_pset.addTerminal(
                self.simulator.feature_function_map[feature], feature.value
            )
        self.full_pset.addPrimitive(add_operator, 2, name="add")
        self.full_pset.addPrimitive(sub_operator, 2, name="sub")
        self.full_pset.addPrimitive(mul_operator, 2, name="mul")
        self.full_pset.addPrimitive(protected_div_operator, 2, name="div")
        self.full_pset.addPrimitive(neg_operator, 1, name="neg")
        self.full_pset.addPrimitive(abs_operator, 1, name="abs")
        self.full_pset.addPrimitive(max_operator, 2, name="max")
        self.full_pset.addPrimitive(min_operator, 2, name="min")
        # create the terminal mapping
        self.terminal_object_map = {
            ind_terminal_name: self.full_pset.mapping[group_terminal]
            for ind_terminal_name, group_terminal in ReuseGP.terminal_name_map.items()
        }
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
        from dynamicRCPSP.gp.representation import factorgp

        creator.create(
            "Individual", factorgp.NonDelayFactorGP, fitness=creator.FitnessMin
        )
        # define individual generation method
        self.toolbox.register(
            "expr",
            factorgp.genHalfAndHalf,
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
        self.toolbox.register("compile", deapgp.compile, pset=self.full_pset)
        # evaluation function
        from dynamicRCPSP.evaluator import batch_evaluate_heuristic_reuse

        self.toolbox.register(
            "evaluate",
            batch_evaluate_heuristic_reuse,
            compile_func=self.toolbox.compile,
            simulator=self.simulator,
            normailized=True,
            terminal_mapping=self.terminal_object_map
        )
        # genetic operators
        self.toolbox.register("mate", factorgp.cxOnePoint)
        self.toolbox.register(
            "expr_mut",
            deapgp.genFull,
            min_=self.parameters.gp.mut_min_tree_depth,
            max_=self.parameters.gp.mut_max_tree_depth,
        )
        if parameters.gp.tree_mutation_only:
            self.toolbox.register(
                "mutate",
                factorgp.mutUniformTreeOnly,
                expr=self.toolbox.expr_mut,
                pset=self.pset,
            )
        else:
            self.toolbox.register(
                "mutate",
                factorgp.mutUniformTreeFactorHalf,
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
            factorgp.staticLimit(
                key=operator.attrgetter("height"),
                max_value=self.parameters.gp.max_program_depth,
            ),
        )
        self.toolbox.decorate(
            "mutate",
            factorgp.staticLimit(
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
        pop = self.toolbox.population(
            self.parameters.gp.population_size
        )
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
