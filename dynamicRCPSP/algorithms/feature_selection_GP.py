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
from dynamicRCPSP.gp.representation import multitreegp
import deap.gp as deapgp
from deap.base import Toolbox, Fitness
from deap import creator, tools
from omegaconf import DictConfig


class GroupMultiTreeType(Enum):
    SELECTION = "selection"
    ORDERING = "ordering"


class GroupMultiTreeGP:

    def init_feature_set(parameters: DictConfig):
        match parameters["gp"]["simulator"]["group_choose_option"]:
            case "selected":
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
                        FeatureEnum.DYNAMIC_AVG_RESOURCE_CAPACITY,
                        FeatureEnum.DYNAMIC_MAX_RESOURCE_CAPACITY,
                        FeatureEnum.DYNAMIC_MIN_RESOURCE_CAPACITY,
                    ],
                }
            case "knee" | "knee_bb_max" | "knee_dfs_max" | "knee_bb_all":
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
            group_selection_type=parameters["gp"]["simulator"]["group_choose_option"],
            group_maximised=parameters["gp"]["simulator"]["group_maximised"],
        )
        # Initialize the primitive set
        self.pset = {
            GroupMultiTreeType.ORDERING.value: deapgp.PrimitiveSet("ordering", 0),
            GroupMultiTreeType.SELECTION.value: deapgp.PrimitiveSet("selection", 0),
            "all": deapgp.PrimitiveSet("all", 0),
        }
        for feature in GroupMultiTreeGP.init_feature_set(parameters)[
            GroupMultiTreeType.ORDERING.value
        ]:
            self.pset[GroupMultiTreeType.ORDERING.value].addTerminal(
                self.simulator.feature_function_map[feature], feature.value
            )
        for feature in GroupMultiTreeGP.init_feature_set(parameters)[
            GroupMultiTreeType.SELECTION.value
        ]:
            self.pset[GroupMultiTreeType.SELECTION.value].addTerminal(
                self.simulator.feature_function_map[feature], feature.value
            )

        # Add the operators to the primitive set
        for tree_type in GroupMultiTreeType:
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
        # 因为兼容性原因使用factorGP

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
        self.toolbox.register(
            "compile", deapgp.compile, pset=self.pset["all"]
        )  # selection 集合包含了所有的terminal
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
        from dynamicRCPSP.gp.two_stage_FSGP import mutBiased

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
                },
            ),
        )
        self.toolbox.decorate(
            "mutate",
            multitreegp.staticLimit(
                key=operator.attrgetter("height"),
                max_value={
                    GroupMultiTreeType.SELECTION.value: self.parameters.gp.max_program_depth,
                    GroupMultiTreeType.ORDERING.value: self.parameters.gp.max_program_depth,
                },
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

        # Population initialization
        pop = self.toolbox.population(self.parameters.gp.population_size)
        hof = RefreshHallOfFame(1)
        from dynamicRCPSP.gp.two_stage_FSGP import TwoStageFSGP

        start = time.time()
        # Stage 1
        pop, log = TwoStageFSGP(
            pop,
            self.toolbox,
            self.parameters.gp.crossover_rate,
            self.parameters.gp.mutation_rate,
            self.parameters.gp.elitism,
            self.parameters.gp.population_size,
            0,
            self.parameters.gp.stage_1_n_generations,
            training_set_provider,
            stats=mstats,
            halloffame=hof,
            verbose=True,
            skip_initial_evaluation=False,
            clearing=True,
            clearing_method = self.parameters.gp.clearing.method,
            clearing_radius = self.parameters.gp.clearing.radius,
            clearing_capacity = self.parameters.gp.clearing.capacity,
        )
        # sort the population by fitness and then by size
        def select_top_n(pop, n):
            # 先排序：fitness 升序，tree_size 升序（假设 fitness 越小越好）
            sorted_individuals = sorted(pop, key=lambda ind: (ind.fitness.values[0], len(ind['selection']) + len(ind['ordering'])))

            # 用一个 dict 记录每个 fitness 对应的最小 tree_size 个体
            fitness_dict = {}
            for ind in sorted_individuals:
                if ind.fitness.values[0] not in fitness_dict:
                    fitness_dict[ind.fitness.values[0]] = ind  # 只记录第一个（tree_size 最小的）

            # 按 fitness 排序后的前 n 个唯一 fitness 个体
            return list(fitness_dict.values())[:n]
        sorted_pop = select_top_n(pop, 20)

        # Feature selection and analysis
        if self.parameters.gp.feature_selection == "occurrence":
            from dynamicRCPSP.gp.two_stage_FSGP import occurrence_feature_selection

            selected_features = occurrence_feature_selection(
                sorted_pop,
                self.pset["all"],
            )
        elif self.parameters.gp.feature_selection == "contribution_vote":
            from dynamicRCPSP.gp.two_stage_FSGP import contribution_vote_feature_selection

            selected_features = contribution_vote_feature_selection(
                sorted_pop,
                self.pset,
                evaluate_func=self.toolbox.evaluate,
                instance_provider=training_set_provider,
            )
        elif self.parameters.gp.feature_selection == "contribution_ind":
            from dynamicRCPSP.gp.two_stage_FSGP import contribution_individual_feature_selection

            selected_features = contribution_individual_feature_selection(
                sorted_pop,
                self.pset,
                evaluate_func=self.toolbox.evaluate,
                instance_provider=training_set_provider,
            )

        # add the selected features to logbook
        log.chapters["selected_features"].extend([selected_features])
        
        # create a new primitive set with selected features
        self.pset["ordering"] = deapgp.PrimitiveSet("ordering", 0)
        self.pset["selection"] = deapgp.PrimitiveSet("selection", 0)
        # Add the operators to the primitive set
        for tree_type in GroupMultiTreeType:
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
        # Add the selected features to the primitive set
        for type in GroupMultiTreeType:
            for feature in selected_features[type.value]:
                self.pset[type.value].addTerminal(
                    self.simulator.feature_function_map[FeatureEnum(feature)],
                    name=FeatureEnum(feature).value,
                )
        # create new crossover and mutation operators
        self.toolbox.unregister("mate")
        self.toolbox.unregister("mutate")
        self.toolbox.unregister("expr")
        # genetic operators
        from dynamicRCPSP.gp.feature_informed_crossover import cxOnePointWeightedEPSMultiTree
        self.toolbox.register("mate", cxOnePointWeightedEPSMultiTree)
        # self.toolbox.register("mate",  multitreegp.cxOnePoint_type_wise_leaf_biased)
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

        from dynamicRCPSP.gp.two_stage_FSGP import mutBiased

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

        import operator

        self.toolbox.decorate(
            "mate",
            multitreegp.staticLimit(
                key=operator.attrgetter("height"),
                max_value={
                    GroupMultiTreeType.SELECTION.value: self.parameters.gp.max_program_depth,
                    GroupMultiTreeType.ORDERING.value: self.parameters.gp.max_program_depth,
                },
            ),
        )
        self.toolbox.decorate(
            "mutate",
            multitreegp.staticLimit(
                key=operator.attrgetter("height"),
                max_value={
                    GroupMultiTreeType.SELECTION.value: self.parameters.gp.max_program_depth,
                    GroupMultiTreeType.ORDERING.value: self.parameters.gp.max_program_depth,
                },
            ),
        )
        # do something with the last population in the first stage
        # just leave it or replace the unimportant features with constant 1
        from dynamicRCPSP.gp.two_stage_FSGP import (
            nothing_to_do_population_process,
            constant_value_replacement_population_process,
        )

        if self.parameters.gp.stage_two_init == "constant_replacement":
            features_to_be_replaced = {
                tree_type.value: list(
                    set(
                        [
                            terminal.value
                            for terminal in GroupMultiTreeGP.init_feature_set(
                                self.parameters
                            )[tree_type.value]
                        ]
                    )
                    - set(selected_features[tree_type.value])
                )
                for tree_type in GroupMultiTreeType
            }
            pop = constant_value_replacement_population_process(
                pop, features_to_be_replaced, self.pset["all"]
            )
        elif self.parameters.gp.stage_two_init == "nothing":
            pop = nothing_to_do_population_process(
                pop, self.pset["all"]
            )  # do nothing, just pass the population to the next stage
        # Stage 2
        pop, log = TwoStageFSGP(
            pop,
            self.toolbox,
            self.parameters.gp.crossover_rate,
            self.parameters.gp.mutation_rate,
            self.parameters.gp.elitism,
            self.parameters.gp.population_size,
            self.parameters.gp.stage_1_n_generations,
            self.parameters.gp.n_generations,
            training_set_provider,
            stats=mstats,
            halloffame=hof,
            verbose=True,
            skip_initial_evaluation=False,
            logbook=log,
            clearing=False,
            selected_features=selected_features,  
        )

        elapsed = time.time() - start
        # test the best individual on the test set
        if self.parameters.general.cpu_cores == 1:
            for entry in log.chapters["generation_best"]:
                ind = creator.Individual.from_string(entry["tree"], self.pset["all"])

                entry["test_fitness"] = self.toolbox.evaluate(
                    individual=ind, batch_provider=test_set_provider
                )[0]
        else:
            individuals = [
                creator.Individual.from_string(entry["tree"], self.pset["all"])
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
            "pset": {k: list(v.mapping.keys()) for k, v in self.pset.items()},
            "selected_features": log.chapters["selected_features"],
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
