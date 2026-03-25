"""
用于计算每个 generation 的特征选择结果
读取一个日志文件，对每个 generation 的种群进行特征选择，并将结果保存到新的日志文件中
常量参数：
- 日志文件所在目录 LOG_DIR
- 新日志文件保存目录 NEW_LOG_DIR
- 数据集目录 DATASET_DIR
- FEATURE_SELECTION_METHOD: 特征选择方法（occurrence, contribution_vote, contribution_ind）
变量参数：
- top_n: 每个 generation 中选择的前 n 个个体
- OS: 资源约束类型
- file_index: 日志文件索引
"""

import os
import json
import deap
from deap.base import Fitness
from dynamicRCPSP.gp.representation.multitreegp import MultiPrimitiveTree
from dynamicRCPSP.evaluator import batch_evaluate_heuristic_multi_tree
from dynamicRCPSP.algorithms.feature_selection_GP import (
    GroupMultiTreeGP as GP_algorithm,
)
from functools import partial
import pandas as pd
from omegaconf import DictConfig, OmegaConf
import pandas as pd

import sys

top_n = sys.argv[-3]
OS = sys.argv[-2]
file_index = sys.argv[-1]
FEATURE_SELECTION_METHOD = "contribution_vote"  # occurrence or contribution_vote or contribution_ind

LOG_DIR = r"/nesi/project/vuw03956/discrete_optimization/result/J200M3-gen100/two_stage_FSGP-contribution-constant_replacement/R12-1"
NEW_LOG_DIR = rf"/nesi/project/vuw03956/discrete_optimization/feature_selection_analysis/{FEATURE_SELECTION_METHOD}-top{top_n}/R12-1"
DATASET_DIR = r"/nesi/project/vuw03956/discrete_optimization/discrete_optimization_data/mm/MMLIB/self_defined_ver2.0/J200M3/R12-1"

# instance provider
from dynamicRCPSP.problem.scenario_manager import TrainingBatchProvider

training_set_provider = TrainingBatchProvider(
    DATASET_DIR,
    OS,
    "Uniform",
    instance_start_index=1,
    instance_end_index=5,
)
# go to the same batch


# KGGP-max
cfg = OmegaConf.load(
    r"/nesi/project/vuw03956/discrete_optimization/dynamicRCPSP/config/FSGP.yaml"
)
OmegaConf.set_struct(cfg, False)
cfg.gp.update(cfg.gp.parameters_group[cfg.gp.mode])
helper = GP_algorithm(cfg)
pset = helper.pset
compile_func = partial(deap.gp.compile, pset=helper.pset["all"])
evaluate_func = partial(
    batch_evaluate_heuristic_multi_tree,
    compile_func=compile_func,
    simulator=helper.simulator,
    normailized=True,
)


# sort the population by fitness and then by size
def select_top_n(pop, n):
    # 先排序：fitness 升序，tree_size 升序（假设 fitness 越小越好）
    sorted_individuals = sorted(
        pop,
        key=lambda ind: (
            ind.fitness.values[0],
            len(ind["selection"]) + len(ind["ordering"]),
        ),
    )

    # 用一个 dict 记录每个 fitness 对应的最小 tree_size 个体
    fitness_dict = {}
    for ind in sorted_individuals:
        if ind.fitness.values[0] not in fitness_dict:
            fitness_dict[ind.fitness.values[0]] = (
                ind  # 只记录第一个（tree_size 最小的）
            )

    # 按 fitness 排序后的前 n 个唯一 fitness 个体
    return list(fitness_dict.values())[:n]


Fitness.weights = (-1.0,)

LOGGER = []

filepath = os.path.join(LOG_DIR, OS, f"{file_index}.json")
with open(filepath, "r") as file:
    print(f"Processing file: {filepath}")
    data = json.load(file)
    # Process the JSON data here
    # Load the population
    # Apply feature selection in each generation
    population_df = pd.DataFrame(data["population"])
    data = {}
    data["selected_features_log"] = []
    max_gen = population_df["gen"].max()
    for gen in range(0, 51, 5):
        print(f"Processing generation: {gen}")
        current_gen_population_df = population_df[population_df["gen"] == gen]
        population = []
        for _, entry in current_gen_population_df.iterrows():
            individual = MultiPrimitiveTree.from_string(entry["tree"], pset=pset['all'])
            individual.fitness = Fitness((entry["training_fitness"],))
            population.append(individual)
        sorted_pop = select_top_n(population[:500], int(top_n))
        # Perform feature selection
        if FEATURE_SELECTION_METHOD == "occurrence":
            from dynamicRCPSP.gp.two_stage_FSGP import occurrence_feature_selection

            selected_features = occurrence_feature_selection(sorted_pop, pset["all"])
        elif FEATURE_SELECTION_METHOD == "contribution_vote":
            from dynamicRCPSP.gp.two_stage_FSGP import (
                contribution_vote_feature_selection,
            )

            training_set_provider.set_batch_index(gen)
            selected_features = contribution_vote_feature_selection(
                sorted_pop,
                pset,
                evaluate_func,
                training_set_provider,
                LOGGER
            )
        elif FEATURE_SELECTION_METHOD == "contribution_ind":
            from dynamicRCPSP.gp.two_stage_FSGP import (
                contribution_individual_feature_selection,
            )

            training_set_provider.set_batch_index(gen)
            selected_features = contribution_individual_feature_selection(
                sorted_pop,
                pset,
                evaluate_func,
                training_set_provider,
                LOGGER
            )
        
        # Save the selected features back to the JSON data
        data["selected_features_log"].append(
            {
                "gen": gen,
                "ordering": selected_features["ordering"],
                "selection": selected_features["selection"],
                "selected_individuals": [str(ind) for ind in sorted_pop]
            }
        )
    # Save the modified JSON data to a new file in the new directory
    new_filepath = os.path.join(NEW_LOG_DIR, OS, f"{file_index}.json")
    os.makedirs(os.path.dirname(new_filepath), exist_ok=True)
    with open(new_filepath, "w") as new_file:
        json.dump(data, new_file)
    with open(new_filepath.replace(".json", ".log"), "w") as log_file:
        json.dump(LOGGER, log_file)