import deap

from dynamicRCPSP.gp.representation.factorgp import NonDelayFactorGP
from dynamicRCPSP.gp.representation.multitreegp import MultiPrimitiveTree
from dynamicRCPSP.problem.rcpsp_model import RCPSPModel
from dynamicRCPSP.problem.rcpsp_parser import parse_file
from dynamicRCPSP.evaluator import (
    single_evaluate_heuristic_multi_tree,
    single_evaluate_heuristic,
)
from dynamicRCPSP.algorithms.helper import GPHelper
from functools import partial

# 记录每次做决策时，eligible的大小，knee point选择之后的size等数据
# 用KGGP-max为例子
# 遍历所有的scenario
# 每个scenario所有instance的一个sample

SCENARIOS = [
    # R_num, OS, instance_index, instance_name
    # ("4", "HL", 1, "Pat1"),
    # ("4", "ML", 1, "Pat1"),
    # ("4", "LL", 1, "Pat1"),
    ("8", "HL", 1, "Pat1"),
    ("8", "ML", 1, "Pat1"),
    ("8", "LL", 1, "Pat1"),
    ("12", "HL", 1, "Pat1"),
    ("12", "ML", 1, "Pat1"),
    ("12", "LL", 1, "Pat1"),
]

# Retrieve the best generation data from the file
import pandas as pd

generation_best = pd.read_parquet(
    "/home/tianyuan1/code/discrete_optimization/dynamicRCPSP/analysis/generation_best_data_J200M3.parquet"
)


# Compile setup
helper = GPHelper(
    simulator_type="group",
    eligible_option="ndelay",
    group_selection_type="knee_bb_all",
    group_maximised=True,
)
pset = helper.pset
complie_func = partial(deap.gp.compile, pset=helper.pset)

for scenario in SCENARIOS:
    # load individual
    tree_dict = eval(generation_best[
        (generation_best["OS"] == scenario[1])
        & (generation_best["R_num"] == int(scenario[0]))
        & (generation_best["algorithm"] == 'ordered_group-knee-False')
        & (generation_best["gen"] == 50)
    ].sort_values(by="test_fitness", ascending=True)['tree'].to_list()[0])
    GP_individual = MultiPrimitiveTree.from_string(
        tree_dict,
        pset,
    )
    # sovle instances under this scenario
    for i in range(1, 6):
        # load the problem instance
        problem: RCPSPModel = parse_file(
            rf"/home/tianyuan1/code/discrete_optimization/discrete_optimization_data/mm/MMLIB/self_defined_ver2.0/J200M3/R{scenario[0]}-1/{scenario[1]}/{i}/Pat{i}.rcp.emm"
        )
        # load the sample
        _, solution = single_evaluate_heuristic_multi_tree(
            GP_individual,
            problem,
            None,
            compile_func=complie_func,
            simulator=helper.simulator,
            log_dir=f"PRICAI2025/R{scenario[0]}-1/{scenario[1]}/{i}/",
        )

