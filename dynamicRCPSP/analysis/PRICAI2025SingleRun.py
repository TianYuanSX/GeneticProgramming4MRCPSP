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
import time

problem: RCPSPModel = parse_file(
    "/home/tianyuan1/code/discrete_optimization/discrete_optimization_data/mm/MMLIB/self_defined_ver2.0/J200M2/R12-1/LL/1/Pat1.rcp.emm"
)

# # SGP
# helper = GPHelper(simulator_type="immediate_break", eligible_option="ndelay")
# pset = helper.pset
# complie_func = partial(deap.gp.compile, pset=helper.pset)


# tree = NonDelayFactorGP.from_string(
#     "0 * add(mul(neg(neg(add(avg_RReq, GRPW_all))), neg(min(min(add(avg_ResCap_d, ES_d), pes_task_duration), add(min_RRem_d, min_ResCap_d)))), min(add(add(sub(add(slack, min_RRem_d), mul(sub(pes_task_duration, LF_d), avg_ResCap_d)), sub(add(avg_ResCap_d, ES_d), mul(min(add(avg_ResCap_d, ES_d), pes_task_duration), avg_ResCap_d))), neg(abs(max(add(min_RRem_d, min_ResCap_d), add(avg_RReq, abs(avg_RReq)))))), neg(min(add(min_RRem_d, min_ResCap_d), add(sub(min(min_RReq, slack), neg(SC)), div(sub(SC, min_RReq), min(TPC, EF_d)))))))",
#     pset,
# )
# _, solution = single_evaluate_heuristic(
#     tree, problem, None, complie_func, helper.simulator
# )
# solution.plot_gantt_plotly(False).write_image("SGP.svg")

# # KGGP-all
# helper = GPHelper(
#     simulator_type="group",
#     eligible_option="ndelay",
#     group_selection_type="knee",
#     group_maximised=False,
# )
# pset = helper.pset
# complie_func = partial(deap.gp.compile, pset=helper.pset)


# tree = MultiPrimitiveTree.from_string(
#     {
#         "selection": "min(add(sub(div(div(min(sub(div(g_max_RRem_d, g_TPC), g_GRPW_all), sub(min(g_ES_d, g_avg_RReq), g_GRPW_all)), neg(min(g_GRD, g_max_RReq))), div(sub(max(g_task_duration, g_task_duration), sub(g_ES_d, g_min_RRem_d)), min(g_avg_RReq, sub(g_SC, max_ResCap_d)))), g_GRPW_all), min(g_min_RRem_d, sub(mul(add(sub(g_LF_d, g_GRPW_all), g_LF_d), min(g_min_RRem_d, g_GRD)), g_GRPW_all))), div(sub(g_LF_d, g_GRPW_all), abs(g_RR)))",
#         "ordering": "sub(mul(div(sub(mul(EF_d, EF_d), GRPW_all), GRD), sub(LS_d, min(neg(sub(add(GRPW_all, add(ES_d, ES_d)), SC)), min(div(ES_d, GRD), add(SC, div(ES_d, GRD)))))), add(GRPW_all, min_RRem_d))",
#     },
#     pset,
# )
# _, solution = single_evaluate_heuristic_multi_tree(
#     tree, problem, None, compile_func=complie_func, simulator=helper.simulator
# )
# solution.plot_gantt_plotly(False).write_image("KGGP_all.svg")

# KGGP-max
helper = GPHelper(
    simulator_type="group",
    eligible_option="ndelay",
    group_selection_type="knee_bb_all",
    # group_selection_type="knee",
    group_maximised=True,
)
pset = helper.pset
complie_func = partial(deap.gp.compile, pset=helper.pset)


tree = MultiPrimitiveTree.from_string(
    {
        "selection": "min(add(sub(div(div(min(sub(div(g_max_RRem_d, g_TPC), g_GRPW_all), sub(min(g_ES_d, g_avg_RReq), g_GRPW_all)), neg(min(g_GRD, g_max_RReq))), div(sub(max(g_task_duration, g_task_duration), sub(g_ES_d, g_min_RRem_d)), min(g_avg_RReq, sub(g_SC, max_ResCap_d)))), g_GRPW_all), min(g_min_RRem_d, sub(mul(add(sub(g_LF_d, g_GRPW_all), g_LF_d), min(g_min_RRem_d, g_GRD)), g_GRPW_all))), div(sub(g_LF_d, g_GRPW_all), abs(g_RR)))",
        "ordering": "TSC",
    },
    pset,
)
time_start = time.time()
_, solution = single_evaluate_heuristic_multi_tree(
    tree, problem, None, compile_func=complie_func, simulator=helper.simulator
)
time_end = time.time()
print("Time taken:", time_end - time_start)
print(_)
# solution.plot_gantt_plotly(False).write_image("KGGP_max.svg")
