import sys
import deap

from dynamicRCPSP.gp.representation.factorgp import NonDelayFactorGP
from dynamicRCPSP.gp.representation.multitreegp import MultiPrimitiveTree
from dynamicRCPSP.problem.rcpsp_solution import RCPSPSolution
from dynamicRCPSP.problem.rcpsp_model import RCPSPModel
from dynamicRCPSP.problem.rcpsp_parser import parse_file
from dynamicRCPSP.evaluator import (
    single_evaluate_heuristic,
    single_evaluate_heuristic_multi_tree,
)
from dynamicRCPSP.algorithms.helper import GPHelper
from functools import partial

helper = GPHelper(simulator_type="immediate_break", eligible_option="all")
# helper = GPHelper(
#     simulator_type="group", group_selection_type="all", group_remove_subsets=True
# )
pset = helper.pset
complie_func = partial(deap.gp.compile, pset=helper.pset)

problem: RCPSPModel = parse_file("/home/tianyuan1/code/discrete_optimization/discrete_optimization_data/mm/MMLIB/example/EvoStar2025Slides/J7R1M2.emm")

tree = NonDelayFactorGP.from_string(
    "0 * ES",
    # GGP-max
    # "1.0 * div(div(neg(abs(avg_ResCap_d)), abs(mul(add(abs(g_min_RRem_d), abs(g_task_duration)), div(div(add(g_max_RRem_d, g_min_RReq), min(g_avg_RRem_d, g_task_duration)), min(g_avg_RRem_d, g_task_duration))))), max(div(neg(mul(abs(neg(abs(max_ResCap_d))), min(g_avg_RReq, g_EF_d))), max(mul(max(g_LF_d, g_EF_d), add(g_LS_d, add(g_LS_d, avg_ResCap_d))), div(mul(g_max_RRem_d, g_max_RReq), g_task_duration))), min(mul(mul(neg(abs(div(g_GRPW_all, g_TSC))), abs(div(g_GRPW_all, g_TSC))), abs(mul(abs(avg_ResCap_d), abs(avg_ResCap_d)))), min(sub(sub(mul(sub(g_EF_d, g_avg_RReq), neg(g_LS_d)), mul(mul(g_TSC, g_PC), neg(min_ResCap_d))), sub(abs(div(g_GRPW_all, g_TSC)), min(neg(g_GRD), neg(g_EF_d)))), div(add(g_max_RRem_d, g_min_RReq), min(g_avg_RRem_d, g_task_duration))))))",
    # SGP
    # "0 * max(mul(LS_d, add(max(GRD, mul(RR, LS_d)), sub(neg(GRPW), div(max_RReq, RR)))), add(add(neg(max(min_RRem_d, GRPW)), sub(GRD, sub(avg_RRem_d, avg_ResCap_d))), add(add(neg(abs(min_ResCap_d)), sub(sub(add(sub(GRD, opt_task_duration), GRD), div(max_RReq, RR)), sub(avg_RRem_d, avg_ResCap_d))), sub(abs(sub(sub(GRD, sub(avg_RRem_d, avg_ResCap_d)), avg_ResCap_d)), mul(LS_d, mul(min_ResCap_d, neg(mul(RR, LS_d))))))))",
    # "1.0 * max(min(sub(add(mul(abs(TPC), min(max_RReq, min_ResCap_d)), mul(mul(pes_task_duration, LS_d), max(min_RReq, max_RRem_d))), neg(add(sub(avg_ResCap_d, min_ResCap_d), min(min(TPC, min_RRem_d), min_ResCap_d)))), min(max_ResCap_d, min_ResCap_d)), add(mul(max(div(div(abs(LF_d), min(max_ResCap_d, min_ResCap_d)), min(TPC, min_RRem_d)), neg(LF_d)), div(div(div(sub(max(min_ResCap_d, PC), min_ResCap_d), sub(max(min_ResCap_d, PC), min_ResCap_d)), min(abs(LF_d), min_ResCap_d)), add(add(LS_d, LS_d), min(min(LS_d, min_ResCap_d), min_ResCap_d)))), LS_d))",
    pset,
)
_, solution=single_evaluate_heuristic(tree, problem, None, complie_func, helper.simulator)


from discrete_optimization.rcpsp.rcpsp_utils import plot_ressource_view
plot_ressource_view(problem, solution).savefig("active.pdf")