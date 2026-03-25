import deap

from dynamicRCPSP.gp.representation.factorgp import NonDelayFactorGP
from dynamicRCPSP.problem.rcpsp_model import RCPSPModel
from dynamicRCPSP.problem.rcpsp_parser import parse_file
from dynamicRCPSP.evaluator import (
    single_evaluate_heuristic,
)
from dynamicRCPSP.algorithms.helper import GPHelper
from functools import partial

problem: RCPSPModel = parse_file(
    "/nesi/project/vuw03956/discrete_optimization/discrete_optimization_data/mm/MMLIB/self_defined_ver2.0/R4-1/0.8L/1/Pat1.rcp.emm"
)

# GPPPL
helper = GPHelper(simulator_type="immediate_break", eligible_option="ndelay")
pset = helper.pset
complie_func = partial(deap.gp.compile, pset=helper.pset)


tree = NonDelayFactorGP.from_string(
    "0.0 * add(min(div(min(min(min(task_duration, div(FTFN, avg_RReq)), abs(max(FTFN, div(pes_task_duration, task_duration)))), TSC), EF_d), div(div(min(min(min(div(pes_task_duration, task_duration), div(FTFN, avg_RReq)), TSC), opt_task_duration), min(div(FTFN, add(opt_task_duration, LS_d)), TSC)), EF_d)), neg(TSC))",
    pset,
)
_, solution = single_evaluate_heuristic(
    tree, problem, None, complie_func, helper.simulator
)
solution.plot_gantt_plotly(False).write_image("GPPL.svg")

# GPIP-F
helper = GPHelper(simulator_type="immediate_break", eligible_option="all")
pset = helper.pset
complie_func = partial(deap.gp.compile, pset=helper.pset)


tree = NonDelayFactorGP.from_string(
    "1.0 * mul(mul(mul(LF_d, TTW), TTW), max(add(add(LF_d, max(GRD, TTW)), max(PC, max(add(ES_d, abs(max_ResCap_d)), add(TPC, max(LF_d, LF_d))))), mul(abs(mul(RR, avg_RReq)), div(task_duration, min(div(EF_d, GRPW), LF_d)))))",
    pset,
)
_, solution = single_evaluate_heuristic(
    tree, problem, None, complie_func, helper.simulator
)
solution.plot_gantt_plotly(False).write_image("GPIP.svg")

# GPTP-F
helper = GPHelper(simulator_type="two_phase", eligible_option="all")
pset = helper.pset
complie_func = partial(deap.gp.compile, pset=helper.pset)


tree = NonDelayFactorGP.from_string(
    "1.0 * min(div(div(div(div(ES_d, TTW), sub(sub(TPC, max_RReq), max_RReq)), TTW), ES_d), add(add(max(add(sub(TTW, RR), sub(TPC, avg_RReq)), add(add(neg(TSC), max(avg_ResCap_d, mul(ES_d, SC))), add(neg(abs(TSC)), TTW))), add(neg(abs(TSC)), add(neg(abs(TSC)), max(div(GRD, avg_ResCap_d), mul(mul(ES_d, SC), SC))))), add(neg(abs(abs(TSC))), max(sub(TTW, RR), div(div(ES_d, TTW), sub(pes_task_duration, TPC))))))",
    pset,
)
_, solution = single_evaluate_heuristic(
    tree, problem, None, complie_func, helper.simulator
)
solution.plot_gantt_plotly(False).write_image("GPTP.svg")
