# 此文件用于生成PRICAI2025的problem description
from dynamicRCPSP.problem.rcpsp_model import RCPSPModel
from dynamicRCPSP.problem.rcpsp_parser import parse_file
from dynamicRCPSP.problem.rcpsp_solution import RCPSPSolution


problem: RCPSPModel = parse_file(
    "/home/tianyuan1/code/discrete_optimization/discrete_optimization_data/mm/MMLIB/example/CEC2025.emm"
)

sequential_solution = RCPSPSolution(
    problem=problem,
    rcpsp_schedule={
        1:{
            "start_time": 0,
            "end_time": 0,
        },
        2:{
            "start_time": 0,
            "end_time": 6,
        },
        3:{
            "start_time": 0,
            "end_time": 5,
        },
        4:{
            "start_time": 5,
            "end_time": 9,
        },
        5:{
            "start_time": 9,
            "end_time": 13,
        },
        6:{
            "start_time": 13,
            "end_time": 16,
        },
        7:{
            "start_time": 16,
            "end_time": 18,
        },
        8:{
            "start_time": 18,
            "end_time": 18,
        }
    },
    rcpsp_modes= {
        1: 1,
        2: 1,
        3: 1,
        4: 1,
        5: 1,
        6: 1,
        7: 1,
        8: 1,
    }
)

from discrete_optimization.rcpsp.rcpsp_utils import plot_ressource_view
plot_ressource_view(problem, sequential_solution).savefig("seq.svg")

group_solution = RCPSPSolution(
    problem=problem,
    rcpsp_schedule={
        1:{
            "start_time": 0,
            "end_time": 0,
        },
        2:{
            "start_time": 0,
            "end_time": 6,
        },
        3:{
            "start_time": 0,
            "end_time": 5,
        },
        4:{
            "start_time": 5,
            "end_time": 9,
        },
        5:{
            "start_time": 9,
            "end_time": 14,
        },
        6:{
            "start_time": 9,
            "end_time": 13,
        },
        7:{
            "start_time": 14,
            "end_time": 16,
        },
        8:{
            "start_time": 16,
            "end_time": 16,
        }
    },
    rcpsp_modes= {
        1: 1,
        2: 1,
        3: 1,
        4: 1,
        5: 2,
        6: 2,
        7: 1,
        8: 1,
    }
)
plot_ressource_view(problem, group_solution).savefig("parallel.svg")