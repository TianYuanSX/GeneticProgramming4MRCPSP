from typing import Dict, Any
from dynamicRCPSP.simulator.dynamic_simulator import DynamicSimulator



def test_dynamicSimulator()->Dict[str,Any]:
    pass
def test_parallelSimulator()->Dict[str,Any]:
    from yuantian.rcpsp_simulation import ParallelSimulator, FeatureEnum
    from functools import partial

    results = {}
    simulator = ParallelSimulator()
    priority_rule = simulator.feature_function_map[FeatureEnum("task_duration")]


if __name__ == '__main__':
    from yuantian.rcpsp_dataset import RCPSPDatabase
    from dynamicRCPSP.rcpsp_parser import parse_file
    files = RCPSPDatabase.get_all_MMLIB_PLUS_50_files()
    # files= files[:100]
    # files = [
    #     "discrete_optimization_data/mm//MMLIB//MMLIB50/J50106_3.mm"
    # ]
    instances = [parse_file(f) for f in files]

    from yuantian.rcpsp_simulation import ParallelSimulator, FeatureEnum
    from dynamicRCPSP.simulator.dynamic_simulator import DynamicSimulator
    from functools import partial
    results = {}
    for ins in instances:
        old_simulator = ParallelSimulator()
        old_priority_rule = old_simulator.feature_function_map[FeatureEnum("task_duration")]
        old_heuristic_func = partial(
            old_simulator.together,
            priority_func=old_priority_rule,
            mode_func=None,
            priority_extre="min",
            mode_extre="min",
        )
        new_simulator = DynamicSimulator()
        new_priority_rule = new_simulator.feature_function_map[FeatureEnum("task_duration")]
        new_heuristic_func = partial(
            new_simulator.choose,
            priority_func=new_priority_rule,
            mode_func=None,
            priority_extre="min",
            mode_extre="min",
        )
        old_sol = old_simulator.buildSolution(ins,old_heuristic_func)
        new_sol = new_simulator.buildSolution(ins,new_heuristic_func, ndelay_factor=0.0)
        old_makespan = old_sol.rcpsp_schedule[ins.sink_task]['end_time']
        new_makespan = new_sol.rcpsp_schedule[ins.sink_task]['end_time']
        print(f"Instance: {ins.file_path}, Old makespan: {old_makespan}, New makespan: {new_makespan}")
        if not old_makespan == new_makespan:
            diff_start_time = {}
            diff_end_time = {}
            for task in ins.tasks_list:
                old_start_time = old_sol.rcpsp_schedule[task]['start_time']
                old_end_time = old_sol.rcpsp_schedule[task]['end_time']
                new_start_time = new_sol.rcpsp_schedule[task]['start_time']
                new_end_time = new_sol.rcpsp_schedule[task]['end_time']
                if not old_start_time == new_start_time:
                    diff_start_time[task] = (old_start_time,new_start_time)
            print(f"Instance: {ins.file_path}, Different start time: {diff_start_time}")
            raise ValueError("Makespan not equal")
    