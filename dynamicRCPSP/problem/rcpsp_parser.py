#  Copyright (c) 2022 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.

import os
from typing import Dict, Hashable, List, Optional, Union

from dynamicRCPSP.problem.rcpsp_model import RCPSPModel
from discrete_optimization.generic_rcpsp_tools.neighbor_builder import constraint_neigh
from yuantian.instance_indicator import ResourceFactor_NR


def parse_psplib(input_data: str) -> RCPSPModel:
    # parse the input
    lines = input_data.split("\n")

    # Retrieving section bounds
    horizon_ref_line_index = lines.index("RESOURCES") - 1

    prec_ref_line_index = lines.index("PRECEDENCE RELATIONS:")
    prec_start_line_index = prec_ref_line_index + 2
    try:
        duration_ref_line_index = lines.index("REQUESTS/DURATIONS:")
    except ValueError:  # Compatibility code for MMLIB
        duration_ref_line_index = lines.index("REQUESTS/DURATIONS")
    prec_end_line_index = duration_ref_line_index - 2
    duration_start_line_index = duration_ref_line_index + 3
    try:
        res_ref_line_index = lines.index("RESOURCEAVAILABILITIES:")
    except ValueError:  # Compatibility code for MMLIB
        res_ref_line_index = lines.index(" RESOURCE AVAILABILITIES ")
    duration_end_line_index = res_ref_line_index - 2
    res_start_line_index = res_ref_line_index + 1

    # Parsing horizon
    if horizon_ref_line_index == 0:
        horizon = None
    else:
        tmp = lines[horizon_ref_line_index].split()
        horizon = int(tmp[2])

    # Parsing resource information
    tmp1 = lines[res_start_line_index].split()
    tmp2 = lines[res_start_line_index + 1].split()
    resources: Dict[str, Union[int, List[int]]] = {
        str(tmp1[(i * 2)]) + str(tmp1[(i * 2) + 1]): int(tmp2[i])
        for i in range(len(tmp2))
    }
    renewable_resources = [
        name for name in list(resources.keys()) if name.startswith("R")
    ]
    non_renewable_resources = [
        name for name in list(resources.keys()) if name.startswith("N")
    ]
    n_resources = len(resources.keys())

    # Parsing precedence relationship
    successors: Dict[Hashable, List[Hashable]] = {}
    for i in range(prec_start_line_index, prec_end_line_index + 1):
        tmp = lines[i].split()
        task_id = int(tmp[0])
        n_successors = int(tmp[2])
        successors[task_id] = [int(x) for x in tmp[3 : (3 + n_successors)]]

    # Parsing mode and duration information
    mode_details: Dict[Hashable, Dict[int, Dict[str, int]]] = {}
    for i_line in range(duration_start_line_index, duration_end_line_index + 1):
        tmp = lines[i_line].split()
        if tmp[0].startswith("***"):  # Compatibility code for MMLIB
            break
        if len(tmp) == 3 + n_resources:
            task_id = int(tmp[0])
            mode_id = int(tmp[1])
            duration = int(tmp[2])
            resources_usage = [int(x) for x in tmp[3 : (3 + n_resources)]]
        else:
            mode_id = int(tmp[0])
            duration = int(tmp[1])
            resources_usage = [int(x) for x in tmp[2 : (3 + n_resources)]]

        if int(task_id) not in list(mode_details.keys()):
            mode_details[int(task_id)] = {}
        mode_details[int(task_id)][mode_id] = {}  # Dict[int, Dict[str, int]]
        mode_details[int(task_id)][mode_id]["duration"] = duration
        for i in range(n_resources):
            mode_details[int(task_id)][mode_id][list(resources.keys())[i]] = (
                resources_usage[i]
            )

    return RCPSPModel(
        resources=resources,
        renewable_resources_list=renewable_resources,
        non_renewable_resources_list=non_renewable_resources,
        mode_details=mode_details,
        successors=successors,
        horizon=horizon,
        horizon_multiplier=1,
        renewable_resource_only=True,
    )


def parse_estimated_mm(input_data: str) -> RCPSPModel:
    # parse the input
    lines = input_data.split("\n")

    # Retrieving section bounds
    horizon_ref_line_index = lines.index("RESOURCES") - 1

    prec_ref_line_index = lines.index("PRECEDENCE RELATIONS:")
    prec_start_line_index = prec_ref_line_index + 2
    try:
        duration_ref_line_index = lines.index("REQUESTS/DURATIONS:")
    except ValueError:  # Compatibility code for MMLIB
        duration_ref_line_index = lines.index("REQUESTS/DURATIONS")
    prec_end_line_index = duration_ref_line_index - 2
    duration_start_line_index = duration_ref_line_index + 3
    try:
        res_ref_line_index = lines.index("RESOURCEAVAILABILITIES:")
    except ValueError:  # Compatibility code for MMLIB
        res_ref_line_index = lines.index(" RESOURCE AVAILABILITIES ")
    duration_end_line_index = res_ref_line_index - 2
    res_start_line_index = res_ref_line_index + 1

    # Parsing horizon
    if horizon_ref_line_index == 0:
        horizon = None
    else:
        tmp = lines[horizon_ref_line_index].split()
        horizon = int(tmp[2])

    # Parsing resource information
    tmp1 = lines[res_start_line_index].split()
    tmp2 = lines[res_start_line_index + 1].split()
    resources: Dict[str, Union[int, List[int]]] = {
        str(tmp1[(i * 2)]) + str(tmp1[(i * 2) + 1]): int(tmp2[i])
        for i in range(len(tmp2))
    }
    renewable_resources = [
        name for name in list(resources.keys()) if name.startswith("R")
    ]
    non_renewable_resources = [
        name for name in list(resources.keys()) if name.startswith("N")
    ]
    n_resources = len(resources.keys())

    # Parsing precedence relationship
    successors: Dict[Hashable, List[Hashable]] = {}
    for i in range(prec_start_line_index, prec_end_line_index + 1):
        tmp = lines[i].split()
        task_id = int(tmp[0])
        n_successors = int(tmp[2])
        successors[task_id] = [int(x) for x in tmp[3 : (3 + n_successors)]]

    # Parsing mode and duration information
    mode_details: Dict[Hashable, Dict[int, Dict[str, int]]] = {}
    for i_line in range(duration_start_line_index, duration_end_line_index + 1):
        tmp = lines[i_line].split()
        if tmp[0].startswith("***"):  # Compatibility code for MMLIB
            break
        if len(tmp) == 5 + n_resources:
            task_id = int(tmp[0])
            mode_id = int(tmp[1])
            duration = int(tmp[2])
            optimistic_duration = int(tmp[3])
            pessimistic_duration = int(tmp[4])
            resources_request = [int(x) for x in tmp[5 : (5 + n_resources)]]
        else:
            mode_id = int(tmp[0])
            duration = int(tmp[1])
            optimistic_duration = int(tmp[2])
            pessimistic_duration = int(tmp[3])
            resources_request = [int(x) for x in tmp[4 : (4 + n_resources)]]

        if int(task_id) not in list(mode_details.keys()):
            mode_details[int(task_id)] = {}
        mode_details[int(task_id)][mode_id] = {}  # Dict[int, Dict[str, int]]
        mode_details[int(task_id)][mode_id]["duration"] = duration
        mode_details[int(task_id)][mode_id]["optimistic_duration"] = optimistic_duration
        mode_details[int(task_id)][mode_id][
            "pessimistic_duration"
        ] = pessimistic_duration
        for i in range(n_resources):
            mode_details[int(task_id)][mode_id][list(resources.keys())[i]] = (
                resources_request[i]
            )

    return RCPSPModel(
        resources=resources,
        renewable_resources_list=renewable_resources,
        non_renewable_resources_list=non_renewable_resources,
        mode_details=mode_details,
        successors=successors,
        horizon=horizon,
        horizon_multiplier=1,
        renewable_resource_only=True,
    )


def read_rcp_file(input_data: str) -> RCPSPModel:
    lines = input_data.split("\n")
    lines = [line.strip() for line in lines]
    cur = 0
    # Skip empty lines and find the number of activities and resources
    for line_number, line in enumerate(lines):
        if line != "":
            parts = line.split()
            num_activities = int(parts[0])
            num_resources = int(parts[1])
            cur = line_number + 1
            break
    renewable_resources = [f"R{i}" for i in range(1, num_resources + 1)]
    resource_availabilities = None
    # Skip empty lines and find the resource availabilities
    for line_number, line in enumerate(lines[cur:]):
        cur += 1
        if line != "":
            parts = line.split()
            resource_availabilities = {
                f"R{i+1}": int(parts[i]) for i in range(0, num_resources)
            }
            break
        else:
            continue
    # Skip empty lines to the activities
    for line_number, line in enumerate(lines[cur:]):
        if line == "":
            cur += 1
            continue
        else:
            break

    mode_details: Dict[Hashable, Dict[int, Dict[str, int]]] = {}
    successors: Dict[Hashable, List[Hashable]] = {}
    # Read activities
    # Each line contains the duration, resource requirements, and precedence relations
    # The first number is the duration, the next num_resources numbers are the resource requirements
    # The next number is the number of precedence relations, followed by the list of precedence relations
    # Activity starts from 1 and goes up to num_activities
    for act_id, line in enumerate(lines[cur:], start=1):
        if line == "":
            break
        parts = line.split()
        mode_details[act_id] = {1: {"duration": int(parts[0])}}
        for res_idx, usage in enumerate(parts[1 : num_resources + 1], 1):
            mode_details[act_id][1][f"R{res_idx}"] = int(usage)  # single mode rcp
        num_relations = int(parts[num_resources + 1])
        if num_relations > 0:
            successors[act_id] = [int(x) for x in parts[num_resources + 2 :]]
        else:
            successors[act_id] = []

    return RCPSPModel(
        resources=resource_availabilities,
        renewable_resources_list=renewable_resources,
        non_renewable_resources_list=[],
        mode_details=mode_details,
        successors=successors,
        horizon=None,
        horizon_multiplier=1,
    )


def parse_file(file_path: str) -> RCPSPModel:
    with open(file_path, "r", encoding="utf-8") as input_data_file:
        input_data = input_data_file.read()
        _, ext = os.path.splitext(file_path)
        match ext:
            case ".sm" | ".mm":
                rcpsp_model = parse_psplib(input_data)
            case ".emm":
                rcpsp_model = parse_estimated_mm(input_data)
            case ".rcp":
                rcpsp_model = read_rcp_file(input_data)
        rcpsp_model.file_path = file_path  # TODO: Fix later
        return rcpsp_model


def write_file(rcpsp_model: RCPSPModel, file_path: str) -> None:
    ESTIMATED_DURATION_ENABLED = True
    if ESTIMATED_DURATION_ENABLED:
        if not (
            "pessimistic_duration" in rcpsp_model.mode_details[2][1]
            and "optimistic_duration" in rcpsp_model.mode_details[2][1]
        ):
            raise ValueError("Estimated duration is not available in the model")

    COL_SEPARATOR = "\t"
    NEW_LINE = "\n"
    SECTION_LINE = (
        "************************************************************************\n"
    )
    HEADER_DIVIDER = (
        "------------------------------------------------------------------------\n"
    )
    from io import StringIO

    content = StringIO()
    # write project summary
    content.write(f"jobs  (incl. supersource/sink ):\t{rcpsp_model.n_jobs}\n")
    content.write(f"RESOURCES\n")
    n_Rres = len([res for res in rcpsp_model.resources_list if res.startswith("R")])
    n_Nres = len([res for res in rcpsp_model.resources_list if res.startswith("N")])
    content.write(f"- renewable                 : {n_Rres} R\n")
    content.write(f"- nonrenewable              : {n_Nres} N\n")
    content.write(f"- doubly constrained        : {0} D\n")
    content.write(SECTION_LINE)
    # Write precedence relations
    content.write("PRECEDENCE RELATIONS:\n")
    content.write("jobnr.    #modes  #successors   successors\n")  # headers
    for activity in rcpsp_model.tasks_list:
        content.write(
            COL_SEPARATOR.join(
                [
                    str(activity),  # activity id
                    str(len(rcpsp_model.mode_details[activity])),  # number of modes
                    str(len(rcpsp_model.successors[activity])),  # number of successors
                    "",  # just for formatting
                    " ".join([str(succ) for succ in rcpsp_model.successors[activity]]),
                ]
            )
            + "\n"
        )  # successors
    # Write requests/durations
    content.write(SECTION_LINE)
    content.write("REQUESTS/DURATIONS:\n")
    content.write(HEADER_DIVIDER)
    if ESTIMATED_DURATION_ENABLED:
        content.write(
            "jobnr.  mode  duration  optimistic_duration  pessimistic_duration  "
            + "  ".join([res for res in rcpsp_model.resources_list])
            + "\n"
        )
    else:
        content.write(
            "jobnr.  mode  duration  "
            + "  ".join([res for res in rcpsp_model.resources_list])
            + "\n"
        )
    for activity in rcpsp_model.tasks_list:
        for mode in rcpsp_model.mode_details[activity]:
            if mode == 1:
                if ESTIMATED_DURATION_ENABLED:
                    content.write(
                        COL_SEPARATOR.join(
                            [
                                str(activity),  # activity id
                                str(mode),  # mode id
                                str(
                                    rcpsp_model.mode_details[activity][mode]["duration"]
                                ),
                                str(
                                    rcpsp_model.mode_details[activity][mode][
                                        "optimistic_duration"
                                    ]
                                ),
                                str(
                                    rcpsp_model.mode_details[activity][mode][
                                        "pessimistic_duration"
                                    ]
                                ),
                                COL_SEPARATOR.join(
                                    [
                                        str(
                                            rcpsp_model.mode_details[activity][mode][
                                                res
                                            ]
                                        )
                                        for res in rcpsp_model.resources_list
                                    ]
                                ),
                            ]
                        )
                        + "\n"
                    )
                else:
                    content.write(
                        COL_SEPARATOR.join(
                            [
                                str(activity),  # activity id
                                str(mode),  # mode id
                                str(
                                    rcpsp_model.mode_details[activity][mode]["duration"]
                                ),
                                COL_SEPARATOR.join(
                                    [
                                        str(
                                            rcpsp_model.mode_details[activity][mode][
                                                res
                                            ]
                                        )
                                        for res in rcpsp_model.resources_list
                                    ]
                                ),
                            ]
                        )
                        + "\n"
                    )
            else:
                if ESTIMATED_DURATION_ENABLED:
                    content.write(
                        COL_SEPARATOR.join(
                            [
                                "",
                                str(mode),  # mode id
                                str(
                                    rcpsp_model.mode_details[activity][mode]["duration"]
                                ),
                                str(
                                    rcpsp_model.mode_details[activity][mode][
                                        "optimistic_duration"
                                    ]
                                ),
                                str(
                                    rcpsp_model.mode_details[activity][mode][
                                        "pessimistic_duration"
                                    ]
                                ),
                                COL_SEPARATOR.join(
                                    [
                                        str(
                                            rcpsp_model.mode_details[activity][mode][
                                                res
                                            ]
                                        )
                                        for res in rcpsp_model.resources_list
                                    ]
                                ),
                            ]
                        )
                        + "\n"
                    )
                else:
                    content.write(
                        COL_SEPARATOR.join(
                            [
                                "",
                                str(mode),  # mode id
                                str(
                                    rcpsp_model.mode_details[activity][mode]["duration"]
                                ),  # duration
                                COL_SEPARATOR.join(
                                    [
                                        str(
                                            rcpsp_model.mode_details[activity][mode][
                                                res
                                            ]
                                        )
                                        for res in rcpsp_model.resources_list
                                    ]
                                ),
                            ]
                        )
                        + "\n"
                    )
    # Write resource availabilities
    content.write(SECTION_LINE)
    content.write("RESOURCEAVAILABILITIES:\n")
    content.write(
        COL_SEPARATOR
        + COL_SEPARATOR.join(
            [res[0] + " " + res[1:] for res in rcpsp_model.resources_list]
        )
        + "\n"
    )
    content.write(
        COL_SEPARATOR
        + COL_SEPARATOR.join(
            [str(rcpsp_model.resources[res]) for res in rcpsp_model.resources_list]
        )
        + "\n"
    )
    # end of file
    content.write(SECTION_LINE)
    with open(file_path, "w", encoding="utf-8") as output_data_file:
        output_data_file.write(content.getvalue())
        content.close()


if __name__ == "__main__":
    model = parse_file("discrete_optimization_data/mm/MMLIB/self_defined_ver2.0/MM/1/Pat1.rcp.emm")
    # fig=model.plot_peak_resource_view()
    # fig.savefig("Self_MM_1.png")

