from __future__ import annotations
from typing import TYPE_CHECKING
from typing import List, Dict, Hashable, Optional, Any
from copy import deepcopy
import numpy as np


if TYPE_CHECKING:
    from dynamicRCPSP.problem.rcpsp_model import RCPSPModel


class RCPSPSolution:
    """Solution to RCPSPModel problems.

    Attributes:
        problem: RCPSP problem for which this is a solution
        rcpsp_permutation: Tasks permutation.
        rcpsp_schedule: Tasks schedule. ( task -> "start_time" or "end_time" -> time)
            Potentially only partial if not feasible with given permutation, or for aggregated models.
        rcpsp_modes: Mode used for each task. Same order as `problem.tasks_list_non_dummy`.
        rcpsp_schedule_feasible: False if schedule generation from permutation failed, True else.
        standardised_permutation: Permutation deduced uniquely from schedule.
            Can be different from `rcpsp_permutation` as different permutations can lead to same schedule.
        fast: boolean indicating if we us the fast functions to generate schedule from permutation.

    Args:
        problem: RCPSP problem for which this is a solution
        rcpsp_permutation: Tasks permutation.
            If given and schedule not given, used to reconstruct the schedule.
            if not given, deduced from schedule.
            If not given and schedule not given, it is set to `problem.fixed_permutation`
        rcpsp_schedule: Tasks schedule. ( task -> "start_time" or "end_time" -> time)
            If given used to construct `standardised_permutation`.
            If given and `rcpsp_permutation` not given, used to construct `rcpsp_permutation`.
            If given and `rcpsp_permutation` given, no consistency check.
            If not given, deduced from `rcpsp_permutation` if possible.
            If not possible, `rcpsp_schedule_feasible` set to False and
            `rcpsp_schedule` set to a partially filled schedule.
            In case of `Aggreg_RCPSPModel`, kept empty.
        rcpsp_modes: Mode used for each task. Same order as `problem.tasks_list_non_dummy`.
            If not given we use `problem.fixed_modes` if existing, else 1 for each task.
        rcpsp_schedule_feasible: True if a schedule can be deduced from permutation.
            False if it leads to incoherency preventing a schedule generation.
            Recomputed when schedule is (re)computed from permutation.
        standardised_permutation: Permutation deduced uniquely from schedule. If given, not recomputed.
            Can be different from `rcpsp_permutation` as different permutations can lead to same schedule.
        fast: boolean indicating if we us the fast functions to generate schedule from permutation.

    """

    def __init__(
        self,
        problem: "RCPSPModel",
        rcpsp_permutation: Optional[List[int]] = None,
        rcpsp_schedule: Optional[Dict[Hashable, Dict[str, int]]] = None,
        rcpsp_modes: Optional[Dict[int, int]] = None,
        rcpsp_actual_duration: Optional[np.array] = None,
        rcpsp_schedule_feasible: bool = True,
        standardised_permutation: Optional[List[int]] = None,
        resource_avail_in_time: Optional[np.array] = None,
    ):
        self.problem = problem
        self.rcpsp_schedule_feasible = rcpsp_schedule_feasible

        self.rcpsp_modes: List[int]
        self.rcpsp_schedule: Dict[Hashable, Dict[str, int]]
        self.rcpsp_permutation: List[int]
        self.standardised_permutation: List[int]

        # init rcpsp_modes
        if rcpsp_modes is None:
            if self.problem.fixed_modes is not None:
                self.rcpsp_modes = self.problem.fixed_modes
            else:
                self.rcpsp_modes = {i: 1 for i in self.problem.tasks_list}
        else:
            self.rcpsp_modes = rcpsp_modes

        # init rcpsp_actual_duration
        if rcpsp_actual_duration is None:
            self.rcpsp_actual_duration = self.problem.mode_duration_matrix
        else:
            self.rcpsp_actual_duration = rcpsp_actual_duration

        # init rcpsp_permutation
        if rcpsp_permutation is None:
            if rcpsp_schedule is None:
                if self.problem.fixed_permutation is not None:
                    self.rcpsp_permutation = self.problem.fixed_permutation
                else:
                    raise ValueError(
                        "rcpsp_permutation and rcpsp_schedule can be None together "
                        "only if problem.fixed_permutation is not None"
                    )
            else:
                self.rcpsp_schedule = rcpsp_schedule
                standardised_permutation = self.generate_permutation_from_schedule()
                self.rcpsp_permutation = deepcopy(standardised_permutation)
        else:
            self.rcpsp_permutation = rcpsp_permutation

        # init rcpsp_schedule
        if rcpsp_schedule is None:
            self.generate_schedule_from_permutation_serial_sgs(do_fast=self.fast)
        else:
            self.rcpsp_schedule = rcpsp_schedule

        # init standardised_permutation
        if standardised_permutation is None:
            self.standardised_permutation = self.generate_permutation_from_schedule()
        else:
            self.standardised_permutation = standardised_permutation

        # schedule already computed (prevent issues with __setattr__ hack)
        self._schedule_to_recompute = False
        # init resource usage, used for solution visualization
        self.resource_avail_in_time = resource_avail_in_time

    def change_problem(self, new_problem: "RCPSPModel") -> None:  # type: ignore
        # set problem
        self.problem = new_problem
        # recompute schedule and standardised permutation with respect to the new problem
        self.generate_schedule_from_permutation_serial_sgs(do_fast=self.fast)
        self.standardised_permutation = self.generate_permutation_from_schedule()

    def __setattr__(self, key: str, value: Any) -> None:
        super.__setattr__(self, key, value)
        if key == "rcpsp_permutation":
            self._schedule_to_recompute = True

    def copy(self) -> "RCPSPSolution":
        return RCPSPSolution(
            problem=self.problem,
            rcpsp_permutation=deepcopy(self.rcpsp_permutation),
            rcpsp_modes=deepcopy(self.rcpsp_modes),
            rcpsp_schedule=deepcopy(self.rcpsp_schedule),
            rcpsp_schedule_feasible=self.rcpsp_schedule_feasible,
            standardised_permutation=self.standardised_permutation,
            fast=self.fast,
        )

    def lazy_copy(self) -> "RCPSPSolution":
        return RCPSPSolution(
            problem=self.problem,
            rcpsp_permutation=self.rcpsp_permutation,
            rcpsp_modes=self.rcpsp_modes,
            rcpsp_schedule=self.rcpsp_schedule,
            rcpsp_schedule_feasible=self.rcpsp_schedule_feasible,
            standardised_permutation=self.standardised_permutation,
            fast=self.fast,
        )

    def __str__(self) -> str:
        if self.rcpsp_schedule is None:
            sched_str = "None"
        else:
            sched_str = str(self.rcpsp_schedule)
        val = "RCPSP solution (rcpsp_schedule): " + sched_str
        return val

    def generate_permutation_from_schedule(self) -> List[int]:
        sorted_task = [
            self.problem.index_task_non_dummy[i]
            for i in sorted(
                self.rcpsp_schedule, key=lambda x: self.rcpsp_schedule[x]["start_time"]
            )
            if i in self.problem.index_task_non_dummy
        ]
        return sorted_task

    def get_max_end_time(self) -> int:
        return max([self.get_end_time(x) for x in self.rcpsp_schedule])

    def get_start_time(self, task: Hashable) -> int:
        return self.rcpsp_schedule[task]["start_time"]

    def get_end_time(self, task: Hashable) -> int:
        return self.rcpsp_schedule[task]["end_time"]

    def get_start_times_list(self, task: Hashable) -> List[int]:
        return [self.get_start_time(task)]

    def get_end_times_list(self, task: Hashable) -> List[int]:
        return [self.get_end_time(task)]

    def get_active_time(self, task: Hashable) -> List[int]:
        return list(range(self.get_start_time(task), self.get_end_time(task)))

    def __hash__(self) -> int:
        return hash((tuple(self.rcpsp_permutation), tuple(self.rcpsp_modes)))

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, RCPSPSolution)
            and self.rcpsp_permutation == other.rcpsp_permutation
            and self.rcpsp_modes == other.rcpsp_modes
        )

    def write_file(self, file_path: str) -> None:
        from io import StringIO

        buffer = StringIO()
        buffer.write("INSTANCE_FILE = {}\n".format(self.problem.file_path))
        buffer.write(
            "Makespan = {}\n".format(
                self.rcpsp_schedule[self.problem.tasks_list[-1]]["end_time"]
            )
        )
        buffer.write("Task Mode Start End\n")
        for task in self.problem.tasks_list:
            buffer.write(
                "{}\t{}\t{}\t{}\n".format(
                    task,
                    self.rcpsp_modes[task],
                    self.rcpsp_schedule[task]["start_time"],
                    self.rcpsp_schedule[task]["end_time"],
                )
            )
        with open(file_path, "w") as file:
            file.write(buffer.getvalue())

    def to_dataframe(self) -> "pd.DataFrame":
        import pandas as pd

        data = []
        for task in self.problem.tasks_list_non_dummy:
            data.append(
                {
                    "Task": task,
                    "Mode": self.rcpsp_modes[task],
                    "Start": self.rcpsp_schedule[task]["start_time"],
                    "Duration": self.rcpsp_schedule[task]["end_time"]
                    - self.rcpsp_schedule[task]["start_time"],
                    "End": self.rcpsp_schedule[task]["end_time"],
                    "Predecessors": str(self.problem.predecessors[task]),
                    "Successors": str(self.problem.successors[task]),
                }
            )
        return pd.DataFrame(data)

    def plot_gantt_plotly(self, draw_resource_usage=False) -> "go.Figure":
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        mode_colors = {1: "green", 2: "yellow", 3: "orange"}

        if self.resource_avail_in_time is not None and draw_resource_usage:
            number_of_resources = self.problem.number_of_resources
            assert (
                self.resource_avail_in_time.shape[0] == number_of_resources
            ), f"Resource availability matrix should have {number_of_resources} columns, but has {self.resource_avail_in_time.shape[1]}"
        else:
            draw_resource_usage = False

        # 创建绘图
        if draw_resource_usage:
            fig = make_subplots(
                rows=number_of_resources + 1,
                cols=1,
                shared_yaxes=False,
                shared_xaxes=True,
                row_heights=[4] + [1] * number_of_resources,
                vertical_spacing=0.02,
            )
        else:
            fig = make_subplots(rows=1, cols=1, shared_yaxes=False, shared_xaxes=True)

        for _, row in self.to_dataframe().iterrows():
            fig.add_trace(
                go.Bar(
                    y=[row["Task"]],  # 单个任务
                    x=[row["Duration"]],  # 持续时间
                    base=[row["Start"]],  # 起点设为开始时间
                    orientation="h",  # 横向条形图
                    marker=dict(color=mode_colors[row["Mode"]]),  # 根据模式设定颜色
                    text=f"{row['Task']}-{row['Mode']}",
                    textposition="inside",  # 文本在 bar 内部
                    insidetextanchor="start",  # 让文本靠左对齐
                    name=f"{row['Mode']}",  # 图例显示模式
                    hoverinfo="text",  # 确保 hovertemplate 被使用
                    hovertemplate=f"Task: {row['Task']}<br>Start Time: {row['Start']}<br>End Time: {row['End']}<br>Duration: {row['Duration']}<br>Mode: {row['Mode']}<br>Predecessors: {row['Predecessors']}<br>Successors: {row['Successors']}",
                ),
                row=1,
                col=1,
            )
        # 获取最后一个活动的结束时间
        makespan = self.rcpsp_schedule[self.problem.tasks_list[-1]]["end_time"]

        # 添加竖直的虚线表示makespan
        fig.add_shape(
            type="line",
            x0=makespan,
            y0=0,
            x1=makespan,
            y1=1,
            xref="x1",
            yref="paper",
            line=dict(color="red", width=2, dash="dash"),
        )

        # 添加文本标签显示makespan
        fig.add_annotation(
            x=makespan,
            y=1,
            xref="x1",
            yref="paper",
            text=f"Makespan={makespan}",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font=dict(color="red", size=12),
        )
        # 美化图表
        if draw_resource_usage:
            fig.update_layout(
                title="Solution Visualization",
                showlegend=False,
                height=800 + 200 * self.problem.number_of_resources,
                width=1024,
            )
        else:
            fig.update_layout(
                title="Solution Visualization", showlegend=False, height=800, width=1200
            )
        fig.update_xaxes(title_text="Time", row=1, col=1, range=[0, makespan + 10])
        fig.update_yaxes(title_text="Task", row=1, col=1)
        # 绘制资源使用情况
        if draw_resource_usage:
            for i in range(number_of_resources):
                fig.add_trace(
                    go.Bar(
                        x=np.arange(makespan),
                        y=self.resource_avail_in_time[i, :],
                        # mode="lines",
                        name=f"Resource {i}",
                    ),
                    row=i + 2,
                    col=1,
                )
                fig.update_yaxes(title_text=f"Resource {i+1}", row=i + 2, col=1)
                fig.update_xaxes(
                    title_text="Time", row=i + 2, col=1, range=[0, makespan + 10]
                )
        return fig
