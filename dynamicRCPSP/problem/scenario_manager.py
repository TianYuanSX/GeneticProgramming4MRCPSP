import pickle
import os
from dynamicRCPSP.problem.rcpsp_parser import parse_file
import typing


class ScenarioManager:
    def __init__(self, rootdir, type, distribution_type) -> None:
        # look up the directory and find the file ending with .mm
        instance_path = [
            file
            for file in os.listdir(os.path.join(rootdir, type))
            if file.endswith(".mm")
        ][0]
        self.instance = parse_file(os.path.join(rootdir, type, instance_path))
        self._distribution = pickle.load(
            open(os.path.join(rootdir, type, distribution_type + ".pkl"), "rb")
        )
        self._cur_sample_index = 0
        self.cur_sample = self._distribution[self._cur_sample_index]

    def rotate(self):
        self._cur_sample_index += 1
        self.cur_sample = self._distribution[self._cur_sample_index]


class BatchProvider:
    def get_bach(self) -> list[typing.Tuple]:
        raise NotImplementedError

    def rotate_batch(self):
        raise NotImplementedError


class TrainingBatchProvider(BatchProvider):

    def __init__(
        self, root_dir, scenario, distribution, instance_start_index: int = 1, instance_end_index: int = 4
    ) -> None:
        super().__init__()
        self.scenario = scenario
        self.distribution = distribution
        self.instance_sample_map: dict = {}
        self.cur_sample_index = 0
        self.max_sample_index = 999999

        for i in range(instance_start_index, instance_end_index + 1):
            instance_path = [
                file
                for file in os.listdir(os.path.join(root_dir, scenario, str(i)))
                if file.endswith(".mm") or file.endswith(".emm")
            ][0]
            instance = parse_file(
                os.path.join(root_dir, scenario, str(i), instance_path)
            )
            self.instance_sample_map[instance] = pickle.load(
                open(
                    os.path.join(root_dir, scenario, str(i), distribution + ".pkl"),
                    "rb",
                )
            )
            self.max_sample_index = min(
                self.max_sample_index, len(self.instance_sample_map[instance])
            )

    def get_bach(self) -> list[typing.Tuple]:
        if self.cur_sample_index + 1 > self.max_sample_index:
            raise ValueError("End of samples")
        return [
            (instance, duration_sample[self.cur_sample_index])
            for instance, duration_sample in self.instance_sample_map.items()
        ]

    def rotate_batch(self):
        if self.cur_sample_index + 1 > self.max_sample_index:
            raise ValueError("End of samples")
        self.cur_sample_index += 1

    def set_batch_index(self, index):
        if index > self.max_sample_index:
            raise ValueError("End of samples")
        self.cur_sample_index = index


class TestingBatchProvider(BatchProvider):

    def __init__(
        self,
        root_dir,
        scenario,
        distribution,
        instance_start_index=1,
        instance_end_index=5,
        sample_start_index=0,
        sample_end_index=51,
    ) -> None:
        self.scenario = scenario
        self.distribution = distribution
        self.instance_sample_map: dict = {}
        self.max_sample_index = 999999

        for i in range(instance_start_index, instance_end_index + 1):
            instance_path = [
                file
                for file in os.listdir(os.path.join(root_dir, scenario, str(i)))
                if file.endswith(".mm") or file.endswith(".emm")
            ][0]
            instance = parse_file(
                os.path.join(root_dir, scenario, str(i), instance_path)
            )
            self.instance_sample_map[instance] = pickle.load(
                open(
                    os.path.join(root_dir, scenario, str(i), distribution + ".pkl"),
                    "rb",
                )
            )
            self.max_sample_index = min(
                self.max_sample_index, len(self.instance_sample_map[instance])
            )
        for instance in self.instance_sample_map.keys():
            self.instance_sample_map[instance] = self.instance_sample_map[instance][
                sample_start_index:sample_end_index
            ]

    def get_bach(self) -> list[typing.Tuple]:
        return [
            (instance, sample)
            for instance, duration_samples in self.instance_sample_map.items()
            for sample in duration_samples
        ]

    def rotate_batch(self):
        pass

class StaticBatchProvider(BatchProvider):
    def __init__(self, root_dir, scenario, distribution, instance_start_index=1,instance_end_index=5,) -> None:
        self.scenario = scenario
        self.distribution = distribution
        self.instance_sample_map: dict = {}
        self.cur_sample_index = 0

        for i in range(instance_start_index, instance_end_index + 1):
            instance_path = [
                file
                for file in os.listdir(os.path.join(root_dir, scenario, str(i)))
                if file.endswith(".mm") or file.endswith(".emm")
            ][0]
            instance = parse_file(
                os.path.join(root_dir, scenario, str(i), instance_path)
            )
            self.instance_sample_map[instance] = [None]

    def get_bach(self) -> list[typing.Tuple]:
        return [
            (instance, duration_sample[self.cur_sample_index])
            for instance, duration_sample in self.instance_sample_map.items()
        ]

    def rotate_batch(self):
        pass


if __name__ == "__main__":
    root_dir = "./discrete_optimization_data/mm/MMLIB/scenarios/"
    provider = TestingBatchProvider(
        root_dir,
        "HH",
        "Uniform2",
        instance_start_index=1,
        instance_end_index=4,
        sample_start_index=52,
        sample_end_index=99,
    )
    training_provider = TrainingBatchProvider(
        root_dir, "HH", "Uniform2", instance_start_index=1, instance_end_index=4
    )
