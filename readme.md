# Genetic Programming Hyper-heuristics for solving multi-mode resource-constrained project scheduling problem

## Overview

This repository focuses on an algorithm for Genetic Programming that automatically designs heuristic rules for the multi-mode resource-constrained project scheduling problem.
Current research includes:
- Training heuristics based on activity group selection. This research was published in IEEE CEC 2025 and PRICAI 2025.
- Designing surrogate models for activity group selection heuristics to accelerate algorithm convergence. This research has been accepted by IEEE CEC 2026.

## Usage

Install the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```
discrete-optimization package is already included in the project. You don't need to install it separately.

Before run any code, please include the project root directory to the `PYTHONPATH`. For example, in Linux or MacOS, you can run:
```bash
export PYTHONPATH=$(pwd):$PYTHONPATH
```

The entry point is `dynamicRCPSP/VGPRunner.py`. A configuration file in `yaml` is required to run the algorithm. The configuration files is under `dynamicRCPSP/config/`

To run the knee-point multi-tree GP in PRICAI 2025, the command is 

```bash
python dynamicRCPSP/VGPRunner.py --config-name=GGP
```

To run the surrogate-assisted multi-tree GP in CEC2026, the command is 
```bash
python dynamicRCPSP/VGPRunner.py --config-name=surrogateGP
```

## Citation

```bibtex
@inproceedings{tian_genetic_2025,
    title = {Genetic {Programming} with {Activity} {Group} {Selection} for {Dynamic} {Multi}-mode {Resource}-{Constrained} {Project} {Scheduling} {Problems}},
    copyright = {https://doi.org/10.15223/policy-029},
    url = {https://ieeexplore.ieee.org/document/11042979/},
    doi = {10.1109/cec65147.2025.11042979},
    language = {en},
    urldate = {2025-07-10},
    booktitle = {2025 {IEEE} {Congress} on {Evolutionary} {Computation} ({CEC})},
    publisher = {IEEE},
    author = {Tian, Yuan and Mei, Yi and Zhang, Mengjie},
    month = jun,
    year = {2025},
    pages = {1--4},
}

@InProceedings{tian_scalable_2025,
author="Tian, Yuan
and Mei, Yi
and Zhang, Mengjie",
title="Scalable Knee-Point Guided Activity Group Selection in Multi-tree Genetic Programming for Dynamic Multi-Mode Project Scheduling",
booktitle="PRICAI 2025: Trends in Artificial Intelligence",
year="2026",
publisher="Springer Nature Singapore",
pages="576--592",
isbn="978-981-95-7081-2"
}

@misc{tian_surrogateGP_CEC2025,
      title={Surrogate-Assisted Genetic Programming with Rank-Based Phenotypic Characterisation for Dynamic Multi-Mode Project Scheduling}, 
      author={Yuan Tian and Yi Mei and Mengjie Zhang},
      year={2026},
      eprint={2603.16286},
      archivePrefix={arXiv},
      primaryClass={cs.NE},
      url={https://arxiv.org/abs/2603.16286}, 
}

```

## Acknowledgements

This code is developed based on the following projects:

- [DEAP](https://github.com/DEAP/deap)
- [discrete-optimization](https://github.com/airbus/discrete-optimization)

The benchmark dataset MMLIB is from [Operations Research and Scheduling (OR&amp;S) Research group](https://www.projectmanagement.ugent.be/research/project_scheduling/mmrcpsp) at Ghent University, Belgium.