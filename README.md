# Stochastic energy-based framework for damage simulation of concrete structures

This repository contains the source code accompanying the paper:
Z. Wang and F. Biondini
"Stochastic energy-based framework for damage simulation of concrete structures"
Submitted to Engineering Structures.

# Structural Part — Code & Figures

Code and figures for the structural-scale extension of the stochastic energy-based
concrete damage model, where the fiber-level constitutive law is assembled through
section → beam-element levels into full RC/PC members and bridges. The analyses are
GPU-accelerated (PyCUDA) and MATLAB used for cross-checking.

## Contents

- **`*.cu`** — CUDA kernels for the GPU fiber-section computation (`fiber_section.cu` 2D, `fiber_section_3d.cu` 3D).

- **`rc_lehman_pier_*_cyclic_gpu.py`** — RC pier cyclic analysis (Lehman column), Figs. 4–5.
- **`rc_lehman_pier.m`** — MATLAB reference implementation of the same case.
- **`rc_T_girder_2d_cyclic_gpu.py`** — 2D RC T-girder cyclic analysis.
- **`pc_I_girder_cyclic_gpu.py`** — PC I-girder cyclic analysis (2D girders, Fig. 10).
- **`pc_beam_fatigue_modal_gpu.py`** — PC beam fatigue / damage / EI-breathing study, Figs. 6–8.
- **`pc_aashto_vbi_newmark_dynamic.py`** — vehicle–bridge interaction dynamic analysis of a PC girder bridge, Fig. 12.

- **`utils/`** — shared support code: concrete constitutive model and steel model, section
  discretization / Gauss-point generators, fiber-parameter generators and `.mat` files,
  GPU/composite/moving-load helpers, and the `plot_fig*.m` scripts that produce the figures.
- **`exp/`** — experimental data used for validation.
- **`results/`** — simulation outputs (and OpenSees/PyCUDA/MATLAB comparison files).
- **`figures/`** — generated figures.

## Usage

Run a driver script (`rc_*` / `pc_*`) to produce its simulation results into `results/`,
then run the matching `utils/plot_fig*.m` script to generate the figures. The Python
drivers require a CUDA-capable GPU (PyCUDA).
