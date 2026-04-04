# LPV-MPC for Lateral Control in Full-Scale Autonomous Racing

This repository contains the code for the paper **"LPV-MPC for Lateral Control in Full-Scale Autonomous Racing"**, accepted at **IEEE International Conference on Robotics and Automation (ICRA) 2026**.

A lightweight Python-based simulator implementing the LPV-MPC lateral controller presented in the paper.

**Python simulator**

![Lateral MPC simulation in Python](media/python_sim_lat_mpc.gif)

**Full-scale vehicle** (click for video)

[![Full-scale autonomous racing video](https://img.youtube.com/vi/HGja5UyIArY/0.jpg)](https://youtu.be/HGja5UyIArY)

## Project Structure

| File | Description |
|---|---|
| `2d_simulator.py` | Main simulation script with visualization |
| `mpc.py` | LPV-MPC model formulation and acados OCP settings |
| `mpc_controller.py` | MPC controller class (Frenet frame, track handling, solver interface) |
| `controllers.py` | PID and Pure Pursuit baseline controllers |
| `car_models.py` | Vehicle models (kinematic and dynamic bicycle models) |
| `racelines/` | Reference raceline data |

## Dependencies

- Python 3.8+
- [CasADi](https://web.casadi.org/) 3.6.7
- [acados](https://docs.acados.org/installation/)
- NumPy, SciPy, Matplotlib, Pandas

## Installation

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Install acados

Clone `acados` in your home directory:

```bash
git clone https://github.com/acados/acados.git
cd acados
git submodule update --recursive --init

mkdir -p build && cd build
cmake -DACADOS_WITH_QPOASES=ON ..
make install -j4
```

Add to your `~/.bashrc`:

```bash
export ACADOS_SOURCE_DIR=~/acados
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$ACADOS_SOURCE_DIR/lib
export PYTHONPATH=$PYTHONPATH:$ACADOS_SOURCE_DIR/interfaces/acados_template
```

Then run `source ~/.bashrc`.

## How to Run

```bash
python 2d_simulator.py
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{jardali2026lpvmpc,
  title     = {LPV-MPC for Lateral Control in Full-Scale Autonomous Racing},
  author    = {Jardali, Hassan and others},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2026}
}
```

## License

This project is provided for academic and research purposes.
