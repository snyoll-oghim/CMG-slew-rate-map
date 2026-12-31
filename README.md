# Slew-rate map of the constrained steering law for pyramid-type control moment gyros in rest-to-rest maneuvers

Code and data for the paper with this title: the Python code of the slew-rate map and of the Monte Carlo simulation, and the data of the figures and tables. The scripts of the example with three slews, of the additional checks, and of the figures are not included.

## Use

Python 3.12 was used. Run the commands from the top folder.

```
pip install -r requirements.txt
python code/t017_paper_data.py map --quick      # slew-rate map, 40 axes, 1 min
python code/t015_agility_demo.py --quick        # 2 sequences of 3 slews and an extra sequence, 7 min
python code/t017_paper_data.py map              # slew-rate map of the paper, 1000 axes, 8 min
python code/t015_agility_demo.py --full         # Monte Carlo simulation of the paper, about 7 h
```

The results are written to `results/`. The last two commands overwrite the data files listed below.

## Data

| Paper | File |
|---|---|
| Fig. 2 | `results/data/20261216_t020_reach_section.npz` |
| Fig. 3 | `results/data/v5j_envelope_20000_fixed.npz` |
| Fig. 4 | `results/data/20261212_t017_map.csv`, `20261212_t017_map_summary.txt` |
| Figs. 5 and 6 | `results/data/20261230_t023_histories.npz`, `20261230_t023_slews.csv`, `20261230_t023_summary.txt`, `20261230_t023_uniform.json`, `20261230_t023_single_modes.csv` |
| Fig. 7 | `results/data/20261230_t024_histories.npz`, `20261230_t024_slews.csv`, `20261230_t024_summary.txt`, `20261230_t024_gsr_reoriented.csv` |
| Table 2 | `results/data/20261211_t016_maneuvers.csv`, `20261211_t016_summary.txt` |

`results/data/20261129_v8_sphere_null.npz` is an input of the simulation (radii of SR + null on 40000 directions).

In the files of Figs. 5 and 6, slews 1-3 of the paper are slews 4-6 of sequence 51 of the Monte Carlo simulation. `method` is `map`, `uniform`, or `single` (mode M1) without inertia error, and `map_margin1` or `map_margins` with inertia error. The arrays of the `.npz` file are named `<method>_slew<number>_<quantity>`: time `t` in s from the start of slew 4 with the same method (each method has its own clock), attitude error to the target `error_deg`, momentum `momentum` and its limit `cap` in units of the rotor momentum, torque error in N m, gimbal angles `delta` in rad, and largest gimbal rate `rate` in rad/s. The column `mode` is the mode nearest to the slew direction, also in the rows of `single`, which uses M1. `20261230_t023_single_modes.csv` repeats the slews without inertia error with only one mode.

The files of Fig. 7 have the same form and hold the same three slews with inertia error. There `method` is `map`, `sr_null`, or `gsr`, and `end_family_distance` is the distance from the zero-momentum line at the end of the slew in rad. `20261230_t024_gsr_reoriented.csv` holds the slews with GSR when each slew starts with the reorientation of the Map.

In `20261211_t016_maneuvers.csv` the column `arm` names the method: `M` is the Map, `A` Uniform, `B` SR + null, and `C_eq` GSR. The other names are not in the tables of the paper. Table 2 uses the rows whose `scenario` is `monte_carlo`; the `representative` rows are an extra sequence. For SR + null, `sat_time_s` also counts the null motion (45 slews); the table gives the one slew in which the rates that produce torque reached the limit.

`T_settle` is the settling time of a slew in s, including the gimbal reorientation; `max_torque_error` is in N m; `cap` and `radius` are in units of the rotor momentum.

## Code

`code/t015_agility_demo.py` holds the slew planner and the closed-loop simulation, and `code/t017_paper_data.py` the slew-rate map. The other files are modules that these two import. Units and assumptions are given at the top of each file.

## License

Code (`.py` files): MIT, see `LICENSE`. Data (the other files in `results/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
