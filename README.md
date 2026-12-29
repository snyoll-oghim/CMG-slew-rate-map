# Slew-rate map of the constrained steering law for pyramid-type control moment gyros in rest-to-rest maneuvers

Code and data for the paper with this title: the Python code of the slew-rate map and of the Monte Carlo simulation, and the data of the figures and tables. The scripts that draw the figures and those of the additional checks are not included.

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
| Fig. 5 | `results/data/20261212_t017_map.csv`, `20261212_t017_map_summary.txt` |
| Fig. 6 | `results/data/20261216_t020_seq14_histories.npz`, `20261216_t020_seq14_maneuvers.csv` |
| Fig. 7, Table 3 | `results/data/20261211_t016_maneuvers.csv`, `20261211_t016_summary.txt` |
| Table 4 | `results/data/20261228_t021_b1_maneuvers.csv`, `20261228_t021_b1_summary.txt` |

`results/data/20261129_v8_sphere_null.npz` is an input of the simulation (radii of SR + null on 40000 directions). Fig. 4 is computed with the planner for one axis of the map.

The column `arm` names the method: `M` is the Map, `M_max` the Map with the larger member, `A` Uniform, `B` SR + null, `C_eq` GSR with the reference of the Map, and `C` GSR with the envelope reference. `B_eq`, `CR`, and `CR_eq` are not in the tables of the paper. Table 3 uses the rows whose `scenario` is `monte_carlo`; the `representative` rows are an extra sequence. `T_settle` is the settling time of a slew in s, including the gimbal reorientation; `max_torque_error` is in N m; `cap` and `radius` are in units of the rotor momentum.

## Code

`code/t015_agility_demo.py` holds the slew planner and the closed-loop simulation, and `code/t017_paper_data.py` the slew-rate map. The other files are modules that these two import. Units and assumptions are given at the top of each file.

## License

Code (`.py` files): MIT, see `LICENSE`. Data (the other files in `results/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
