# final_model - template simulator for the final report

Event-driven simulator that follows the project template (shared edge GPU with Poisson background jobs, K_E reservations,
retries, service-time variation, incumbent reservation guard, five methods, confidence-screened decision tree).
The midterm simulator in `calibrated_model/` is unchanged.
Parameters follow the template tables, except the aging client GPU rate (0.342), which is the speed ratio measured on our two laptops.

## Files
| file | purpose |
|---|---|
| `tm_params.py` | all parameters (template Tables of simulator inputs and network profiles) |
| `tm_sim.py` | simulator: traces (`make_trace`), forecasts (Eqs. 3-4), guard (Eq. 7), methods, metrics (Eqs. 10-12) |
| `tm_tree.py` | paired counterfactual labels (Eqs. 8-9), decision tree training, balanced accuracy |
| `tm_run.py` | trains the trees and runs every experiment -> `results_tm/*.csv` (about 6 minutes) |
| `tm_sens.py` | tree sensitivity to delta, beta, H -> `results_tm/tree_sensitivity.csv` (about 4 minutes) |
| `tm_figs.py` | figures -> `figures_tm/*.png` |
| `tm_measured.py` | scenario on the measured home-broadband path -> `results_tm/measured.csv` |
| `demo.py` | primary scenario, all ten seeds (about 10 seconds) |
| `test_guard.py` | unit test: the guard refuses a harmful insertion and protects the incumbent |

## Reproduce
```
pip install numpy scipy scikit-learn pandas matplotlib
python test_guard.py
python tm_run.py      # training seeds 1-20, validation 21-25, evaluation 101-110
python tm_sens.py
python tm_figs.py
```
Every stochastic input is presampled per (seed, purpose, job), so all methods see identical arrivals, payloads, service
factors, jitter, loss and background traffic. Mean and two-sided 95% Student-t interval (9 df) are over the ten
evaluation-seed values. Decision times in `overhead.csv` are wall-clock times of this Python implementation on the
machine that ran it.

## Notes
- `tm_figs.py` writes each figure as PNG and PDF to `figures_tm/`; only the PNGs are stored in this repository.
- The final report shows one panel (the left one) of three two-panel figures: the guard figure, the latency-hiding figure and the overhead figure. Those cropped single-panel PDFs are in `figures_tm/report_panels/`; the PNGs in `figures_tm/` contain both panels.
- `results_tm/run.log` is an appended log of several runs of `tm_run.py` and `tm_sens.py`, so it contains more than one "ALL DONE" line. The CSV files and `trees_info.json` come from the last complete run.
