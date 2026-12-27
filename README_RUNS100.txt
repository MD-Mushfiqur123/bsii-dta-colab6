BSII-DTA - First 100 missing runs pack (Kaggle)
================================================

229 ta baki run theke prothom 100 ta ekhane:
- BindingDB main 96 (complete grid: 4 regimes x 8 methods x 3 seeds)
- KIBA warm missing 4 (bsii seeds 42/1234/7 + bsii_nohsic seed 7)
  -> KIBA warm grid complete hobe 24/24, BSII rows shoho
Ei batch sesh hole: 116 + 100 = 216/345 done. Baki 129 pore:
BindingDB targeted 18 + KIBA cold main 72 + KIBA targeted 18 + Davis targeted/bridge 21.

Pack e ache:
- notebooks/run_runs100_kaggle.ipynb : 100-run notebook (header-check crash fix shoho)
- src/ : fixed code (ager dataset er src thakleo cholbe, notebook header check kore)
- scripts/build_runs100_kaggle_notebook.py : builder
- runs100_list.csv : exact 100 runs er list
- previous_results_116.csv : ager 116 completed runs

Kaggle e:
1) run_runs100_kaggle.ipynb upload/open korun, src/ attach korun (purono dataset cholbe)
2) GPU T4 + Internet ON, Run All
3) Prothom output e dekha jabe: bindingdb: skipping non-data CSV ... (normal),
   tarpor bindingdb 20000 pairs via TDC, kiba ... pairs via TDC
4) Prottek run e [i/100] ... (Xs elapsed) print hobe, results.csv prottek run e save hobe
Pip note: PyTDC --no-deps diye auto-install hobe (Kaggle er sklearn use korbe,
puran version build korbe na). Torch pip korben na. Internet ON rakhen.
5) Seshe /kaggle/working/bsii_results.zip download kore pathan
   -> 116 er sathe merge kore Step 5 abar chalano hobe

Somoy estimate (sequential, 1 GPU): BindingDB 96 run ~2-5 min kore = 192-480 min,
KIBA 4 run boro dataset bole ~8-18 min kore = 32-72 min. Total ~224-552 min
(mane ~4-9 ghonta). Startup/download er jonno aro kichu minute.
Background e chaliye rakhle browser bondho kore dite parben.
