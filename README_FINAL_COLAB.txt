FINAL PACK - BSII Colab shob file ek zip e
============================================

Ei zip e ja ja ache:
- notebooks/run_colab_part1_of6.ipynb ... part6_of6.ipynb (6 part, boro batch)
- notebooks/run_colab_part1_of12.ipynb ... part12_of12.ipynb (12 part, 19-20 kore) <- asol plan eta
- notebooks/run_colab_batch1_50.ipynb (ageyr 50-run test batch)
- notebooks/run_runs100_kaggle.ipynb (Kaggle 100-run version)
- src/ (fixed code, loader fix shoho)
- scripts/merge_colab_parts.py (results merge + 229 key check)
- scripts/build_colab_6parts.py, build_colab_batch1_50.py, build_runs100_kaggle_notebook.py,
  build_bindingdb114_kaggle_notebook.py, build_bsii_final_notebook.py (builder gulo)
- parts12_list.csv, parts6_list.csv, day_plan_30.csv (dine 30 kore 8 diner plan)
- TIME_PLAN.txt (kon dine koto somoy)
- README_COLAB12.txt, README_COLAB6.txt, README_RUNS100.txt
- LOCAL_AGENT_GIT_ALL_PROMPT.txt (local agent ke git upload er prompt)
- tests/test_fixes.py (17 passed)

Kivabe chalaben (12 account plan):
1) Prottek account e ekta kore part notebook khulben (Part 1 account 1, Part 2 account 2, ... Part 12 account 12).
   GitHub e push korar por link theke khulle shohoj. Tar age Drive zip diyeo cholbe.
2) Runtime > T4 GPU. Prothom cell e repo clone / zip unzip kore src/ anben (README_COLAB12 dekhen).
3) Run All din, TAB KHOLA RAKHEN.
4) Session 1 hour e theme gele: bsii_results/results.csv download kore rakhen.
   Porer din notun session e oi results.csv bsii_results/results.csv bosiye abar Run All din,
   completed runs skip hoye baki cholbe.
5) Dine mot 30 runs kore sesh korar target: 8 dine 229 sesh.
   BindingDB part gulo age sesh hobe, KIBA part gulo beshi din lagbe - somossa nai, resume cholbe.
6) Shob part sesh hole 12 ta results.csv pathan.
   Merge: python3 scripts/merge_colab_parts.py --expected parts12_list.csv --out merged_229.csv part1.csv ... part12.csv
   Tarpor ager 116 er sathe mile Step 5 abar chalano hobe.

Dataset source (prottek session e print hobe):
- BindingDB: HF mirror locked (57,002 -> 20,000 subsample seed 42)
- KIBA: GraphDTA txt (118,254)
- Davis: TDC Dataverse first, HF fallback (30,056)
