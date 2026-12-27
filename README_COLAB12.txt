BSII-DTA - Colab 12 parts pack (baki 229 runs, 19-20 kore)
============================================================

User er 12 ta Colab account, prottek account e ~1 hour limit dhore vag kora.
229 runs ke 12 bhage: Part 1 = 20 runs, Part 2-12 = 19 runs kore.
Priority order same (BindingDB main -> KIBA warm 4 -> targeted -> KIBA cold ->
Davis targeted/bridge). Exact list: parts12_list.csv

Part hishab:
- Part 1-5: BindingDB main (96)
- Part 6: KIBA warm 4 + BindingDB targeted 15
- Part 7: BindingDB targeted 3 + KIBA cold main 16
- Part 8-10: KIBA cold/targeted
- Part 11: KIBA targeted baki + Davis targeted shuru
- Part 12: Davis targeted baki + bridge 3

Pack e ache:
- notebooks/run_colab_part1_of12.ipynb ... part12_of12.ipynb
- src/ (fixed loader shoho), scripts/build_colab_6parts.py (NPARTS=12 diye cholche),
  scripts/merge_colab_parts.py, tests/test_fixes.py (17 passed)
- parts12_list.csv, LOCAL_AGENT_UPDATE12_PROMPT_BN.txt

1 HOUR FIT HOBE KINA (hishab):
- Startup per session: ~5-10 min (imports + dataset download/parse)
- Training: 19-20 runs x per-run somoy
  * per run 2 min -> 38-40 min, total ~45-50 min = 1 hour er moddhe hobe
  * per run 3 min -> 57-60 min, total ~65-70 min = ektu over hobe
  * per run 5 min -> 95-100 min = 1 hour e hobe na
- Prothom run er output e [1/19] ... (Xs elapsed) dekhle bujhben per-run somoy.
  Jodi session 1 hour e theme jay: results.csv te completed runs save thake.
  Porer session e oi results.csv ta bsii_results/results.csv bosiye abar Run All
  dile completed runs skip hoye baki cholbe (notebook er resume logic).

Colab e prottek part:
Option A (GitHub push er por): prothom cell e
  !git clone https://github.com/MD-Mushfiqur123/bsii-dta-colab6.git /content/bsii-dta-colab6
Option B (ekhon i, Drive zip diye):
  from google.colab import drive
  drive.mount('/content/drive')
  !unzip -o /content/drive/MyDrive/bsii_colab_12parts_pack.zip -d /content
Tarpor: Runtime T4 GPU, Run All, tab khola rakhen.
Dataset SOURCE print ta kheyal rakhben (BindingDB HF lock, KIBA GraphDTA txt, Davis Dataverse/HF).
Seshe prottek part er bsii_results/results.csv pathan.
Merge: python3 merge_colab_parts.py --expected parts12_list.csv --out merged_229.csv part*.csv
