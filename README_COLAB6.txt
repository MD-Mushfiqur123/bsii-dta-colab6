BSII-DTA - Colab 6 parts pack (baki 229 runs)
==============================================

Ki ache:
- notebooks/run_colab_part1_of6.ipynb ... part6_of6.ipynb : 6 ta Colab notebook
- src/ : fixed code (loader fix shoho: file-order + pickle Y, HF column aliases)
- scripts/merge_colab_parts.py : 6 part er results merge + key check
- scripts/build_colab_6parts.py : builder
- parts6_list.csv : exact 229 runs, part onujayi (kon part e kon runs)
- tests/test_fixes.py : 17 passed
- LOCAL_AGENT_GIT_UPLOAD_PROMPT_BN.txt : local AI agent ke git upload er prompt

6 part er hishab (priority order e contiguous):
- Part 1: 39 runs - BindingDB main 39
- Part 2: 38 runs - BindingDB main 38
- Part 3: 38 runs - BindingDB main 19 + KIBA warm 4 + BindingDB targeted 15
- Part 4: 38 runs - BindingDB targeted 3 + KIBA cold main 35
- Part 5: 38 runs - KIBA cold main 37 + targeted_ext 1
- Part 6: 38 runs - KIBA targeted 17 + Davis targeted 18 + bridge 3
Total: BindingDB 114 + KIBA 94 + Davis 21 = 229

Dataset source (prottek part e print hobe SOURCE=...):
- BindingDB: HF mirror processed Kd (57,002 -> 20,000 subsample seed 42) FIRST,
  Dataverse fallback. Sob part e same source lock kora ache.
- KIBA: GraphDTA txt (GitHub thinng/GraphDTA), file-order loader diye test PASS (118,254)
- Davis: TDC Dataverse Davis first, HF mirror fallback (30,056). Test e Dataverse 403
  korechilo bole fallback diye load hoyeche -SOURCE print dekhe janaben.

Colab e prottek part er jonno:
1) Ei zip Google Drive e upload korun (ekbar).
2) Prottek part er notebook alada Colab session/account e khulun (6 ta porjonto parallel jodi account thake).
3) Runtime > T4 GPU. Drive mount + unzip cell bosiye src/ /content e anen:
   from google.colab import drive
   drive.mount('/content/drive')
   !unzip -o /content/drive/MyDrive/bsii_colab_parts6_pack.zip -d /content
4) Run All din. TAB KHOLA RAKHEN (free Colab tab bondho korle theme jay).
5) Prottek run e [i/38 ba 39] print hobe, results.csv prottek run e save hobe
   (bsii_results/results.csv). Majhe majhe download kore backup rakhen.
6) Seshe prottek part er results.csv ba bsii_results_results.zip pathan.
   Merge: merge_colab_parts.py diye 229 key exact check kore merged file hobe,
   tarpor ager 116 er sathe mile Step 5 abar chalano hobe.

Somoy estimate prottek part e: 38-39 runs x ~2-5 min = ~76-195 min
(+ dataset load startup 2-10 min) mane ~1.5-3.5 ghonta per part session.
Online/parallel account beshi hole wall-clock kombe, total GPU somoy same.

Note: davis_full bridge (3 runs) ei loader e davis_uncensored er same records
use kore (ager notebook design er motoi) - merge er somoy paper e eta kheyal rakha hobe.
