# Data

Benchmark payloads (questions, contexts, workbooks, gold answers) are **not** included. Download them from the sources below and rebuild the splits with `data/scripts/`. `data/splits/` contains only identifiers and split manifests.

| Benchmark | Source | Version | Split identifiers | Split script |
|---|---|---|---|---|
| SpreadsheetBench (verified 400) | Hugging Face `KAKA22/SpreadsheetBench`, `spreadsheetbench_verified_400.tar.gz` | `ab0b742b0fc95b946f212d80ac7771b5531272e4` | `splits/spreadsheetbench_id_split/` | `materialize_spreadsheetbench_trace2skill_original_split.py` |
| LiveMathematicianBench | Hugging Face `LiveMathematicianBench/LiveMathematicianBench` | `b72450f6ce96c26158d64d945a5d31ef7727be41` | `splits/livemathematicianbench_id_split/` | `materialize_livemathematicianbench.py`, `split_livemath_skillopt_validation.py` |
| UCSB SOPBench | `https://github.com/Leezekun/SOPBench` (runtime and data) | `b30bb29c343835325463a4e1653d113170110018` | `splits/ucsb_sop280_split/`, `splits/ucsb_sop280_methodval20_harnessval15_split/` | see the split manifests |
| Amazon SOP (aircraft inspection) | Hugging Face `amazon/sop-bench` (CC-BY-NC-4.0); code in `external/SOP-Bench` | — | `splits/amazon_sop_aircraft_train30_methodval10_harnessval10_test50/` | `create_amazon_sop_aircraft_paper1_split.py` |
| SimpleQA | `https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv` | — | `splits/simpleqa_paper1_train70_methodval20_harnessval15_test300/` | `create_simpleqa_paper1_split.py` |
| SQuAD v1.1 | `https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json`; official `evaluate-v1.1.py` from the same site | v1.1 | `splits/squad_v1_1_paper1_train70_methodval20_harnessval15_test300/` | `create_squad_v1_1_paper1_split.py` |
| HotpotQA (Context and FullWiki views) | Hugging Face `hotpotqa/hotpot_qa`, config `distractor` | `1908d6a` | `splits/hotpotqa_paper1_train70_methodval20_harnessval15_test300/` | `create_hotpotqa_paper1_split.py`; FullWiki search index: `build_hotpotqa_wiki_index.py` |
| BigCodeBench-Hard | Hugging Face `bigcode/bigcodebench-hard` | `v0.1.4` | `splits/bigcodebench_hard_train70_methodval20_harnessval15_test43/` | `create_bigcodebench_hard_paper1_split.py` |

Each split has the partitions `train` (skill construction), `method_val` (skill selection), `harness_val` (harness qualification), and `test` (locked evaluation). Test items are never used for skill construction or selection.
