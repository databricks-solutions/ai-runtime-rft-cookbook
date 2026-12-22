# Third-party notices

New code in this repository is under the repository license ([LICENSE.md](LICENSE.md)). The files
below are derived from Apache-2.0 sources: they keep the Apache License 2.0
([LICENSE-APACHE](LICENSE-APACHE)), each carries a header naming its origin and whether it was
modified, and the original copyright notices are retained. This file records attribution; it is
not legal advice and does not establish what any model or dataset may be used for.
The open source projects this repository uses or derives from are listed, with their licenses and
copyright notices, in [NOTICE.md](NOTICE.md).

## Files derived from other projects

verl-on-air ([github.com/mshtelma/verl-on-air](https://github.com/mshtelma/verl-on-air)) is the earlier
open-source prototype (Apache-2.0) that this cookbook grew out of.

| file | origin | license |
|---|---|---|
| `src/rft_cookbook/tasks/math/_vendor/prm800k_grader.py` | `grade_answer` from verl (commit 8718ca30) `verl/utils/reward_score/prime_math/__init__.py` (PRIME team), itself from OpenAI's PRM800K grader | Apache-2.0 (verl, PRIME); PRM800K: MIT |
| `src/rft_cookbook/tasks/math/_vendor/math_normalize.py` | verl (commit 8718ca30) `prime_math/math_normalize.py`, from the MATH release's answer normalization (Hendrycks et al., 2021) | Apache-2.0; MIT (MATH) |
| `src/rft_cookbook/tasks/math/_vendor/_timeout.py` | verl (commit 8718ca30) `verl/utils/py_functional.py`, `timeout_limit` | Apache-2.0 |
| `src/rft_cookbook/tasks/math/{grading,calculator,data}.py`, `tests/test_math_{grading,calculator}.py` | verl-on-air `usecases/math/` | Apache-2.0 |
| `src/rft_cookbook/tasks/officeqa/answer_match.py` | the OfficeQA benchmark's `reward.py` (github.com/databricks/officeqa), by way of verl-on-air | Apache-2.0 |
| `src/rft_cookbook/tasks/officeqa/{answer_check,path_report,scoring,corpus,chunker,html_table_parser,data,calibration}.py`, `tools.json`, `data.lock.json` | verl-on-air `usecases/officeqa/` | Apache-2.0 |
| `src/rft_cookbook/tasks/search/{answer,retrieval,data}.py`, `heldout.ids` | verl-on-air `usecases/agentic-search/` (`reward.py`, `tool.py`, `prep_data.py`, `make_splits.py`, `splits/musique_test.ids`) | Apache-2.0 |
| `src/rft_cookbook/tools/{sandbox,sandbox_child}.py` | verl-on-air `usecases/officeqa/sandbox.py` | Apache-2.0 |
| `src/rft_cookbook/air/stage_model.py` | verl-on-air `engine/stage_model.py` | Apache-2.0 |
| `frameworks/verl/image/*` | verl-on-air `docker/` | Apache-2.0 |
| `frameworks/miles/rft_miles/launchers/qwen3_6_35b_a3b.py` | miles (radixark/miles, commit c6cf9c9) `scripts/run_qwen3_6_35b_a3b_mtp.py`, with its GLM-5.3-Flash launcher's options (`scripts/run_glm5_3_flash.py`); copyright RadixArk, Inc. | Apache-2.0 |
| `frameworks/miles/rft_miles/launchers/inkling2_small.py` | miles (radixark/miles, commit c6cf9c9) `scripts/run_inkling2.py`, with its GLM-5.3-Flash launcher's options (`scripts/run_glm5_3_flash.py`); copyright RadixArk, Inc. | Apache-2.0 |
| `frameworks/miles/image/sglang-inkling2.patch` | SGLang (sgl-project/sglang): main up to commit 6515ac2 (#50186) merged into `sglang-miles` commit 486f3f5, main's Inkling 2 files and the Inkling 2 LoRA layers of PR #53710 (commit 4625c44); and, from the SGLang in miles' Inkling 2 Small release image (`radixark/miles:inkling-2-small`), `python/sglang/srt/parser/inkling2/`, the routed-expert capture, memory-saver regions and six-member attention LoRA table; with the cookbook's own Hopper expert LoRA and online Marlin expert updates; copyright the SGLang authors and RadixArk, Inc. (`frameworks/miles/image/sglang.lock.json`) | Apache-2.0 (SGLang's; the release image's tree carries its license) |

The last-`\boxed{}` extraction in `tasks/math/grading.py` follows the MATH benchmark's evaluation
(Hendrycks et al., 2021; MIT).

## Models and datasets (downloaded at a pinned revision; not redistributed)

| what | used for | where to read its license |
|---|---|---|
| Qwen3.5 (2B and larger), Qwen3.6-35B-A3B | policies | the model cards on Hugging Face |
| GLM-5.3-Flash | policy; hosted judge | the model cards on Hugging Face |
| Inkling 2 Small (`thinkingmachines/Inkling-2-Small`) | policy (LoRA) | its model card on Hugging Face |
| MATH (`DigitalLearningGmbH/MATH-lighteval`; mirror `EleutherAI/hendrycks_math`) | math training | the MATH release (MIT) |
| MATH-500 (`HuggingFaceH4/MATH-500`) | math evaluation | a subset of MATH from OpenAI's PRM800K (MIT) |
| MuSiQue (`dgslibisey/MuSiQue`) | agentic search training and evaluation; `tasks/search/heldout.ids` lists 500 of its question IDs | the MuSiQue release (CC BY 4.0) |
| OfficeQA (`databricks/officeqa`) | OfficeQA questions and corpus | the OfficeQA release (code Apache-2.0; data CC BY-SA, see its LICENSE-CC-BY-SA) |

The OfficeQA test fixture (`tests/fixtures/officeqa_episode.json`) uses synthetic table text, not
benchmark content.

## Upstream NOTICE files

Apache-2.0 section 4(d) carries the NOTICE text of projects whose files are derived here.

verl ([Notice.txt](https://github.com/verl-project/verl/blob/8718ca30a3f002f93b7c4fd99b9b2506718681bc/Notice.txt)):

```
Copyright 2023-2024 Bytedance Ltd. and/or its affiliates
```

miles ([NOTICE](https://github.com/radixark/miles/blob/c6cf9c93692bc8cebdcea8188067c7e585adb3d7/NOTICE)):

```
Miles
Copyright 2025-2026 RadixArk, Inc.
This product includes software developed from Slime (https://github.com/THUDM/slime),
Copyright 2025 Zhipu AI, licensed under the Apache License, Version 2.0.
```
