<h1 align="center">LTBench</h1>

<p align="center"><em>From Static Snapshots to Dynamic Trajectories: Evaluating and Enhancing the Learning Pathways of Multimodal Large Language Models</em></p>

<p align="center">
  <a href="https://openreview.net/forum?id=eBtdBgbWrA"><img alt="Paper on OpenReview" src="https://img.shields.io/badge/Paper-CVPR%202026%20Findings-b31b1b"></a>
  <a href="https://huggingface.co/datasets/finyorko/LTBench-Eval"><img alt="LTBench-Eval on Hugging Face (private)" src="https://img.shields.io/badge/Hugging%20Face-LTBench--Eval-FFD21E?logo=huggingface"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> · <a href="#quick-start">Quick start</a> · <a href="#run-the-paper-evaluation">Paper evaluation</a> · <a href="#citation">Citation</a>
</p>

## Overview

LTBench measures how multimodal language models use strategic guidance, worked examples, and instructional videos. The evaluation varies the teaching materials and scores the resulting performance trajectories. This repository includes the evaluation harness and two self-contained arithmetic tasks. The paper's adaptive reasoning pathways (ARP) implementation is outside the scope of this release.

The [LTBench-Eval dataset](https://huggingface.co/datasets/finyorko/LTBench-Eval) contains 1,320 evaluation tasks (654 multimodal and 666 text-only), 2,052 referenced images, 344 worked-example videos, and the strategic guidance file. The dataset is currently private. Downloading it requires access to the Hugging Face repository. The synthetic example runs independently of the dataset.

## Quick start

```sh
git clone https://github.com/finyorko/LTBench.git
cd LTBench
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp model_configs.example.json model_configs.json
```

In the Git-ignored `model_configs.json`, set the provider's base URL and API key. Replace `example-model` with the provider's model ID in both the configuration and the `models_to_run` list in `exp_interleaved2result_multi_hint.py`.

```sh
python exp_interleaved2result_multi_hint.py
```

This runs two synthetic tasks and writes model responses, extracted choices, and per-question correctness to `Bench/test_math_result.json`. The evaluator resumes from the configured output file if it already exists. Pick a fresh output path when switching datasets, models, or experiment settings. For a serial run, set `MAX_TASK_WORKERS` and `MAX_EXPERIMENT_WORKERS` to `1`.

## Run the paper evaluation

With an authenticated Hugging Face account that can read the dataset, download the evaluation inputs into a separate directory.

```sh
python -m pip install huggingface_hub
hf auth login
hf download finyorko/LTBench-Eval --repo-type dataset --local-dir ltbench-data
```

In `exp_interleaved2result_multi_hint.py`, set:

| Setting | Value |
| --- | --- |
| `input_json_path` | `ltbench-data/Bench/text_multimodal_split/with-image-id.json` or `ltbench-data/Bench/text_multimodal_split/without-image-id.json` |
| `output_json_path` | A distinct file for each split and experiment, such as `reports_multimodal.json` |
| `image_directory` | `ltbench-data/Bench/bench_pic` |
| `video_directory` | `ltbench-data/Bench/bench_video` |
| `HINT_FILE_PATH` | `ltbench-data/solution_method_translated.json` |
| `MAX_EXAMPLES` | `3` to evaluate zero through three examples |
| `HINT_MATERIALS` | `["with_hint", "no_hint"]` to compare strategic guidance conditions |
| `VIDEO_MATERIALS` | Include `"with_video"` only for a model and endpoint that support video input |

Set the model's capabilities in the configuration to match its endpoint. Keep the dataset directory layout intact so that the evaluator can resolve media by filename. Run the evaluator from the repository root. Results are written to the configured output JSON.

## Citation

```bibtex
@inproceedings{feng2026ltbench,
  title     = {From Static Snapshots to Dynamic Trajectories: Evaluating and Enhancing the Learning Pathways of Multimodal Large Language Models},
  author    = {Feng, Yukang and Wu, Wenxiao and Sun, Jianwen and Li, Chuanhao and Zhang, Fanrui and Li, Zizhen and Ai, Jiaxin and Zhou, Sizhuo and Chang, Yifan and Gao, Changxin and Zhang, Shenglin and Zhang, Kaipeng},
  booktitle = {CVPR Findings},
  year      = {2026},
  url       = {https://openreview.net/forum?id=eBtdBgbWrA}
}
```
