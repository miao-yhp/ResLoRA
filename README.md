# ResLoRA

<p align="center">
  <b>🎉 Accepted to IEEE TPAMI 2026</b><br>
  <i>IEEE Transactions on Pattern Analysis and Machine Intelligence</i>
</p>

Official Code, Math, and GLUE implementation for **ResLoRA**, accepted as a
Regular Paper in IEEE TPAMI.

> **News (2026-11-20):** ResLoRA has been accepted to IEEE TPAMI. The
> camera-ready version, Early Access link, and DOI will be added here once
> available.

## Paper

**ResLoRA: Residual Low-Rank Adaptation with Gradient Decoupling for Efficient
Large Language Model Fine-Tuning**

Minggan Xiao, Panfeng Chen, Hang Gu, Hao Yang, Shiming Chen, Yuquan Li,
Yong-Jin Liu, Jiebo Luo, and Qi Wang.

Accepted to *IEEE Transactions on Pattern Analysis and Machine Intelligence*,
2026.

The released implementation uses the structured adapter update

\[
\Delta W = B P + Q A,
\]

where `BI`, `IA`, and `BI+IA` select the output-side branch, input-side branch,
and joint ResLoRA update, respectively.

## Scope

This repository contains only the reproducible Code, Math, and GLUE pipeline:

- a PEFT LoRA patch implementing ResLoRA;
- instruction-tuning for the Code and Math settings;
- DeBERTa-v3-base GLUE training for CoLA, SST-2, MRPC, QNLI, and MNLI;
- an adapter-merging utility for downstream generation and evaluation.

It intentionally excludes checkpoints, downloaded datasets, experiment logs,
cached Hugging Face artifacts, and manuscript-only analysis code.

## Installation

Create an environment with Python 3.10+ and install the pinned dependencies:

```bash
pip install -r requirements.txt
python3 scripts/install_reslora_patch.py --check
python3 scripts/install_reslora_patch.py
```

The patch installer copies the three ResLoRA-modified PEFT LoRA files into the
installed `peft` package and stores one `.reslora.bak` backup beside each file.
The patched files retain the upstream Hugging Face PEFT Apache-2.0 headers.

## Model presets

The scripts use Hugging Face identifiers by default:

| Setting | Environment variable | Default |
| --- | --- | --- |
| Code / Math | `RESLORA_MODEL_ID` | `meta-llama/Llama-2-7b-hf` |
| GLUE | `RESLORA_MODEL_ID` | `microsoft/deberta-v3-base` |

`meta-llama/Llama-2-7b-hf` is a gated Hugging Face model; authenticate
with `huggingface-cli login` after accepting its model license. Any compatible
local path or ModelScope snapshot path can be supplied through the same
`RESLORA_MODEL_ID` variable.

## Code and Math training

The released Code and Math settings use
[`fxmeng/pissa-dataset`](https://huggingface.co/datasets/fxmeng/pissa-dataset),
the dataset released by the PiSSA authors. Its `python` configuration is used
for Code Generation and its `metamath` configuration is used for Mathematical
Reasoning. The PiSSA dataset card identifies the corresponding training sources
as Python-filtered CodeFeedback and MetaMathQA, respectively. The runner expects
the `instruction` and `output` fields provided by this dataset. A compatible
local copy can be supplied through the same `RESLORA_DATASET_ID` variable.

```bash
python3 scripts/install_reslora_patch.py

RESLORA_DATASET_ID=fxmeng/pissa-dataset \
RESLORA_TASK=python \
RESLORA_MODE=BI+IA \
RESLORA_OUTPUT_DIR=outputs/code-reslora \
bash scripts/run_code_math.sh

RESLORA_DATASET_ID=fxmeng/pissa-dataset \
RESLORA_TASK=metamath \
RESLORA_MODE=BI+IA \
RESLORA_OUTPUT_DIR=outputs/math-reslora \
bash scripts/run_code_math.sh
```

Use `RESLORA_MODE=BI` or `RESLORA_MODE=IA` for the single-branch ablations.
The shared configuration variables are `RESLORA_RANK`, `RESLORA_ALPHA`,
`RESLORA_PROJECTION_INIT`, `RESLORA_PROJECTION_SCALE`, and `RESLORA_SEED`.
Use `random_orthogonal_matched` for the norm-matched orthogonal projection
control, or `permuted_identity` for the coordinate-routing control.

To merge a trained adapter before generation or benchmark evaluation:

```bash
python3 -m reslora.evaluation.merge_adapter \
  --base-model meta-llama/Llama-2-7b-hf \
  --adapter outputs/code-reslora/final_adapter \
  --output-dir outputs/code-reslora-merged
```

## GLUE training

The GLUE runner downloads the benchmark using `datasets` and defaults to
`microsoft/deberta-v3-base`.

```bash
python3 scripts/install_reslora_patch.py

for task in cola sst2 mrpc qnli mnli; do
  RESLORA_TASK="$task" \
  RESLORA_METHOD=reslora_full \
  RESLORA_OUTPUT_DIR="outputs/glue-${task}-reslora" \
  bash scripts/run_glue.sh
done
```

The supported GLUE methods are `lora_standard`, `reslora_full`,
`reslora_bi_standard`, and `reslora_ia_standard`. The runner records a JSON
configuration manifest, evaluation metrics, a saved adapter, and a `completed`
marker in each output directory.

## Reproducibility

The released scripts use no hard-coded cluster paths. Set `RESLORA_DEEPSPEED`
for Code/Math or `RESLORA_PYTHON` for GLUE when the executables are not on
`PATH`, and set `RESLORA_MODEL_ID` to select a Hugging Face or ModelScope
snapshot.
