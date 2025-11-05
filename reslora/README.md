ResLoRA: Simple Beats Complex: Residual Low-rank Adaptation of Large Language Models

 English

This repository is the official implementation of our paper "Simple Beats Complex: Residual Low-rank Adaptation of Large Language Models", which is currently under review for TPAMI.

We identify a fundamental optimization bottleneck in LoRA and its variants—gradient coupling—where the gradient update of one trainable matrix depends on the current value of another dynamic matrix during backpropagation.

Inspired by ResNet, we propose ResLoRA, which introduces a fixed, non-trainable identity matrix to construct independent gradient propagation paths. This design structurally severs the inter-dependency between trainable matrices, achieving gradient decoupling and leading to significant improvements in training efficiency and final performance.

<!-- Suggestion: Add a figure here comparing LoRA and ResLoRA gradient flow -->

Core Idea

Traditional LoRA updates are defined as ΔW = B * A. Its gradient computation is coupled:

∂L/∂A = Bᵀ * (∂L/∂ΔW)

∂L/∂B = (∂L/∂ΔW) * Aᵀ

∂L/∂A depends on B, and ∂L/∂B depends on A. When B is initialized to zero, ∂L/∂A is also near-zero in the initial training phase, impeding optimization.

Our ResLoRA reframes this into an additive form: ΔW = B(λI) + (λI)A. The gradient computation becomes:

∂L/∂A = (λI)ᵀ * (∂L/∂ΔW)

∂L/∂B = (∂L/∂ΔW) * (λI)ᵀ

By using the fixed identity matrix I, the gradient paths are decoupled and no longer interdependent, enabling more stable and efficient optimization.



Quick Start

1. Environment Setup

We recommend using Conda to manage the environment:

# 1. Clone this repository
git clone https://github.com/miao-yhp/ResLoRA.git
cd ResLoRA/

# 2. Create and activate conda environment
conda create -n reslora python=3.10
conda activate reslora

# 3. Install CUDA and PyTorch
# (Adjust CUDA version based on your hardware)
conda install pytorch==2.4.0 torchvision==0.19.0 pytorch-cuda=12.1 -c pytorch -c nvidia

# 4. Install dependencies
pip install -r requirements.txt
pip install flash-attn --no-build-isolation

# 5. Install the modified PEFT
# (We modified PEFT to implement ResLoRA)
cd peft-main/peft-main
pip install -e .


# ... (Commands to download and unzip data) ...

GLUE: The GLUE benchmark dataset can be downloaded automatically by the train_glue.py script from Hugging Face Datasets and usually requires no manual setup.

How to Reproduce

We provide scripts to reproduce the main experiments from the paper. All configurations can be modified within the respective scripts.

1. Mathematical Reasoning (MetaMath)

This experiment uses the train.py script. Run the scripts in the scripts/metamath_llama2_7b/ directory:

# Example: Run ResLoRA experiment for LLaMA2-7B, r=8
# (Ensure MODEL_PATH and DATA_PATH are set correctly in the script)
bash scripts/metamath_llama2_7b/run_reslora.sh


2. Code Generation (Python Code)

This experiment also uses the train.py script. Run the scripts in the scripts/python_llama2_7b/ directory:

# Example: Run ResLoRA experiment for LLaMA2-7B, r=8
# (Ensure MODEL_PATH and DATA_PATH are set correctly in the script)
bash scripts/python_llama2_7b/run_reslora.sh


3. Natural Language Understanding (GLUE Benchmark)

This experiment uses the train_glue.py script. Run the scripts in the scripts/glue/ directory:

# Example: Run ResLoRA experiment for DeBERTa-v3-base on GLUE tasks
bash scripts/glue/run_reslora_glue.sh

# Example: Run baseline GLUE experiments for T5-base
bash scripts/glue/run_glue-t5base.sh


Acknowledgements

[Important]
The code implementation in this repository is based on the official PISSA codebase. We express our sincere gratitude to the original authors for their excellent work and open-source contributions.



Citation

If you find our work helpful for your research, please consider citing our paper:









