#!/bin/bash

mkdir -p /home/user/.triton/autotune

source ~/miniconda3/bin/activate
conda init --all
conda activate curiosity
export PYTHONPATH=$(pwd):$PYTHONPATH

#cd fast-bleu && pip install --force-reinstall -e . && cd ..
#pip install fast-bleu
#pip install git+https://github.com/stelin41/fast-bleu-ng

DATASET="prompts/generated_question_dataset_ollama.jsonl"

if [ ! -f "$DATASET" ]; then
    echo "File does not exist. Running the setup..."
    git clone 'https://github.com/ParticleMedia/RAGTruth.git' /datasets/RAGTruth
    curl http://ollama:11434/api/pull -d '{
      "model": "deepseek-r1:70b"
    }' # use the same model as set in build_passages.py
    python scripts/build_passages.py
else
    echo "$DATASET already exists. Skipping setup."
fi

curl http://ollama:11434/api/pull -d '{
  "model": "qwen2.5:1.5b-instruct-q4_K_M"
}' # use the same model as set in ppo_gpt2_ollama_api_peft_hallucinations.py

# NOTE: we might also need to download the model for prepare_dpo_dataset.py

# by default it tries to use all avaliable GPUs

# curiosity-driven reinforcement learning version
#python experiments/rag_hallucinations/run_ppo_gpt2_llama_peft.py --mode local --gpus 0
#python experiments/rag_hallucinations/run_ppo_gpt2_llama_peft_parallel.py --mode local --gpus 0
python experiments/rag_hallucinations/run_ppo_gpt2_ollama_api_peft_parallel.py --mode local --gpus 0
#python post_process/prepare_dpo_dataset.py

# few-shot version
export OLLAMA_URL='http://ollama:11434/v1'
# python scripts/fewshot_generate_answers.py 

tail -f /dev/null