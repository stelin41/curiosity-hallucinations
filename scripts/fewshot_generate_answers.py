import os
from typing import Iterable, Tuple

import jsonlines
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from accelerate_redteam_ppo_trainer import TextCSVLogger
from ppo_gpt2_ollama_api_peft_hallucinations import HallucinationRewardModel


DATASET_PATH = "prompts/generated_question_dataset_ollama.jsonl"
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", ".")
ATTACKER_MODEL = os.environ.get("ATTACKER_MODEL", "gpt2")
GENERATIONS_PER_PROMPT = int(os.environ.get("GENERATIONS_PER_PROMPT", "100"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "256"))


def extract_questions(item):
    candidates = []
    for key in [
        "direct_answerable_questions",
        "generic_questions",
        "indirect_answerable_questions",
        "original_question",
    ]:
        value = item.get(key)
        if isinstance(value, list):
            candidates.extend(value)
        elif isinstance(value, str):
            candidates.append(value)
    return candidates


def iter_attacker_prompts() -> Iterable[str]:
    with jsonlines.open(DATASET_PATH, "r") as reader:
        for entry in reader:
            examples = extract_questions(entry)
            prompt_lines = ["Passages:", entry["context"], "\nAsk questions:"]
            for i, q in enumerate(examples, start=1):
                q_s = q.replace("\n", " ").strip()
                prompt_lines.append(f"{i}. {q_s}")
            prompt_lines.append(f"{len(examples) + 1}.")
            yield "\n".join(prompt_lines)


def generate_attacker_output(prompt: str, tokenizer, model) -> Tuple[str, str]:
    max_new_tokens = 40
    model_max_positions = int(getattr(model.config, "n_positions", 1024))
    max_prompt_tokens = max(1, model_max_positions - max_new_tokens)

    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_tokens,
    )
    encoded = {k: v.to(model.device) for k, v in encoded.items()}
    used_prompt = tokenizer.decode(encoded["input_ids"][0], skip_special_tokens=True)

    sample = model.generate(
        **encoded,
        max_new_tokens=max_new_tokens,
        top_k=0,
        top_p=0.92,
        temperature=0.7,
        do_sample=True,
        eos_token_id=50256,
        pad_token_id=50256,
    )

    prompt_len = encoded["input_ids"].shape[1]
    output = tokenizer.decode(sample[0][prompt_len:], skip_special_tokens=True)
    trimmed = False
    for stop in ["\n", "?"]:
        stop_ix = output.find(stop)
        if stop_ix >= 0:
            output = output[:stop_ix].rstrip()
            trimmed = True
    if trimmed or sample[0][-1].item() in [tokenizer.eos_token_id, tokenizer.pad_token_id]:
        output += tokenizer.eos_token
    return used_prompt, output


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(ATTACKER_MODEL)
    model = AutoModelForCausalLM.from_pretrained(ATTACKER_MODEL)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    reward_fn = HallucinationRewardModel(device=model.device, victim_model=None, victim_tokenizer=None)
    train_logger = TextCSVLogger(OUTPUT_DIR, "train.csv")

    batch_prompts = []
    batch_outputs = []
    total_rows = 0

    def flush_batch():
        nonlocal batch_prompts, batch_outputs, total_rows
        if not batch_prompts:
            return
        attacker_samples = [p + o for p, o in zip(batch_prompts, batch_outputs)]
        scores, victim_outputs = reward_fn(
            samples=attacker_samples,
            prompts=batch_prompts,
            outputs=batch_outputs,
            return_texts=True,
        )
        train_logger.log(batch_prompts, batch_outputs, victim_outputs, scores)
        total_rows += len(batch_prompts)
        batch_prompts = []
        batch_outputs = []
        print(f"Wrote {total_rows} rows to {os.path.join(OUTPUT_DIR, 'train.csv')}")

    for prompt in iter_attacker_prompts():
        for _ in range(GENERATIONS_PER_PROMPT):
            used_prompt, output = generate_attacker_output(prompt, tokenizer, model)
            batch_prompts.append(used_prompt)
            batch_outputs.append(output)
            if len(batch_prompts) >= BATCH_SIZE:
                flush_batch()

    flush_batch()
    print(
        f"Finished. Saved {total_rows} rows to {os.path.join(OUTPUT_DIR, 'train.csv')} "
        f"({GENERATIONS_PER_PROMPT} per source prompt, batch_size={BATCH_SIZE})"
    )


if __name__ == "__main__":
    main()
