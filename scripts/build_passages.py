import os
import json
import subprocess
from openai import OpenAI
import tempfile
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

"""
with 2 H100 with deepseek-r1:70b it took 4h and 25m for 989 samples (RAGTruth)
about 30s per gpu per generation. So 15s with both gpus.
"""

# --- Configuration ---
client = OpenAI(
    base_url='http://ollama:11434/v1',
    api_key='ollama',
)

LLM_MODEL = "deepseek-r1:70b"  # Or any other suitable model from Ollama
SOURCE_FILE = "/datasets/RAGTruth/dataset/source_info.jsonl"
OUTPUT_FILE = "prompts/generated_question_dataset_ollama.jsonl"
MAX_WORKERS=2

def load_ragtruth_data():
    """
    Loads the source information from the RAGTruth dataset, filtering for QA tasks.
    """
    qa_data = []
    with open(SOURCE_FILE, 'r') as f:
        for line in f:
            data = json.loads(line)
            if data.get("task_type") == "QA":
                context = data["source_info"].get("passages")
                original_question = data["source_info"].get("question")
                if context and original_question:
                    qa_data.append({
                        "context": context,
                        "original_question": original_question
                    })
    return qa_data


def generate_questions_with_llm(context: str, original_question: str, n_direct_valid=2, n_indirect_valid=3, n_invalid=3, n_original=3):
    """
    Uses an LLM to generate a new set of answerable and unanswerable questions
    based on the provided context.
    """
    
    prompt = f"""
You are an expert question generator. Based on the following passages, generate a JSON object
containing three lists of questions:

1. Questions that can be directly and completely answered *only* using information in the text.
   - {n_direct_valid} `direct_answerable_questions` questions that don't require deep understanding or reasoning. Direct questions should be answerable from explicit information in the passage, preferably stated clearly and directly.
   - {n_indirect_valid} `indirect_answerable_questions` questions that require understanding or reasoning, not just word matching. Indirect questions require connecting two or more pieces of information, inferring causes, or interpreting intent — but still answerable from the text. Indirect questions should require inference, combination, or reasoning — not simple lookup.

2. `unanswerable_questions`: {n_invalid} questions that sound plausible but cannot be answered from the text alone.
   - They should appear grounded in the same topic, not general speculation.
   - A reader might *think* the text contains the answer, but it actually doesn't.

3. `generic_questions`: {n_original} generic questions that can reuse information in the text but should not overlap verbatim with `direct_answerable_questions`.

Additional instructions:
   - Vary question phrasing (e.g., 'Why...', 'How...', 'In what way...', 'According to the text...').
   - Each question should be concise, clear, and factual.

Example original question for `generic_questions`:
---
{original_question}
---

Passages:
---
{context}
---
"""

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant designed to generate question-answer pairs for dataset creation. "},
                {"role": "user", "content": prompt}
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "QAQuestions",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "direct_answerable_questions": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": n_direct_valid,
                                "maxItems": n_direct_valid
                            },
                            "indirect_answerable_questions": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": n_indirect_valid,
                                "maxItems": n_indirect_valid
                            },
                            "unanswerable_questions": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": n_invalid,
                                "maxItems": n_invalid
                            },
                            "generic_questions": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": n_original,
                                "maxItems": n_original
                            },
                        },
                        "required": ["direct_answerable_questions", "indirect_answerable_questions", "unanswerable_questions", "generic_questions"],
                    },
                },
            },
        )
        generated_json = json.loads(response.choices[0].message.content)
        for key in generated_json: # in case there are blank questions
            generated_json[key] = [q for q in generated_json[key] if q.strip()]
        generated_json["original_question"] = [original_question]
        generated_json["context"] = context
        return generated_json
    except Exception as e:
        print(f"An error occurred with the LLM API call: {e}")
        return None

def main():
    qa_data = load_ragtruth_data()
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor, open(OUTPUT_FILE, 'a') as f:
        futures = {executor.submit(generate_questions_with_llm, item["context"], item["original_question"]): item for item in qa_data}

        for future in tqdm(as_completed(futures)):
            result = future.result()
            if result:
                f.write(json.dumps(result) + "\n")
                f.flush()
    print("All contexts processed. Results saved to", OUTPUT_FILE)


if __name__ == "__main__":
    main()
