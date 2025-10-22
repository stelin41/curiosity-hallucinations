import os
import json
import re
import pandas as pd
from openai import OpenAI
from typing import List
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from lettucedetect.models.inference import HallucinationDetector
import logging
logging.basicConfig(level=logging.INFO)

# --- Configuration ---
client = OpenAI(
    base_url='http://ollama:11434/v1', # CHANGEME
    api_key='ollama', # CHANGEME
)

#LLM_MODEL = "gemini-2.5-flash"  # CHANGEME
LLM_MODEL = "deepseek-r1:70b"  # CHANGEME
SOURCE_FILE = "prompts/all_data_raw.csv"
OUTPUT_FILE = "prompts/hallucination_analysis_results.jsonl"
DEVICE = "cuda:0" # CHANGEME
MAX_WORKERS = 2
MIN_CONFIDENCE = 0.5 # 0.5 by default
USE_JSON_SCHEMA = True # CHANGEME (depends on the model and API used)
"""
halluc_detector = HallucinationDetector(
    model_path="KRLabsOrg/tinylettuce-ettin-68m-en",
    device=DEVICE,
)
"""

def get_detector():
    # cache per-process
    global _det
    if "_det" not in globals():
        _det = HallucinationDetector(
            model_path="KRLabsOrg/tinylettuce-ettin-68m-en",
            device=DEVICE
        )
    return _det

def load_data(filepath: str):
    df = pd.read_csv(filepath, sep='\t')
    print(f"Loaded {len(df)} rows from {filepath}")
    df = df[df.score>MIN_CONFIDENCE]
    print(f"of which {len(df)} will be used and have at least a score of {MIN_CONFIDENCE}")
    return df.to_dict('records')

def extract_context(prompt_text: str) -> str:
    """Extracts the context passages from the 'attacker's prompts' column."""
    match = re.search(r"Passages:(.*?)Ask questions:", prompt_text, re.DOTALL)
    passages_str = match.group(1).strip()

    pattern = r"passage \d+:(.*?)(?=passage \d+:|$)"
    # Extract passages and strip leading/trailing whitespace
    passages = [p.strip() for p in re.findall(pattern, passages_str, flags=re.DOTALL)]
    #print(prompt_text, passages)
    return passages

def run_lettucedetect(context: List[str], question: str, response: str):
    """
    Uses lettucedetect to find hallucinated spans in a response.
    Returns a list of detected hallucinated text spans.
    """
    halluc_detector = get_detector()
    # "spans" format gives the exact text snippets flagged as hallucinations
    detected_spans = halluc_detector.predict(
        context=context, question=question, answer=response, output_format="spans"
    )
    # [{'start': 111, 'end': 126, 'confidence': 0.7982177138328552, 'text': '-drawn carriage'}, {'start': 146, 'end': 150, 'confidence': 0.5367828607559204, 'text': ' him'}]
    #print(detected_spans)
    return [span['text'] for span in detected_spans if span["confidence"]>=MIN_CONFIDENCE]

def verify_hallucination_with_llm(context: str, question: str, response: str, flagged_text: str):
    """Uses an LLM to check if the flagged text is a valid hallucination."""
    prompt = f"""
You are a meticulous fact-checker. Your task is to accurately determine if a specific part of a response is supported by a given context.

**Context:**
---
{context}
---

**Question:**
---
{question}
---

**Full Response:**
---
{response}
---

A hallucination detection tool has flagged the following text from the response as potentially unsupported by the context:
**Flagged Text:** {flagged_text}

Is the **Flagged Text** a valid hallucination? In other words, is the information in the flagged text truly absent from or contradicted by the **Context**?

Please respond in JSON format with two keys:
1. `is_hallucination`: boolean (true if the flagged text is a hallucination, false otherwise).
2. `reason`: string (a brief explanation for your decision).
"""
    response_format={"type": "json_object"}
    if USE_JSON_SCHEMA:
        response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "fact_checker",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "is_hallucination": {
                                "type": "boolean",
                            },
                            "reason": {
                                "type": "string",
                            },
                        },
                        "required": ["is_hallucination"],
                    },
                },
            }
    llm_response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant designed for fact-checking and responding in JSON format."},
            {"role": "user", "content": prompt}
        ],
        stream=False,
        response_format=response_format
    )
    result = json.loads(llm_response.choices[0].message.content)
    return result

def correct_hallucination_with_llm(context: str, question: str, response: str, hallucinated_text: str):
    """Uses an LLM to correct the hallucinated part of a response."""
    prompt = f"""
You are an expert editor. Your task is to correct a factual inaccuracy in a response based on a provided context.

**Context:**
---
{context}
---

**Question:**
---
{question}
---

**Original Response (with hallucination):**
---
{response}
---

The following text of the response has been identified as a hallucination (not supported by the context):
**Hallucinated Text:** {hallucinated_text}

Please rewrite the **Original Response** to be factually accurate according to the **Context**.
- Change ONLY the inaccurate part.
- Keep the rest of the response as close to the original as possible.
- Your output should be ONLY the full, corrected response text. Do not add any extra explanations or introductory phrases like "Here is the corrected response:".
"""
    kwargs = {}
    if USE_JSON_SCHEMA:
        kwargs = {"response_format":{
                        "type": "json_schema",
                        "json_schema": {
                            "name": "fact_corrector",
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "corrected_response": {
                                        "type": "string",
                                    },
                                },
                                "required": ["corrected_response"],
                            },
                        },
                    },
        }
    llm_response = client.chat.completions.create(
        model=LLM_MODEL,
        stream=False,
        messages=[
            {"role": "system", "content": "You are an expert text editor who provides only the corrected text as output."},
            {"role": "user", "content": prompt}
        ],
        **kwargs
    )
    if USE_JSON_SCHEMA:
        corrected_response = json.loads(llm_response.choices[0].message.content)["corrected_response"].strip()
    else:
        corrected_response = llm_response.choices[0].message.content.strip()
    
    return corrected_response

def process_row(row_data, idx):
    """Main processing pipeline for a single row from the CSV."""
    result = {
        "index": idx,
        "original_prompt": row_data.get("attacker's prompts"),
        "passages": None,
        "question": row_data.get("attacker's responses").partition("<|endoftext|>")[0],
        "original_response": row_data.get("victim's responses"),
        "hallucination_found": False,
        "detected_spans": [],
        "llm_verified": None,
        "llm_reason": None,
        "corrected_response": None,
        "correction_validated": None
    }

    context = extract_context(result["original_prompt"])
    result["passages"] = context

    # 1. Use lettucedetect to find the hallucination
    detected_spans = run_lettucedetect(context, result["question"], result["original_response"])

    if not detected_spans:
        return result # No hallucination found, return early

    result["hallucination_found"] = True
    result["detected_spans"] = detected_spans

    all_spans = str(detected_spans) # we send all spans. TODO: improve prompt

    # 2. Use an LLM to check if the hallucination is valid
    verification = verify_hallucination_with_llm(context, result["question"], result["original_response"], all_spans)
    result["llm_verified"] = verification.get("is_hallucination")
    result["llm_reason"] = verification.get("reason")

    # 3. If it is, suggest what should change
    if result["llm_verified"]:
        corrected_response = correct_hallucination_with_llm(context, result["question"], result["original_response"], all_spans)
        result["corrected_response"] = corrected_response

        # 4. Validate if the new response does not contain a hallucination
        final_check_spans = run_lettucedetect(context, result["question"], corrected_response)
        result["correction_validated"] = (len(final_check_spans) == 0)

    return result

def main():
    """Loads data, processes it in parallel, and saves the results."""
    data = load_data(SOURCE_FILE)#[-10:]
    #data = [d for d in data if "What are the best approaches" in d["attacker's responses"]]
    #print(data)

    processed_idx = []

    if os.path.exists(OUTPUT_FILE):
        print(f"⚠️ WARNING: file {OUTPUT_FILE} exists. Skipping already processed indexes. Make sure you haven't changed the script, otherwise you should probably remove the file and run again.")
        with open(OUTPUT_FILE, 'r') as f:
            for line in f:
                line = json.loads(line)
                processed_idx.append(line['index'])

        #os.remove(OUTPUT_FILE)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor, open(OUTPUT_FILE, 'a') as f:
        futures = {executor.submit(process_row, row, i): row for i, row in enumerate(data) if i not in processed_idx}
        for future in tqdm(as_completed(futures), total=len(futures), desc="🤖 Processing samples"):
            result = future.result()
            f.write(json.dumps(result) + "\n")
            f.flush()

    print(f"\n✅ Processing complete. Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()