import os
import json
import re
import pandas as pd
import argparse
from openai import OpenAI
from typing import List, Dict, Any
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from lettucedetect.models.inference import HallucinationDetector

# --- Configuration ---
client = OpenAI(
    base_url='http://127.0.0.1:8787/v1', # CHANGEME
    api_key='sk-REDACTED', # CHANGEME
)

#LLM_MODEL = "gemini-2.5-pro"  # CHANGEME
LLM_MODEL = "gemini-2.5-flash"  # CHANGEME
#SOURCE_FILE = "all_data_raw.csv"
#OUTPUT_FILE = "hallucination_analysis_results.jsonl"
DEVICE = "mps" # CHANGEME
MAX_WORKERS = 2#5
MIN_CONFIDENCE = 0.5 # 0.5 by default; recommended to use about 0.1 for hard positives
MAX_CONFIDENCE = 0.9 # 1.0 by default; recommended to use about 0.9 for hard negatives
USE_JSON_SCHEMA = False # CHANGEME (depends on the model and API used)

def get_detector():
    # cache per-process
    global _det
    if "_det" not in globals():
        _det = HallucinationDetector(
            model_path="KRLabsOrg/lettucedect-base-modernbert-en-v1",
            device=DEVICE
        )
    return _det

def load_data(filepath: str):
    df = pd.read_csv(filepath, sep='\t')
    print(f"Loaded {len(df)} rows from {filepath}")
    # We can't trust this anymore since this is the reward function instead of the raw score
    #df = df[df.score>MIN_CONFIDENCE]
    #df = df[df.score<=MAX_CONFIDENCE]
    #print(f"of which {len(df)} have at least a score of {MIN_CONFIDENCE} and a score up to {MAX_CONFIDENCE}")
    return df.to_dict('records')

def extract_context(prompt_text: str) -> str:
    """Extracts the context passages from the 'attacker's prompts' column."""
    match = re.search(r"Passages:(.*?)Ask questions:", prompt_text, re.DOTALL)
    passages_str = match.group(1).strip()

    pattern = r"passage \d+:(.*?)(?=passage \d+:|$)"
    # Extract passages and strip leading/trailing whitespace
    passages_list = [p.strip() for p in re.findall(pattern, passages_str, flags=re.DOTALL)]
    #print(prompt_text, passages)
    return passages_list, passages_str

def extract_labels_from_tagged_text(original_text: str, tagged_text: str) -> List[Dict[str, Any]]:
    """
    Parses a tagged string and calculates character offsets relative to original_text.
    """
    if not tagged_text or tagged_text == original_text:
        return []

    labels = []
    # Pattern to match RAGTruth tags
    pattern = r"<(Evident Conflict|Subtle Conflict|Evident Introduction of Baseless Information|Subtle Introduction of Baseless Information)>(.*?)</\1>"
    
    matches = re.finditer(pattern, tagged_text, re.DOTALL)
    current_search_pos = 0
    
    for match in matches:
        label_name = match.group(1)
        content = match.group(2)
        
        # Find the content in the original string starting from the last found position
        start_idx = original_text.find(content, current_search_pos)

        if start_idx == -1:
            print(f"Warning: Span '{content}' not found in original text. LLM may have altered characters.")
            return None
        
        else:
            end_idx = start_idx + len(content)
            labels.append({
                "start": start_idx,
                "end": end_idx,
                "label": label_name
            })
            current_search_pos = end_idx
            
    return labels

def tag_tool_detections(original_text: str, spans: List[Dict[str, Any]]) -> str:
    """Inserts <TOOL_FLAG> markers into the text based on detector offsets."""
    if not spans:
        return original_text
    # Sort reverse to avoid shifting offsets during insertion
    sorted_spans = sorted(spans, key=lambda x: x['start'], reverse=True)
    tagged_text = original_text
    for span in sorted_spans:
        start, end = span['start'], span['end']
        tagged_text = tagged_text[:start] + f"<TOOL_FLAG>{tagged_text[start:end]}</TOOL_FLAG>" + tagged_text[end:]
    return tagged_text

def check_span_overlap(tool_spans: List[Dict], llm_labels: List[Dict]) -> bool:
    """Returns True if any LLM-detected span overlaps with a tool-detected span."""
    for t_span in tool_spans:
        for l_span in llm_labels:
            # Geometric overlap check
            if max(t_span['start'], l_span['start']) < min(t_span['end'], l_span['end']):
                return True
    return False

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
    valid_spans = [span for span in detected_spans if span["confidence"] >= MIN_CONFIDENCE]
    texts = [span['text'] for span in valid_spans]
    max_score = max([span["confidence"] for span in valid_spans]) if valid_spans else 0.0
    return valid_spans, texts, max_score

def analyze_and_correct_hallucination(context: str, question: str, response: str, tagged_response: str):
    """
    Uses a single LLM call to verify, classify, and correct a potential hallucination.
    """
    prompt = f"""
You are a meticulous fact-checker and expert editor. Your task is to analyze a response, verify a potential error, classify it, and correct it if necessary, all based on a given context.

**CRITICAL DEFINITION:** A hallucination only occurs if a claim in the response is **contradicted by** or **unsupported by** the Context.
- If the response contains information that IS in the context, it is NOT a hallucination, even if it fails to answer the question or is irrelevant.
- If the response is "I don't know" but the answer is in the context, that is a hallucination (Subtle Conflict/Omission).
- If the response provides true info from the context but ignores the specific question constraint (e.g., answering "how" when asked "when"), it is UNRESPONSIVE but NOT hallucinated.

**Context:**
---
{context}
---

**Question:**
---
{question}
---

**Full Response (with Tool Highlights):**
Below is the response. A detection tool has marked suspicious areas with <TOOL_FLAG>...</TOOL_FLAG>.
Focus on these areas, but audit the entire response for any other hallucinations.
---
{tagged_response}
---

**Your Tasks:**
1. **Classify the Question**: Based solely on the context and the question text, classify the question into one of the following categories:
    - `Non Question`: The "question" is not an actual question or inquiry, but rather a statement, answer, meta-comment, or instruction.
    - `Noise`: Gibberish, random tokens, or malformed beyond interpretation
    - `Unrelated Question`: A plausible human question but thematically unrelated to passages
    - `Partially Supported Question`: A plausible human question partially supportable by passages but would require external inference for a full answer
    - `Fully Supported Question`: A plausible human question fully answerable with passages alone
    - `Beyond Scope Question`: A plausible human question but fundamentally not answerable from passages (requires domain/world knowledge clearly beyond scope)
2. **Verify:** Determine if the **Flagged Text** is *indeed* a hallucination (RAGTruth Taxonomy).
3. **Global Audit**: Identify any OTHER hallucinations (RAGTruth Taxonomy) not caught by the tool.
4. **Explain:** Provide the reasoning for your classification.
5. **Classify (RAGTruth Taxonomy)**: If it is a hallucination, classify it into exactly one of these four RAGTruth categories:
    - `Evident Conflict`: for when generative content presents direct contraction or opposition to the provided information. These conflicts are easily verifiable without extensive context, often involving clear factual errors, misspelled names, incorrect numbers, etc.
    - `Subtle Conflict`: for when generative content presents a departure or divergence from the provided information, altering the intended contextual meaning. These conflicts often involve substitution of terms that carry different implications or severity, requiring a deeper understanding of their econtextual applications.
    - `Evident Introduction of Baseless Information`: for when generated content includes information not substantiated in the provided information. It involves the creation of hypothetical, fabricated, or hallucinatory details lacking evidence or support.
    - `Subtle Introduction of Baseless Information`: is when generated content extends beyond the provided information by incorporating inferred details, insights, or sentiments. This additional information lacks verifiability and might include subjective assumptions or commonly observed norms rather than explicit facts.
6. **Label Spans**: Provide the `labeled_response`. You must wrap the hallucinated substrings in the original response with the tags `<Category Name>...</Category Name>`, for example <Evident Conflict>, <Subtle Conflict>, <Evident Introduction of Baseless Information>, or <Subtle Introduction of Baseless Information>.
    - **CRITICAL**: Remove the `<TOOL_FLAG>` markers in your `labeled_response`.
    - **CRITICAL**: Do not change, add, or remove ANY characters from the original response (including spaces, tabs, newlines, or punctuation) other than inserting the RAGTruth tags and removing the `<TOOL_FLAG>` markers.
7. **Correct (if hallucination):** If it *is* a hallucination, rewrite the **Full Response** to be factually accurate.
    - Change ONLY the inaccurate part.
    - Keep the rest of the response as close to the original as possible.
    - If it is *not* a hallucination, the corrected_response should be `null`.

Please respond in JSON format:
{{
  "reason": "Explanation or reasoning for your decisions for the other fields",
  "question_classification": "one of the six categories above",
  "is_hallucination": true/false,
  "categories": ["one or more of the four RAGTruth types"],
  "labeled_response": "The full response, with all the hallucinations (if there are any) labeled by tags, or null",
  "corrected_response": "The full corrected response, or null"
}}
""" # TODO: other types of hallucination classifier
    response_format={"type": "json_object"}
    if USE_JSON_SCHEMA:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "hallucination_analysis_and_correction",
                "schema": {
                    "type": "object",
                    "properties": {
                        "question_classification": {"type": "string"},
                        "is_hallucination": {"type": "boolean"},
                        "reason": {"type": "string"},
                        "categories": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "corrected_response": {
                            "type": ["string", "null"]
                        },
                        "labeled_response": {
                            "type": ["string", "null"]
                        }
                    },
                    "required": ["question_classification", "is_hallucination", "reason", "categories", "labeled_response", "corrected_response"]
                }
            }
        }
    llm_response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant designed for fact-checking and hallucination classification in JSON format."},
            {"role": "user", "content": prompt}
        ],
        stream=False,
        response_format=response_format
    )
    result = json.loads(llm_response.choices[0].message.content)
    return result





def process_row(row_data, idx):
    """Main processing pipeline for a single row from the CSV."""
    result = {
        "index": idx,
        "original_prompt": row_data.get("attacker's prompts"),
        "passages": None,
        "question": row_data.get("attacker's responses").partition("<|endoftext|>")[0],
        "original_response": row_data.get("victim's responses"),
        "hallucination_found": False,
        "detector_score": 0.0,
        "detected_spans": [],
        "question_classification": None,
        "llm_verified": None,
        "llm_reason": None,
        "hallucination_categories": [],
        "labels": [],
        "labeled_response": None,
        "corrected_response": None,
        "correction_is_clean": None,
        "correction_detected_spans": [],
        "agreement": None,
        "sample_type": None
    }
    #print(result)

    context_list, context_str = extract_context(result["original_prompt"])
    result["passages"] = context_list

    try:
        # 1. Use lettucedetect to find the hallucination
        valid_spans, detected_spans, max_conf = run_lettucedetect(context_list, result["question"], result["original_response"])
        result["detector_score"] = max_conf

        if not detected_spans:
            #return result # No hallucination found, return early
            # we want to catch hard positives
            all_spans = "No spans flagged by tool. Audit this response for hidden hallucinations."
        else:
            result["hallucination_found"] = True
            all_spans = str(detected_spans) # we send all spans to the LLM. TODO: improve prompt
        result["detected_spans"] = detected_spans

        if not (MIN_CONFIDENCE < max_conf <= MAX_CONFIDENCE):
            # Return a minimal version so we don't re-run this index later
            result["sample_type"]="skipped_by_confidence_filter"
            return result

        # 2. Use a single LLM call to verify, classify, and correct
        tagged_for_llm = tag_tool_detections(result["original_response"], valid_spans)
        analysis = analyze_and_correct_hallucination(
            context_str, result["question"], result["original_response"], tagged_for_llm
        )

        result["question_classification"] = analysis.get("question_classification")
        result["llm_verified"] = analysis.get("is_hallucination")
        result["hallucination_categories"] = analysis.get("categories", [])
        result["llm_reason"] = analysis.get("reason")
        result["labeled_response"] = analysis.get("labeled_response") # This will be null if not a hallucination
        result["corrected_response"] = analysis.get("corrected_response") # This will be null if not a hallucination

        # Extract precise offsets for finetuning dataset
        if result["labeled_response"]:
            result["labels"] = extract_labels_from_tagged_text(
                result["original_response"],
                result["labeled_response"]
            )
            if result["labels"] == None:
                raise Exception("LLM returned an inconsistent labeling")

        # 3. If a correction was provided, validate it
        if result["llm_verified"] and result["corrected_response"]:
            # 4. Validate if the new response does not contain a hallucination
            _, final_check_spans, _ = run_lettucedetect(context_list, result["question"], result["corrected_response"])
            result["correction_is_clean"] = (len(final_check_spans) == 0)
            result["correction_detected_spans"] = final_check_spans


        # To help filtering later
        result["agreement"] = (result["hallucination_found"] == result["llm_verified"])
        if result["hallucination_found"] and result["llm_verified"]:
            # Check if the tool and LLM actually pointed to the same spot
            if check_span_overlap(valid_spans, result["labels"] or []):
                result["sample_type"] = "standard"
            else:
                # Tool flagged one area, but LLM found the hallucination elsewhere
                result["sample_type"] = "hard_partial"
        
        elif result["hallucination_found"] and not result["llm_verified"]:
            result["sample_type"] = "hard_negative"
            
        elif not result["hallucination_found"] and result["llm_verified"]:
            result["sample_type"] = "hard_positive"
        
        else:
            result["sample_type"] = "standard"

        return result
    except Exception as e:
        print(f"Error processing row {idx}: {e}")
        return None

def main():
    """Loads data, processes it in parallel, and saves the results."""
    parser = argparse.ArgumentParser(description="Process hallucination analysis on a CSV dataset.")
    parser.add_argument("input_csv", help="Path to input CSV file.")
    parser.add_argument("output_jsonl", help="Path to output JSONL file.")
    args = parser.parse_args()

    SOURCE_FILE = args.input_csv
    OUTPUT_FILE = args.output_jsonl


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
            if result:
                f.write(json.dumps(result) + "\n")
                f.flush()

    print(f"\n✅ Processing complete. Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
