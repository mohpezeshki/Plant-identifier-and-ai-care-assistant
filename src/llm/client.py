import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json

def load_llm_model(model_name: str = "Qwen/Qwen2.5-3B-Instruct"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16
    )
    return model, tokenizer


def generate_care_plan(model, tokenizer, messages, max_retries=3):
    """
    Calls the model, validates JSON output, and retries with error feedback
    on failure. Returns (parsed_dict, raw_text) or raises after max_retries.
    """
    conversation = messages.copy()

    for attempt in range(max_retries):
        inputs = tokenizer.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=800,
            temperature=0.3,
            do_sample=True,
        )

        response_text = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True
        ).strip()

        cleaned = response_text
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()

        try:
            parsed = parse_llm_response(cleaned)
            return parsed, response_text  
        except json.JSONDecodeError as e:
            print(f"[Attempt {attempt + 1}/{max_retries}] JSON parse failed: {e}")

            if attempt == max_retries - 1:
                raise ValueError(
                    f"Failed to get valid JSON after {max_retries} attempts. "
                    f"Last error: {e}. Last raw output: {response_text[:300]}"
                )

            conversation.append({"role": "assistant", "content": response_text})
            conversation.append({
                "role": "user",
                "content": (
                    f"Your last response was not valid JSON. Error: {e}. "
                    f"Return ONLY the corrected JSON object, with no markdown "
                    f"formatting, no code fences, and no text before or after it."
                )
            })

    raise RuntimeError("Unexpected exit from retry loop")


def parse_llm_response(response_text: str) -> dict:

    """
    Parses the LLM response text into a dictionary.

    Args:
        response_text: The raw text output from the LLM.

    Returns:
        A dictionary parsed from the JSON response.
    """
    text = response_text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]  # remove ```json line
        text = text.rsplit("```", 1)[0]  # remove closing ```
    
    return json.loads(text)
