# PolEval 2025 - Translation Repro Pack

This folder contains the minimal artifacts needed to reproduce the translation submission for PolEval 2025 (gender-inclusive PL↔EN).

## Contents
- `run_translation.py` - main inference script (uses OpenAI-compatible chat completions with guided JSON).
- `requirements.txt` - Python dependencies.
- `extras/system_prompts/translation/` - system prompts for both directions (PL→EN removes inclusive markers, EN→PL injects inclusive forms with `*`).
- `.env.example` - template for required environment variables.
- `calculate_chrf.py` - quick evaluation helper (chrF + BLEU via sacrebleu).

## Requirements
- Python ≥3.9.
- Access to an OpenAI-compatible endpoint that supports `chat.completions` with `guided_json` (tested with temperature `0.01`).

Install dependencies:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configure API access
Copy the template and fill in your credentials:
```bash
cp .env.example .env
```
Required keys:
- `OPENAI_API_KEY`
- `OPENAI_API_BASE` (e.g., `https://localhost:1234/v1`)
- `MODEL_NAME` - the model ID to call.

The script loads `.env` from the current working directory.

## Run translation
Example run on the bundled test set:
```bash
python run_translation.py \
  --input ../data/ipis-translation/test_A.jsonl \
  --output submission_translation_test_A.jsonl \
  --system-prompt-pl-to-en extras/system_prompts/translation/system_prompt_pl_to_en.txt \
  --system-prompt-en-to-pl extras/system_prompts/translation/system_prompt_en_to_pl.txt
```

Arguments:
- `--input` - JSONL with fields `ipis_id`, `prompt`, `source`, `source_language`, `target_language`.
- `--output` - path for JSONL results (`generated_target`, `normalised_target` empty list).
- `--max-texts` - optional cap for quick smoke tests.

## Evaluate with chrF
Use a reference set that contains `target` (e.g., `../data/ipis-translation/train.jsonl`):
```bash
python calculate_chrf.py \
  --reference ../data/ipis-translation/train.jsonl \
  --hypothesis submission_translation_test_A.jsonl
```
Outputs chrF and BLEU; alignment is by `ipis_id`.

## Expected output
- Progress is logged to stdout.
- The output file contains one JSON object per line with `ipis_id`, `generated_target`, `normalised_target`, and diagnostic fields (`komentarz`, `kierunek`, `slowa_inkluzywne`).

## Notes
- Default prompts are already referenced via relative paths above; no additional configuration is required.
- If your endpoint rejects `guided_json`, remove `extra_body={"guided_json": ...}` in `run_translation.py` as a fallback (quality may degrade).
- To build a leaderboard-ready submission (ipis_id, source, target), merge the produced JSONL with the official test set JSONL using `ipis_id` as the key.

