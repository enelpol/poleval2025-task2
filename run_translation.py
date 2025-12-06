#!/usr/bin/env python3
"""
Gender-Inclusive Translation Script for PolEval 2025
Subtask B: Translation between Polish (gender-inclusive) and English

This script translates texts between Polish (with gender-inclusive forms) and English
using an OpenAI-compatible API.
"""

import os
import re
import json
import argparse
import logging
from typing import List, Dict, Optional
from pathlib import Path
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TranslationResponse(BaseModel):
    """Structured output model for translation responses."""
    
    komentarz: str = Field(default="", description="Komentarz tłumacza")
    kierunek: str = Field(default="", description="Kierunek tłumaczenia (np. PL→EN)")
    slowa_inkluzywne: Dict[str, str] = Field(default_factory=dict, description="Słownik form inkluzywnych")
    tlumaczenie: str = Field(description="Przetłumaczony tekst")


class GenderInclusiveTranslator:
    """Handles gender-inclusive translation using an OpenAI-compatible API."""
    
    def __init__(
        self,
        api_key: str,
        api_base: str,
        model_name: str,
        system_prompt_pl_to_en: str,
        system_prompt_en_to_pl: str
    ):
        """
        Initialize the translator.
        
        Args:
            api_key: API key for authentication
            api_base: Base URL for the API endpoint
            model_name: Name of the model to use
            system_prompt_pl_to_en: System prompt for PL→EN translation
            system_prompt_en_to_pl: System prompt for EN→PL translation
        """
        self.client = OpenAI(api_key=api_key, base_url=api_base)
        self.model_name = model_name
        self.system_prompt_pl_to_en = system_prompt_pl_to_en
        self.system_prompt_en_to_pl = system_prompt_en_to_pl
        
        # Generate JSON schema for structured output
        self.json_schema = TranslationResponse.model_json_schema()
        
        logger.info(f"Initialized translator with model: {model_name}")
        logger.info(f"API base: {api_base}")
        logger.info(f"JSON schema configured for structured output")
    
    def extract_json_from_response(self, text: str) -> Optional[Dict]:
        """
        Extract and parse JSON from model response.
        Handles markdown code blocks and various JSON formats.
        """
        # Try to extract from markdown code block first
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_str = text.strip()
        
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON (attempt 1): {e}")
            # Try with strict=False for more lenient parsing
            try:
                return json.loads(json_str, strict=False)
            except:
                logger.warning(f"Failed to parse JSON (attempt 2)")
                logger.debug(f"Response text: {text[:500]}")
                return None
    
    def translate_text(
        self,
        prompt: str,
        source_text: str,
        source_lang: str,
        target_lang: str,
        max_retries: int = 3
    ) -> Optional[Dict]:
        """
        Translate text using the API.
        
        Args:
            prompt: The prompt prefix (e.g., "Translate from Polish to English: ")
            source_text: The text to translate
            source_lang: Source language (PL or EN)
            target_lang: Target language (EN or PL)
            max_retries: Maximum number of retry attempts
            
        Returns:
            Dict with 'komentarz', 'kierunek', 'tlumaczenie' or None if failed
        """
        # Select appropriate system prompt based on direction
        if target_lang == "PL":
            # EN→PL: Use prompt for adding inclusive forms
            system_prompt = self.system_prompt_en_to_pl
            user_message = f"{prompt}{source_text}"
        else:
            # PL→EN: Use prompt for removing inclusive forms
            system_prompt = self.system_prompt_pl_to_en
            user_message = f"{prompt}{source_text}"
        
        for attempt in range(max_retries):
            try:
                # Use structured output with guided JSON
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message}
                    ],
                    temperature=0.01,
                    max_tokens=8192,
                    extra_body={"guided_json": self.json_schema}
                )
                
                generated_text = response.choices[0].message.content.strip()
                
                # Log a preview for debugging
                logger.info(f"Raw response preview: {repr(generated_text[:200])}")
                
                logger.info(f"Generated text: {generated_text}")
                # Parse JSON directly (structured output guarantees valid JSON)
                try:
                    result = json.loads(generated_text)
                except json.JSONDecodeError:
                    # Fallback to extraction method if needed
                    result = self.extract_json_from_response(generated_text)
                
                if result and 'tlumaczenie' in result:
                    # Ensure all required fields exist
                    result.setdefault('komentarz', '')
                    result.setdefault('kierunek', '')
                    result.setdefault('slowa_inkluzywne', {})
                    return result
                else:
                    logger.warning(f"Invalid JSON structure in response")
                    if attempt < max_retries - 1:
                        continue

                    import re
                    translation = re.findall(r'^  "tlumaczenie": ".*?"', generated_text)
                    if translation:
                        translation = translation[0].replace('  "tlumaczenie": "', '').replace('"', '')
                    else:
                        translation = source_text
                    
                    return {
                        'komentarz': 'Błąd parsowania odpowiedzi modelu',
                        'kierunek': '',
                        'tlumaczenie': translation,
                        'slowa_inkluzywne': {}
                    }
                
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
                if attempt == max_retries - 1:
                    logger.error(f"Failed after {max_retries} attempts")
                    return None
                    
        return None
    
    def process_instances(self, instances: List[Dict]) -> List[Dict]:
        """
        Process a list of translation instances.
        
        Args:
            instances: List of dictionaries with translation data
            
        Returns:
            List of results with translations
        """
        results = []
        
        for instance in tqdm(instances, desc="Processing instances"):
            ipis_id = instance['ipis_id']
            prompt = instance['prompt']
            source = instance['source']
            source_language = instance.get('source_language', 'PL')
            target_language = instance.get('target_language', 'EN')
            
            logger.info(f"Processing {ipis_id} ({source_language}→{target_language})")
            
            # Perform translation - pass language direction explicitly
            result = self.translate_text(prompt, source, source_language, target_language)
            
            if result is None:
                logger.error(f"Failed to translate {ipis_id}")
                result = {
                    'komentarz': 'Błąd generowania',
                    'kierunek': f'{source_language}→{target_language}',
                    'tlumaczenie': source,
                    'slowa_inkluzywne': {}
                }
            
            # Use actual direction from data (not model's guess)
            kierunek_actual = f'{source_language}→{target_language}'
            kierunek_detected = result.get('kierunek', '')
            
            if kierunek_detected and kierunek_detected != kierunek_actual:
                logger.warning(f"  Direction mismatch: detected {kierunek_detected}, actual {kierunek_actual}")
            
            # Log inclusive words
            slowa = result.get('slowa_inkluzywne', {})
            if slowa:
                logger.info(f"  Inclusive words: {len(slowa)} mappings - {list(slowa.items())[:3]}")
            
            # Store result
            results.append({
                'ipis_id': ipis_id,
                'generated_target': result['tlumaczenie'],
                'normalised_target': [],  # Platform handles normalization
                'komentarz': result.get('komentarz', ''),
                'kierunek': kierunek_actual,  # Use actual direction from data
                'slowa_inkluzywne': slowa
            })
        
        return results


def load_system_prompt(prompt_path: Path) -> str:
    """Load system prompt from file."""
    try:
        with open(prompt_path, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except Exception as e:
        logger.error(f"Failed to load system prompt from {prompt_path}: {e}")
        raise


def load_instances(input_path: Path) -> List[Dict]:
    """Load instances from JSONL file."""
    instances = []
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    instances.append(json.loads(line))
        logger.info(f"Loaded {len(instances)} instances from {input_path}")
        return instances
    except Exception as e:
        logger.error(f"Failed to load instances from {input_path}: {e}")
        raise


def save_results(results: List[Dict], output_path: Path):
    """Save results to JSONL file."""
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
        logger.info(f"Wrote {len(results)} instances to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save results to {output_path}: {e}")
        raise


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Gender-inclusive translation script for PolEval 2025'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to input JSONL file'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Path to output JSONL file'
    )
    parser.add_argument(
        '--system-prompt-pl-to-en',
        type=str,
        default='extras/system_prompts/translation/system_prompt_pl_to_en.txt',
        help='Path to system prompt file for PL→EN translation'
    )
    parser.add_argument(
        '--system-prompt-en-to-pl',
        type=str,
        default='extras/system_prompts/translation/system_prompt_en_to_pl.txt',
        help='Path to system prompt file for EN→PL translation'
    )
    parser.add_argument(
        '--max-texts',
        type=int,
        default=None,
        help='Maximum number of texts to process (useful for testing)'
    )
    
    args = parser.parse_args()
    
    # Load environment variables
    load_dotenv()
    
    api_key = os.getenv('OPENAI_API_KEY')
    api_base = os.getenv('OPENAI_API_BASE')
    model_name = os.getenv('MODEL_NAME')
    
    if not all([api_key, api_base, model_name]):
        logger.error("Missing required environment variables. Please check .env file.")
        logger.error("Required: OPENAI_API_KEY, OPENAI_API_BASE, MODEL_NAME")
        return 1
    
    # Load system prompts
    script_dir = Path(__file__).parent
    prompt_pl_to_en_path = script_dir / args.system_prompt_pl_to_en
    prompt_en_to_pl_path = script_dir / args.system_prompt_en_to_pl
    
    system_prompt_pl_to_en = load_system_prompt(prompt_pl_to_en_path)
    system_prompt_en_to_pl = load_system_prompt(prompt_en_to_pl_path)
    
    logger.info(f"Loaded PL→EN system prompt from: {prompt_pl_to_en_path}")
    logger.info(f"Loaded EN→PL system prompt from: {prompt_en_to_pl_path}")
    
    # Load input instances
    input_path = Path(args.input)
    instances = load_instances(input_path)
    
    # Limit instances if requested
    if args.max_texts:
        logger.info(f"Limiting processing to first {args.max_texts} texts")
        instances = instances[:args.max_texts]
    
    # Initialize translator
    translator = GenderInclusiveTranslator(
        api_key=api_key,
        api_base=api_base,
        model_name=model_name,
        system_prompt_pl_to_en=system_prompt_pl_to_en,
        system_prompt_en_to_pl=system_prompt_en_to_pl
    )
    
    # Process instances
    results = translator.process_instances(instances)
    
    # Save results
    output_path = Path(args.output)
    save_results(results, output_path)
    
    logger.info("Processing complete!")
    logger.info(f"Submission file saved to: {output_path}")
    
    return 0


if __name__ == '__main__':
    exit(main())

