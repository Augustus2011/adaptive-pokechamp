from anthropic import Anthropic
from time import sleep
import os
from dotenv import load_dotenv
import json
import re
from datetime import datetime
from pathlib import Path
import httpx


load_dotenv("/Users/kunkerdthaisong/poke-agent/pokechamp-info/.env")


class ClaudePlayer():
    def __init__(self, api_key="", token_log_file="token_usage2.json"):
        if api_key == "":
            self.api_key = os.getenv('ANTHROPIC_API_KEY')
        else:
            self.api_key = api_key

        # Validate API key exists
        if not self.api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not found. Please set it in your .env file or pass it as api_key parameter."
            )

        # Initialize client with minimal parameters to avoid version conflicts
        try:
            # Try creating a custom httpx client without proxies
            http_client = httpx.Client(
                timeout=600.0,
                follow_redirects=True
            )
            self.client = Anthropic(
                api_key=self.api_key,
                http_client=http_client
            )
        except Exception as e:
            print(f"Warning: Failed to initialize with custom http_client: {e}")
            try:
                # Try without custom client
                self.client = Anthropic(api_key=self.api_key)
            except Exception as e2:
                print(f"Error: Could not initialize Anthropic client: {e2}")
                raise RuntimeError(
                    "Failed to initialize Anthropic client. "
                    "Please upgrade packages: pip install --upgrade anthropic httpx"
                ) from e2
        
        self.completion_tokens = 0
        self.prompt_tokens = 0
        self.token_log_file = token_log_file
        self.session_logs = []
        
        # Load existing logs if file exists
        self._load_token_logs()

    def _load_token_logs(self):
        """Load existing token logs from file"""
        if Path(self.token_log_file).exists():
            try:
                with open(self.token_log_file, 'r') as f:
                    self.session_logs = json.load(f)
            except json.JSONDecodeError:
                self.session_logs = []

    def _save_token_log(self, method_name, prompt_tokens, completion_tokens, total_tokens, 
                        system_prompt_length, user_prompt_length, response_length):
        """Save token usage to JSON file after each API call"""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "method": method_name,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "system_prompt_length": system_prompt_length,
            "user_prompt_length": user_prompt_length,
            "response_length": response_length,
            "cumulative_prompt_tokens": self.prompt_tokens,
            "cumulative_completion_tokens": self.completion_tokens,
            "cumulative_total_tokens": self.prompt_tokens + self.completion_tokens
        }
        
        self.session_logs.append(log_entry)
        
        # Save to file
        with open(self.token_log_file, 'w') as f:
            json.dump(self.session_logs, f, indent=2)

    def get_token_summary(self):
        """Get summary of token usage"""
        summary = {
            "total_prompt_tokens": self.prompt_tokens,
            "total_completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "total_calls": len(self.session_logs),
            "average_prompt_tokens": self.prompt_tokens / len(self.session_logs) if self.session_logs else 0,
            "average_completion_tokens": self.completion_tokens / len(self.session_logs) if self.session_logs else 0
        }
        return summary

    def _extract_json(self, outputs):
        """Centralized JSON extraction logic to avoid code duplication"""
        print("Processing JSON extraction:", outputs[:100], "...")
        
        # Strategy 1: Look for JSON object starting with '{"'
        json_start = outputs.find('{"')
        if json_start >= 0:
            json_part = outputs[json_start:]
            brace_count = 0
            end_idx = -1
            for i, char in enumerate(json_part):
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i + 1
                        break
            
            if end_idx > 0:
                message_json = json_part[:end_idx]
                try:
                    parsed = json.loads(message_json)
                    print("✅ Extracted JSON with brace counting")
                    return json.dumps(parsed, ensure_ascii=False)
                except json.JSONDecodeError:
                    pass
        
        # Strategy 2: Use regex to find JSON objects
        matches = re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', outputs, flags=re.DOTALL)
        if matches:
            all_jsons = []
            for json_content in matches:
                try:
                    parsed = json.loads(json_content)
                    all_jsons.append(parsed)
                    print(f"✅ Valid JSON found")
                except json.JSONDecodeError:
                    # Try cleaning malformed JSON
                    cleaned = json_content
                    cleaned = re.sub(r'\{+"', '{"', cleaned)
                    cleaned = re.sub(r'"\{+', '"', cleaned)
                    cleaned = re.sub(r'\{+",', '{', cleaned)
                    cleaned = re.sub(r'\{+\}', '{}', cleaned)
                    cleaned = re.sub(r'\{+', '{', cleaned)
                    cleaned = re.sub(r'\}+', '}', cleaned)
                    cleaned = cleaned.strip()

                    if cleaned and cleaned != '{}':
                        try:
                            parsed = json.loads(cleaned)
                            all_jsons.append(parsed)
                            print("✅ Cleaned malformed JSON successfully")
                        except json.JSONDecodeError:
                            pass
            
            if len(all_jsons) == 1:
                return json.dumps(all_jsons[0], ensure_ascii=False)
            elif len(all_jsons) > 1:
                return json.dumps(all_jsons, ensure_ascii=False)
        
        # Strategy 3: Aggressive extraction
        all_json_candidates = re.finditer(r'\{', outputs)
        for match in all_json_candidates:
            start = match.start()
            brace_count = 0
            for i in range(start, len(outputs)):
                if outputs[i] == '{':
                    brace_count += 1
                elif outputs[i] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        candidate = outputs[start:i+1]
                        try:
                            parsed = json.loads(candidate)
                            print("✅ Found valid JSON with aggressive search")
                            return json.dumps(parsed, ensure_ascii=False)
                        except json.JSONDecodeError:
                            continue
                        break
        
        print("❌ All JSON extraction strategies failed")
        return outputs

    def get_LLM_action(self, system_prompt, user_prompt, model='claude-haiku-4-5-20251001', 
                       temperature=0.4, json_format=True, seed=None, stop=[], max_tokens=2000, 
                       actions=None) -> str:
        """
        Get LLM action using Claude API
        
        Args:
            system_prompt: System instructions for Claude
            user_prompt: User message/prompt
            model: Claude model to use (default: claude-haiku-4-5-20251001)
            temperature: Sampling temperature (0-1)
            json_format: Whether to request JSON output
            seed: Random seed (not used in Anthropic API)
            stop: Stop sequences
            max_tokens: Maximum tokens to generate
            actions: Optional actions list (not used currently)
        """
        
        try:
            # Modify system prompt to request JSON if needed
            if json_format:
                system_prompt += "\n\nYou must respond with valid JSON only. Do not include any text outside the JSON object."
            
            # Create message with Claude
            response = self.client.messages.create(
                model=model,
                max_tokens=max_tokens if max_tokens else 2000,
                temperature=temperature,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": user_prompt}
                ],
                stop_sequences=stop if stop else None
            )
            
        except Exception as e:
            if "rate_limit" in str(e).lower() or "overloaded" in str(e).lower():
                sleep(5)
                print('Rate limit error, retrying...')
                return self.get_LLM_action(system_prompt, user_prompt, model, temperature, 
                                          json_format, seed, stop, max_tokens, actions)
            else:
                raise e
        
        # Extract text from response
        outputs = response.content[0].text
        
        # Log token usage
        prompt_tokens = response.usage.input_tokens
        completion_tokens = response.usage.output_tokens
        self.completion_tokens += completion_tokens
        self.prompt_tokens += prompt_tokens
        
        # Save to JSON log
        self._save_token_log(
            method_name="get_LLM_action",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            system_prompt_length=len(system_prompt),
            user_prompt_length=len(user_prompt),
            response_length=len(outputs)
        )
        
        if json_format:
            print("After receiving response:", outputs[:200])
            return self._extract_json(outputs), True
        
        return outputs, False


def main():
    """Test the ClaudePlayer class"""
    print("=" * 60)
    print("Testing ClaudePlayer")
    print("=" * 60)
    
    try:
        # Initialize player
        player = ClaudePlayer(token_log_file="test_token_usage.json")
        print("✅ ClaudePlayer initialized successfully\n")
        
        # Test 3: Action query with JSON
        print("\n" + "=" * 60)
        print("Test 3: Action Query (JSON)")
        print("=" * 60)
        system_prompt = "You are a Pokemon game strategist."
        user_prompt = """Given the following situation:
        - Your Pokemon: Pikachu (HP: 80/100)
        - Opponent: Blastoise (HP: 120/150)
        - Available moves: Thunderbolt, Quick Attack, Thunder Wave
        
        Choose the best move and explain why. Return JSON with 'action' and 'reasoning' keys."""
        
        response, is_json = player.get_LLM_action(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.4,
            json_format=True,
            max_tokens=2000
        )
        
        print(f"\nResponse: {response}")
        print(f"Is JSON: {is_json}")
        
        # Try to parse the JSON
        try:
            parsed = json.loads(response)
            print("\n✅ JSON parsed successfully:")
            print(json.dumps(parsed, indent=2))
        except json.JSONDecodeError as e:
            print(f"\n❌ JSON parsing failed: {e}")
        
        # Print token summary
        print("\n" + "=" * 60)
        print("Token Usage Summary")
        print("=" * 60)
        summary = player.get_token_summary()
        for key, value in summary.items():
            print(f"{key}: {value}")
        
        print("\n✅ All tests completed!")
        print(f"Token log saved to: test_token_usage.json")
        
    except ValueError as e:
        print(f"\n❌ Configuration Error: {e}")
        print("\nPlease ensure ANTHROPIC_API_KEY is set in your .env file")
    except Exception as e:
        print(f"\n❌ Error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


# if __name__ == "__main__":
#     main()