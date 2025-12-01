from openai import OpenAI
from time import sleep
from openai import RateLimitError
import os
from dotenv import load_dotenv
import json
import re
from datetime import datetime
from pathlib import Path


load_dotenv("/Users/kunkerdthaisong/poke-agent/pokechamp/.env")


class GPTPlayer():
    def __init__(self, api_key="", token_log_file="token_usage.json"):
        if api_key == "":
            self.api_key = os.getenv('AWS_BEARER_TOKEN_BEDROCK')
        else:
            self.api_key = api_key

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

    def get_LLM_action(self, system_prompt, user_prompt, model='gpt-4o', temperature=0.3, 
                       json_format=True, seed=None, stop=[], max_tokens=1000, actions=None) -> str:
    
        client = OpenAI(
            base_url="https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1", 
            api_key=os.getenv("AWS_BEARER_TOKEN_BEDROCK","")
        )

        try:
            if json_format:
                response = client.chat.completions.create(
                    response_format={"type": "json_object"},
                    model="openai.gpt-oss-120b-1:0",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.3,
                    stream=False,
                    stop=stop,
                    max_tokens=3000,
                )
            else:
                response = client.chat.completions.create(
                    model="openai.gpt-oss-120b-1:0",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.3,
                    stream=False,
                    stop=stop,
                    max_tokens=3000,
                )
        except RateLimitError:
            sleep(5)  
            print('rate limit error')
            return self.get_LLM_action(system_prompt, user_prompt, model, temperature, 
                                      json_format, seed, stop, max_tokens, actions)
        
        outputs = response.choices[0].message.content
        
        # Log token usage
        prompt_tokens = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens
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

    def get_LLM_query(self, system_prompt, user_prompt, temperature=0.7, model='gpt-4o', 
                      json_format=False, seed=None, stop=[], max_tokens=2000):
        client = OpenAI(
            base_url="https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1",
            api_key=os.getenv("AWS_BEARER_TOKEN_BEDROCK","")
        )
        
        try:
            output_padding = '\n{"' if json_format else ''
            
            response = client.chat.completions.create(
                model="openai.gpt-oss-120b-1:0",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt + output_padding}
                ],
                temperature=temperature,
                stream=False,
                stop=stop,
                max_tokens=max_tokens
            )
            outputs = response.choices[0].message.content
        except RateLimitError:
            sleep(5)  
            print('rate limit error')
            return self.get_LLM_query(system_prompt, user_prompt, temperature, model, 
                                     json_format, seed, stop, max_tokens)
        
        print(f"Raw message: '{outputs[:200]}'")
        
        if not outputs:
            print("WARNING: Empty response")
            return ("{}", True) if json_format else ("", False)
        
        # Log token usage
        prompt_tokens = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens
        self.completion_tokens += completion_tokens
        self.prompt_tokens += prompt_tokens
        
        # Save to JSON log
        self._save_token_log(
            method_name="get_LLM_query",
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


# Example usage
# if __name__ == "__main__":
#     player = GPTPlayer(token_log_file="token_usage.json")
    
#     # Make some API calls
#     response, is_json = player.get_LLM_action(
#         system_prompt="You are a helpful assistant that returns JSON.",
#         user_prompt="Give me a simple greeting in JSON format with a 'message' field.",
#         json_format=True
#     )
    
#     print("\nResponse:", response)
    
#     # Get token summary
#     summary = player.get_token_summary()
#     print("\nToken Usage Summary:")
#     print(json.dumps(summary, indent=2))


# from openai import OpenAI
# from time import sleep
# from openai import RateLimitError
# import os
# from dotenv import load_dotenv
# import json
# import re

# load_dotenv("/Users/kunkerdthaisong/poke-agent/pokechamp/.env")


# # def adapt_from_initial_systemprompt(initial_stategy_prompt:str,recent_system_prompt:str):
# #         client = OpenAI(
# #             base_url="https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1", 
# #             api_key=os.getenv("AWS_BEARER_TOKEN_BEDROCK","")
# #         )

# #         try:
# #             response = client.chat.completions.create(
# #             model="openai.gpt-oss-120b-1:0",
# #             messages=[
# #                 {"role": "system", "content": "your job is to adopt initial stategy pokemon teams to recent, answer for shortly"},
# #                 {"role": "user", "content": "initial: "+initial_stategy_prompt +"\n"+"recent:"+recent_system_prompt}
# #             ],
# #             temperature=0.3,
# #             stream=False,
# #             max_tokens=300,
# #         )
        
# #         except RateLimitError:
# #             sleep(3)  
# #             print('rate limit error')
# #             return adapt_from_initial_systemprompt(initial_stategy_prompt,recent_system_prompt)

# #         outputs=response.choices[0].message.content
# #         match = re.search(r'<reasoning>(.*?)</reasoning>', outputs, flags=re.DOTALL)
# #         if match:
# #             outputs = match.group(1).strip()
        
# #         return outputs
    

# class GPTPlayer():
#     def __init__(self, api_key=""):
#         if api_key == "":
#             self.api_key = os.getenv('AWS_BEARER_TOKEN_BEDROCK')
#         else:
#             self.api_key = api_key

#         self.completion_tokens = 0
#         self.prompt_tokens = 0

#     def get_LLM_action(self, system_prompt, user_prompt, model='gpt-4o', temperature=0.3, json_format=True, seed=None, stop=[], max_tokens=2000, actions=None) -> str:
    
#         client = OpenAI(
#             base_url="https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1", 
#             api_key=os.getenv("AWS_BEARER_TOKEN_BEDROCK","")
#         )

#         try:
#             if json_format:
#                 response = client.chat.completions.create(
#                     response_format={"type": "json_object"},
#                     model="openai.gpt-oss-120b-1:0",#openai.gpt-oss-120b-1:0"
#                     messages=[
#                         {"role": "system", "content": system_prompt},
#                         {"role": "user", "content": user_prompt}
#                     ],
#                     temperature=temperature,
#                     stream=False,
#                     stop=stop,
#                     max_tokens=1000,
#                 )
#             else:
#                 response = client.chat.completions.create(
#                     model="openai.gpt-oss-120b-1:0",
#                     messages=[
#                         {"role": "system", "content": system_prompt},
#                         {"role": "user", "content": user_prompt}
#                     ],
#                     temperature=temperature,
#                     stream=False,
#                     stop=stop,
#                     max_tokens=1000,
#                 )
#         except RateLimitError:
#             sleep(5)  
#             print('rate limit error')
#             return self.get_LLM_action(system_prompt, user_prompt, model, temperature, json_format, seed, stop, max_tokens, actions)
        
        
#         outputs = response.choices[0].message.content
        
#         # # Debug: print raw output
#         # print("=" * 80)
#         # print("Raw text output:", outputs)
#         # print("Finish reason:", response.choices[0].finish_reason)
#         # print("=" * 80)

#         # Log token usage
#         self.completion_tokens += response.usage.completion_tokens
#         self.prompt_tokens += response.usage.prompt_tokens
        
#         if json_format:
#             # Remove reasoning tags if present
#             #outputs = re.sub(r'<reasoning>.*?</reasoning>', '', outputs, flags=re.DOTALL).strip()
            
#             print("After removing reasoning:", outputs)
            
#             # Strategy 1: Try to parse the entire output as JSON first
#             # try:
#             #     parsed = json.loads(outputs)
#             #     print("✅ Successfully parsed entire output as JSON")
#             #     return json.dumps(parsed, ensure_ascii=False), True
#             # except json.JSONDecodeError:
#             #     print("⚠️ Full output is not valid JSON, trying extraction strategies...")
            
#             # Strategy 2: Look for JSON object starting with '{"'
#             json_start = outputs.find('{"')
#             if json_start >= 0:
#                 json_part = outputs[json_start:]
#                 # Use brace counting for proper extraction
#                 brace_count = 0
#                 end_idx = -1
#                 for i, char in enumerate(json_part):
#                     if char == '{':
#                         brace_count += 1
#                     elif char == '}':
#                         brace_count -= 1
#                         if brace_count == 0:
#                             end_idx = i + 1
#                             break
                
#                 if end_idx > 0:
#                     message_json = json_part[:end_idx]
#                     try:
#                         parsed = json.loads(message_json)
#                         print("✅ Strategy 2: Extracted JSON with brace counting")
#                         return json.dumps(parsed, ensure_ascii=False), True
#                     except json.JSONDecodeError:
#                         print("⚠️ Strategy 2 failed JSON validation")
            
#             # Strategy 3: Use regex to find JSON objects (original approach, improved)
#             matches = re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', outputs, flags=re.DOTALL)
#             if matches:
#                 all_jsons = []
#                 for json_content in matches:
#                     try:
#                         parsed = json.loads(json_content)
#                         all_jsons.append(parsed)
#                         print(f"✅ Strategy 3: Valid JSON found: {json_content[:100]}...")
#                     except json.JSONDecodeError:
#                         print(f"⚠️ Invalid JSON from regex: {json_content[:100]}...")
                        
#                         # Try cleaning malformed JSON
#                         cleaned = json_content
#                         cleaned = re.sub(r'\{+"', '{"', cleaned)
#                         cleaned = re.sub(r'"\{+', '"', cleaned)
#                         cleaned = re.sub(r'\{+",', '{', cleaned)
#                         cleaned = re.sub(r'\{+\}', '{}', cleaned)
#                         cleaned = re.sub(r'\{+', '{', cleaned)
#                         cleaned = re.sub(r'\}+', '}', cleaned)
#                         cleaned = re.sub(r'\{([^"]+)\{', r'{\1', cleaned)
#                         cleaned = re.sub(r'\{([^}]*)$', r'{\1}', cleaned)
#                         cleaned = cleaned.strip()

#                         if cleaned and cleaned != '{}':
#                             try:
#                                 parsed = json.loads(cleaned)
#                                 all_jsons.append(parsed)
#                                 print("✅ Cleaned malformed JSON successfully")
#                             except json.JSONDecodeError:
#                                 print(f"❌ Still invalid after cleaning: {cleaned[:100]}...")
#                         else:
#                             print("⚠️ Cleaned content empty, skipping")
                
#                 # Return depending on how many JSONs found
#                 if len(all_jsons) == 1:
#                     return json.dumps(all_jsons[0], ensure_ascii=False), True
#                 elif len(all_jsons) > 1:
#                     return json.dumps(all_jsons, ensure_ascii=False), True
            
#             # Strategy 4: Aggressive extraction - find ANY {...} pattern
#             all_json_candidates = re.finditer(r'\{', outputs)
#             for match in all_json_candidates:
#                 start = match.start()
#                 brace_count = 0
#                 for i in range(start, len(outputs)):
#                     if outputs[i] == '{':
#                         brace_count += 1
#                     elif outputs[i] == '}':
#                         brace_count -= 1
#                         if brace_count == 0:
#                             candidate = outputs[start:i+1]
#                             try:
#                                 parsed = json.loads(candidate)
#                                 print("✅ Strategy 4: Found valid JSON with aggressive search")
#                                 return json.dumps(parsed, ensure_ascii=False), True
#                             except json.JSONDecodeError:
#                                 continue
#                             break
            
#             # If all strategies fail
#             print("❌ All JSON extraction strategies failed")
#             print(f"Returning raw output: {outputs[:200]}...")
#             return outputs, True
        
#         return outputs, False


#     def get_LLM_query(self, system_prompt, user_prompt, temperature=0.7, model='gpt-4o', json_format=False, seed=None, stop=[], max_tokens=2000):
#         client = OpenAI(
#             base_url="https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1",
#             api_key=os.getenv("AWS_BEARER_TOKEN_BEDROCK","")
#         )
        
#         try:
#             output_padding = '\n{"' if json_format else ''
            
#             response = client.chat.completions.create(
#                 model="openai.gpt-oss-120b-1:0",
#                 messages=[
#                     {"role": "system", "content": system_prompt},
#                     {"role": "user", "content": user_prompt + output_padding}
#                 ],
#                 temperature=temperature,
#                 stream=False,
#                 stop=stop,
#                 max_tokens=max_tokens
#             )
#             outputs = response.choices[0].message.content
#         except RateLimitError:
#             sleep(5)  
#             print('rate limit error1')
#             return self.get_LLM_query(system_prompt, user_prompt, temperature, model, json_format, seed, stop, max_tokens)
        
#         # ADD DEBUG
#         print(f"Raw message: '{outputs}'")
        
#         if not outputs:
#             print("WARNING: Empty response")
#             return "{}", True if json_format else ("", False)
        
#         if json_format:
#             # Remove reasoning tags if present
#             #outputs = re.sub(r'<reasoning>.*?</reasoning>', '', outputs, flags=re.DOTALL).strip()
            
#             print("After removing reasoning:", outputs)
            
#             # Strategy 1: Try to parse the entire output as JSON first
#             # try:
#             #     parsed = json.loads(outputs)
#             #     print("✅ Successfully parsed entire output as JSON")
#             #     return json.dumps(parsed, ensure_ascii=False), True
#             # except json.JSONDecodeError:
#             #     print("⚠️ Full output is not valid JSON, trying extraction strategies...")
            
#             # Strategy 2: Look for JSON object starting with '{"'
#             json_start = outputs.find('{"')
#             if json_start >= 0:
#                 json_part = outputs[json_start:]
#                 # Use brace counting for proper extraction
#                 brace_count = 0
#                 end_idx = -1
#                 for i, char in enumerate(json_part):
#                     if char == '{':
#                         brace_count += 1
#                     elif char == '}':
#                         brace_count -= 1
#                         if brace_count == 0:
#                             end_idx = i + 1
#                             break
                
#                 if end_idx > 0:
#                     message_json = json_part[:end_idx]
#                     try:
#                         parsed = json.loads(message_json)
#                         print("✅ Strategy 2: Extracted JSON with brace counting")
#                         return json.dumps(parsed, ensure_ascii=False), True
#                     except json.JSONDecodeError:
#                         print("⚠️ Strategy 2 failed JSON validation")
            
#             # Strategy 3: Use regex to find JSON objects (original approach, improved)
#             matches = re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', outputs, flags=re.DOTALL)
#             if matches:
#                 all_jsons = []
#                 for json_content in matches:
#                     try:
#                         parsed = json.loads(json_content)
#                         all_jsons.append(parsed)
#                         print(f"✅ Strategy 3: Valid JSON found: {json_content[:100]}...")
#                     except json.JSONDecodeError:
#                         print(f"⚠️ Invalid JSON from regex: {json_content[:100]}...")
                        
#                         # Try cleaning malformed JSON
#                         cleaned = json_content
#                         cleaned = re.sub(r'\{+"', '{"', cleaned)
#                         cleaned = re.sub(r'"\{+', '"', cleaned)
#                         cleaned = re.sub(r'\{+",', '{', cleaned)
#                         cleaned = re.sub(r'\{+\}', '{}', cleaned)
#                         cleaned = re.sub(r'\{+', '{', cleaned)
#                         cleaned = re.sub(r'\}+', '}', cleaned)
#                         cleaned = re.sub(r'\{([^"]+)\{', r'{\1', cleaned)
#                         cleaned = re.sub(r'\{([^}]*)$', r'{\1}', cleaned)
#                         cleaned = cleaned.strip()

#                         if cleaned and cleaned != '{}':
#                             try:
#                                 parsed = json.loads(cleaned)
#                                 all_jsons.append(parsed)
#                                 print("✅ Cleaned malformed JSON successfully")
#                             except json.JSONDecodeError:
#                                 print(f"❌ Still invalid after cleaning: {cleaned[:100]}...")
#                         else:
#                             print("⚠️ Cleaned content empty, skipping")
                
#                 # Return depending on how many JSONs found
#                 if len(all_jsons) == 1:
#                     return json.dumps(all_jsons[0], ensure_ascii=False), True
#                 elif len(all_jsons) > 1:
#                     return json.dumps(all_jsons, ensure_ascii=False), True
            
#             # Strategy 4: Aggressive extraction - find ANY {...} pattern
#             all_json_candidates = re.finditer(r'\{', outputs)
#             for match in all_json_candidates:
#                 start = match.start()
#                 brace_count = 0
#                 for i in range(start, len(outputs)):
#                     if outputs[i] == '{':
#                         brace_count += 1
#                     elif outputs[i] == '}':
#                         brace_count -= 1
#                         if brace_count == 0:
#                             candidate = outputs[start:i+1]
#                             try:
#                                 parsed = json.loads(candidate)
#                                 print("✅ Strategy 4: Found valid JSON with aggressive search")
#                                 return json.dumps(parsed, ensure_ascii=False), True
#                             except json.JSONDecodeError:
#                                 continue
#                             break
        
#         return outputs, False



