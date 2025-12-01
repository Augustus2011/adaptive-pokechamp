import asyncio
from time import sleep
from tqdm import tqdm
import argparse
import os, sys

# Add the current directory to Python path (since we're in project root)
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, project_root)


import random
import numpy as np
import os
import importlib
import inspect

prompt_algos = [
    "io", 
    "sc", 
    "cot", 
    "tot", 
    "minimax", 
    "heuristic", 
    'max_power',
    'one_step',
    'random'
    ]

def get_available_bots():
    """Get a list of all available bot names from the bots folder."""
    bot_names = []
    bots_dir = os.path.join(os.path.dirname(__file__), 'bots')
    
    if not os.path.exists(bots_dir):
        return bot_names
    
    # Look for Python files in the bots directory
    for filename in os.listdir(bots_dir):
        if filename.endswith('.py') and not filename.startswith('__'):
            # Remove .py extension and _bot suffix to get the bot name
            bot_name = filename[:-3]  # Remove .py
            if bot_name.endswith('_bot'):
                bot_name = bot_name[:-4]  # Remove _bot suffix
            bot_names.append(bot_name)
    
    return bot_names

# Get available bot names from the bots folder
available_bots = get_available_bots()

# Combine built-in bots with custom bots
bot_choices = ['pokechamp', 'pokellmon', 'one_step', 'abyssal', 'max_power', 'random'] + available_bots

PNUMBER1 = str(np.random.randint(0,10000))
print(PNUMBER1)
seed = 100
random.seed(seed)
np.random.seed(seed)

#from common import *
from poke_env.player.team_util import get_llm_player, get_metamon_teams, load_random_team,get_my_teams

parser = argparse.ArgumentParser()
parser.add_argument("--temperature", type=float, default=0.4)
parser.add_argument("--prompt_algo", default="io", choices=prompt_algos)
parser.add_argument("--battle_format", default="gen9ou", choices=["gen8randombattle", "gen8ou", "gen9ou", "gen9randombattle"])
parser.add_argument("--backend", type=str, default="claude", choices=[
    "claude",
    # OpenAI models
    "gpt-4o-mini", "gpt-4o", "gpt-4o-2024-05-13", "gpt-4-turbo", "gpt-4", "gpt-3.5-turbo",
    # Anthropic models
    "anthropic/claude-3.5-sonnet", "anthropic/claude-3-opus", "anthropic/claude-3-haiku",
    # Google models
    "google/gemini-pro", "gemini-2.0-flash", "gemini-2.0-pro", "gemini-2.0-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro",
    # Meta models
    "meta-llama/llama-3.1-70b-instruct", "meta-llama/llama-3.1-8b-instruct",
    # Mistral models
    "mistralai/mistral-7b-instruct", "mistralai/mixtral-8x7b-instruct",
    # Cohere models
    "cohere/command-r-plus", "cohere/command-r",
    # Perplexity models
    "perplexity/llama-3.1-sonar-small-128k", "perplexity/llama-3.1-sonar-large-128k",
    # DeepSeek models
    "deepseek-ai/deepseek-coder-33b-instruct", "deepseek-ai/deepseek-llm-67b-chat",
    # Microsoft models
    "microsoft/wizardlm-2-8x22b", "microsoft/phi-3-medium-128k-instruct",
    # Ollama models
    "ollama/gpt-oss:20b", "ollama/llama3.1:8b", "ollama/qwen2.5:32b", "ollama/gemma3:4b", "ollama/gemma3:27b",
    # Local models (via OpenRouter)
    "llama", 'None'
])
parser.add_argument("--log_dir", type=str, default="./battle_log/ladder")
parser.add_argument("--device", type=int, default=0)
parser.add_argument("--name", type=str, default='pokechamp')
parser.add_argument("--USERNAME", type=str, default='PAC-August')
parser.add_argument("--PASSWORD", type=str, default='Maduza_2013')
parser.add_argument("--N", type=int, default=100)
args = parser.parse_args()

os.makedirs("./battle_log/ladder",exist_ok=True)

async def main():
    player = get_llm_player(args, 
                            args.backend, 
                            args.prompt_algo, 
                            args.name, 
                            device=args.device,
                            battle_format=args.battle_format, 
                            online=True, 
                            USERNAME=args.USERNAME, 
                            PASSWORD=args.PASSWORD)
    
    #teamloader = get_metamon_teams(args.battle_format, "competitive")
    teamloader = get_my_teams()
    print(teamloader.team_file_dir)
    print(teamloader.team_files)
    if not 'random' in args.battle_format:
        # Set teamloader on player for rejection recovery
        player.set_teamloader(teamloader)
        player.update_team(teamloader.yield_team(battle="ai"))

    # Playing n_challenges games on the ladder
    n_challenges = args.N
    pbar = tqdm(total=n_challenges)
    wins = 0
    for i in range(n_challenges):
        print('starting ladder')
        await player.ladder(1)
        winner = 'opponent'
        if player.win_rate > 0: 
            winner = args.name
            wins += 1
        if not 'random' in args.battle_format:
            player.update_team(teamloader.yield_team())
        sleep(30)
        pbar.set_description(f"{wins/(i+1)*100:.2f}%")
        pbar.update(1)
        print(winner)
        player.reset_battles()
    print(f'player 2 winrate: {wins/n_challenges*100}')

if __name__ == "__main__":
    asyncio.run(main())