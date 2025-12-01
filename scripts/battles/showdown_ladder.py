import asyncio
from time import sleep
from tqdm import tqdm
import argparse
import os

import sys
from pathlib import Path
# Add the pokechamp directory to the path
pokechamp_dir = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(pokechamp_dir))

# DEBUG: Print the paths
print(f"Current file: {Path(__file__).resolve()}")
print(f"Project root: {pokechamp_dir}")
print(f"sys.path[0]: {sys.path[0]}")
print(f"poke_env exists: {(pokechamp_dir / 'poke_env').exists()}")
print(f"common.py exists: {(pokechamp_dir / 'common.py').exists()}")

from common import *

import random
import numpy as np
import os
import importlib
import inspect


#from common import *
from poke_env.player.team_util import get_llm_player, get_metamon_teams, load_random_team,get_my_teams

parser = argparse.ArgumentParser()
parser.add_argument("--temperature", type=float, default=0.3)
parser.add_argument("--prompt_algo", default="io", choices=prompt_algos)
parser.add_argument("--battle_format", default="gen9ou", choices=["gen8randombattle", "gen8ou", "gen9ou", "gen9randombattle"])
parser.add_argument("--backend", type=str, default="claude-sonnet-4-5-20250929", choices=[
    "claude","claude-sonnet-4-5-20250929","claude-sonnet-4-5-20250929",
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
parser.add_argument("--N", type=int, default=50)
args = parser.parse_args()

os.makedirs("./battle_log/pokeagent_ladder",exist_ok=True)

async def main():
    
    #teamloader = get_metamon_teams(args.battle_format, "competitive")
    teamloader = get_my_teams()

    if not 'random' in args.battle_format:

        team_select,team_select_path=teamloader.yield_team(battle="human")

        player = get_llm_player(args, 
                            args.backend, 
                            args.prompt_algo, 
                            args.name, 
                            device=args.device,
                            battle_format=args.battle_format, 
                            online=True, 
                            USERNAME=args.USERNAME, 
                            PASSWORD=args.PASSWORD,
                            team_file_path=team_select_path)
        
        player.set_teamloader(teamloader)
        player.update_team(team_select)

        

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
            team_select,team_select_path=teamloader.yield_team(battle="human")
            player.update_team(team_select)
            player.update_team_path(team_select_path)
        sleep(30)
        pbar.set_description(f"{wins/(i+1)*100:.2f}%")
        pbar.update(1)
        print(winner)
        player.reset_battles()
    print(f'player 2 winrate: {wins/n_challenges*100}')

if __name__ == "__main__":
    asyncio.run(main())