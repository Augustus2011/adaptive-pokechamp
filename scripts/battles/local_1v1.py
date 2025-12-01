import asyncio
from tqdm import tqdm
import os
import sys
import argparse

import sys
from pathlib import Path

# Add the pokechamp directory to the path
pokechamp_dir = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(pokechamp_dir))

from common import *
from poke_env.player.team_util import get_llm_player, get_metamon_teams, load_random_team,get_my_teams,get_ai_teams

#env
from dotenv import load_dotenv
load_dotenv("/Users/kunkerdthaisong/poke-agent/pokechamp/.env")


parser = argparse.ArgumentParser()

PNUMBER1="01"

# Player arguments
parser.add_argument("--player_prompt_algo", default="io", choices=prompt_algos)
parser.add_argument("--player_backend", type=str, default="claude-haiku-4-5-20251001", choices=[
    "claude","claude-haiku-4-5-20251001",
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
    "ollama/gpt-oss:20b", "ollama/llama3.1:8b", "ollama/mistral", "ollama/qwen2.5", "ollama/gemma3:4b",
    # Local models (via OpenRouter)
    "llama", 'None'
])
parser.add_argument("--player_name", type=str, default='pokechamp', choices=bot_choices) #tom-agent
parser.add_argument("--player_device", type=int, default=0)

# Opponent arguments
parser.add_argument("--opponent_prompt_algo", default="io", choices=prompt_algos)
parser.add_argument("--opponent_backend", type=str, default="claude-haiku-4-5-20251001", choices=[
    "claude","claude-haiku-4-5-20251001","claude-sonnet-4-5-20250929",
    # OpenAI models
    "gpt-4o-mini", "gpt-4o", "gpt-4o-2024-05-13", "gpt-4-turbo", "gpt-4", "gpt-3.5-turbo",
    # Anthropic models
    "anthropic/claude-3.5-sonnet", "anthropic/claude-3-opus", "anthropic/claude-3-haiku",
    # Google models
    "google/gemini-pro", "gemini-2.0-flash", "gemini-2.0-pro", "gemini-2.0-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro",
    # Ollama models
    "ollama/gpt-oss:20b", "ollama/llama3.1:8b", "ollama/mistral", "ollama/qwen2.5",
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
    # Local models (via OpenRouter)
    "llama", 'None'
])
parser.add_argument("--opponent_name", type=str, default='pokechamp', choices=bot_choices) #bot-tom-p2
parser.add_argument("--opponent_device", type=int, default=0)

# Shared arguments
parser.add_argument("--temperature", type=float, default=0.2)
parser.add_argument("--battle_format", default="gen9ou", choices=["gen8randombattle", "gen8ou", "gen9ou", "gen9randombattle", "gen9vgc2024regg"])
parser.add_argument("--log_dir", type=str, default="./battle_log/one_vs_one")
parser.add_argument("--N", type=int, default=40)

os.makedirs("./battle_log/one_vs_one/",exist_ok=True) #"./battle_log/one_vs_one/tom-p1-squrtle"
args = parser.parse_args()

async def main():
    # Use old teamloader for player, modern for opponent
    #player_teamloader = get_metamon_teams(args.battle_format, "competitive")

    opponent_teamloader=get_ai_teams()
    x,file=opponent_teamloader.yield_team(battle="ai")

    opponent = get_llm_player(args, 
                                args.opponent_backend, 
                                args.opponent_prompt_algo, 
                                args.opponent_name, 
                                device=args.opponent_device,
                                PNUMBER1=PNUMBER1 + '2',  # for name uniqueness locally
                                battle_format=args.battle_format,
                                USERNAME="",
                                PASSWORD="",
                                online=False,
                                team_file_path=file)
    
    #opponent_teamloader = get_my_teams()#get_ai_teams() #get_metamon_teams(args.battle_format, "modern_replays")
    opponent.set_teamloader(opponent_teamloader)
    opponent.update_team(x)

    if not 'random' in args.battle_format:

        player_teamloader=get_my_teams()
        team_select,team_select_path=player_teamloader.yield_team(battle="human")
        
        player = get_llm_player(args, 
                            args.player_backend, 
                            args.player_prompt_algo, 
                            args.player_name, 
                            device=args.player_device,
                            PNUMBER1=PNUMBER1,  # for name uniqueness locally
                            battle_format=args.battle_format,
                            USERNAME="",#os.getenv("SHOWNDOWN_USERNAME"),
                            PASSWORD="",#os.getenv("SHOWNDOWN_PASSWORD"),
                            online=False,
                            team_file_path=team_select_path)
        player.set_teamloader(player_teamloader)
        player.update_team(team_select)


        
        #updata_p_t=player_teamloader.yield_team(battle="human")
        #player_team_path=player_teamloader.team_path

        # player.update_team(player_teamloader.yield_team(battle="ai"))
        # opponent.update_team(opponent_teamloader.yield_team(battle="ai"))

    # play against bot for five battles
    N = args.N
    pbar = tqdm(total=N)
    for i in range(N):
        x = np.random.randint(0, 100)
        if x > 50:
            await player.battle_against(opponent, n_battles=1)
        else:
            await opponent.battle_against(player, n_battles=1)
        if not 'random' in args.battle_format:
            team_select,team_select_path=player_teamloader.yield_team(battle="human")
            player.update_team(team_select)
            player.update_team_path(team_select_path)

            x,f=opponent_teamloader.yield_team(battle="ai")
            opponent.update_team(x)
        pbar.set_description(f"{player.win_rate*100:.2f}%")
        pbar.update(1)
    print(f'player winrate: {player.win_rate*100}')

if __name__ == "__main__":
    asyncio.run(main())
