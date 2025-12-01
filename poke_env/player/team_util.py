from poke_env.data.download import download_teams
from poke_env.player.player import Player
from poke_env.player.baselines import AbyssalPlayer, MaxBasePowerPlayer, OneStepPlayer
from poke_env.player.random_player import RandomPlayer
from poke_env.ps_client.account_configuration import AccountConfiguration
from poke_env.ps_client.server_configuration import ShowdownServerConfiguration,PokeAgentServerConfiguration,LocalhostServerConfiguration
from poke_env.teambuilder import Teambuilder
from numpy.random import randint
import importlib
import inspect
import os
import random

class TeamSet(Teambuilder):
    """Sample from a directory of Showdown team files.

    A simple wrapper around poke-env's Teambuilder that randomly samples a team from a
    directory of team files.

    Args:
        team_file_dir: The directory containing the team files (searched recursively).
            Team files are just text files in the standard Showdown export format. See
            https://pokepast.es/syntax.html for details.
        battle_format: The battle format of the team files (e.g. "gen1ou", "gen2ubers",
            etc.). Note that we assume files have a matching extension (e.g.
            "any_name.gen1ou_team").
    """

    def __init__(self, team_file_dir: str, battle_format: str):
        super().__init__()
        self.team_file_dir = team_file_dir
        self.battle_format = battle_format
        self.team_files = self._find_team_files()
        self.team_path=""

    def _find_team_files(self):
        import glob
        team_files = []
        team_files=glob.glob(self.team_file_dir+"/*.txt")
        # for root, _, files in os.walk(self.team_file_dir):
        #     for file in files:
        #         if file.endswith(f".{self.battle_format}_team"):
        #             team_files.append(os.path.join(root, file))
        return team_files

    def yield_team(self,battle:str="human"):
        if battle=="human":
            file=random.choice([
                "/Users/kunkerdthaisong/poke-agent/pokechamp/poke_env/data/static/teams/myteams/where-is-my-life.txt","/Users/kunkerdthaisong/poke-agent/pokechamp/poke_env/data/static/teams/myteams/focus.txt","/Users/kunkerdthaisong/poke-agent/pokechamp/poke_env/data/static/teams/myteams/august.txt","/Users/kunkerdthaisong/poke-agent/pokechamp/poke_env/data/static/teams/myteams/triple-sand.txt"])
            self.team_path=file
            
        elif battle=="ai":
            import glob
            file = random.choice(glob.glob("/Users/kunkerdthaisong/poke-agent/pokechamp/poke_env/data/static/teams/gen9ou*.txt"))

        with open(file, "r") as f:
            team_data = f.read()
        team = self.parse_showdown_team(team_data)
        for mon in team:
            if mon.species is not None:
                mon.nickname = mon.species
        return self.join_team(team),file

def get_metamon_teams(battle_format: str, set_name: str="modern_replays") -> TeamSet:
    """
    Download a set of teams from huggingface (if necessary) and return a TeamSet.

    Args:
        battle_format: The battle format of the team files (e.g. "gen1ou", "gen2ubers", etc.).
        set_name: The name of the set of teams to download. See the README for options.
    """
    if set_name not in {
        "competitive",
        "paper_replays",
        "paper_variety",
        "modern_replays",
        "modern_replays_v2",
        "pokeagent_modern_replays",
    }:
        raise ValueError(
            f"Invalid set name: {set_name}. Must be one of: competitive, paper_replays, paper_variety, modern_replays"
        )
    path = download_teams(battle_format, set_name=set_name)
    if not os.path.exists(path):
        raise ValueError(
            f"Cannot locate valid team directory for format {battle_format} at path {path}"
        )
    return TeamSet(path, battle_format)

def get_my_teams(path:str="/Users/kunkerdthaisong/poke-agent/pokechamp/poke_env/data/static/teams/myteams",battle_format="gen9ou")->TeamSet:
    return TeamSet(path,battle_format)

def get_ai_teams(path:str="/Users/kunkerdthaisong/poke-agent/pokechamp/poke_env/data/static/teams/ai",battle_format="gen9ou")->TeamSet:
    return TeamSet(path,battle_format)


def load_random_team(id=None):
    if id == None:
        team_id = randint(1, 14)
    else:
        team_id = id
    with open(f'/Users/kunkerdthaisong/poke-agent/pokechamp/poke_env/data/static/teams/gen9ou{team_id}.txt', 'r') as f:
        team = f.read()
    return team

def get_custom_bot_class(bot_name: str):
    """
    Get a custom bot class by name from the bots folder.
    
    Args:
        bot_name: The name of the bot (without _bot suffix)
        
    Returns:
        The bot class if found, None otherwise
    """
    from pokechamp.llm_player import LLMPlayer
    try:
        # Import the bot module
        module_name = f"bots.{bot_name}_bot"
        module = importlib.import_module(module_name)
        
        # Find the bot class in the module
        for name, obj in inspect.getmembers(module):
            if (inspect.isclass(obj) and 
                issubclass(obj, LLMPlayer) and 
                obj != LLMPlayer):
                return obj
        
        return None
    except ImportError:
        return None

def get_llm_player(args, 
                   backend: str, 
                   prompt_algo: str, 
                   name: str, 
                   KEY: str='', 
                   battle_format='gen9ou',
                   llm_backend=None, 
                   device=0,
                   PNUMBER1: str='', 
                   USERNAME: str='PAC-August', 
                   PASSWORD: str='Maduza_2013', 
                   online: bool=False,
                   team_file_path: str= None) -> Player:
    from pokechamp.llm_player import LLMPlayer
    from pokechamp.prompts import prompt_translate, state_translate2
    
    server_config = None #LocalhostServerConfiguration
    if online:
        server_config = ShowdownServerConfiguration#PokeAgentServerConfiguration,#ShowdownServerConfiguration
    if USERNAME == '':
        USERNAME = 'PAC-August'
    if name == 'abyssal':
        return AbyssalPlayer(battle_format=battle_format,
                            account_configuration=AccountConfiguration(f'{USERNAME}', PASSWORD),
                            server_configuration=server_config
                            )
    elif name == 'max_power':
        return MaxBasePowerPlayer(battle_format=battle_format,
                            account_configuration=AccountConfiguration(f'{USERNAME}', PASSWORD),
                            server_configuration=server_config
                            )
    elif name == 'random':
        return RandomPlayer(battle_format=battle_format,
                            account_configuration=AccountConfiguration(f'{USERNAME}', PASSWORD),
                            server_configuration=server_config
                            )
    elif name == 'one_step':
        return OneStepPlayer(battle_format=battle_format,
                            account_configuration=AccountConfiguration(f'{USERNAME}', PASSWORD),
                            server_configuration=server_config
                            )
    elif 'pokellmon' in name:
        return LLMPlayer(battle_format=battle_format,
                       api_key=KEY,
                       backend=backend,
                       temperature=args.temperature,
                       prompt_algo=prompt_algo,
                       log_dir=args.log_dir,
                       account_configuration=AccountConfiguration(f'{USERNAME}{PNUMBER1}', PASSWORD),
                       server_configuration=server_config,
                       save_replays=args.log_dir,
                       device=device,
                       llm_backend=llm_backend)
    elif 'pokechamp' in name:
        return LLMPlayer(battle_format=battle_format,
                       api_key=KEY,
                       backend=backend,
                       temperature=args.temperature,
                       prompt_algo=prompt_algo,
                    #    prompt_algo="minimax",
                       log_dir=args.log_dir,
                       account_configuration=AccountConfiguration(f'{USERNAME}{PNUMBER1}', PASSWORD),
                       server_configuration=server_config,
                       save_replays=args.log_dir,
                       prompt_translate=state_translate2,
                       device=device,
                       llm_backend=llm_backend,
                       team_txt_path= team_file_path
                       )
    
    elif 'tom-agent' in name: #our agent to test
        return LLMPlayer(battle_format=battle_format,
                       api_key=KEY,
                       backend=backend,
                       temperature=args.temperature,
                       prompt_algo=prompt_algo,#"io","minimax",
                       log_dir=args.log_dir,
                       account_configuration=AccountConfiguration(f'{USERNAME}', PASSWORD),
                       server_configuration=server_config,
                       save_replays=args.log_dir,
                       prompt_translate=state_translate2,
                       device=device,
                       llm_backend=llm_backend,
                       team_txt_path= team_file_path
                       )
    
    elif "bot-tom-p2" in name: #bot fixed move but written in llm player
        return LLMPlayer(battle_format=battle_format,
                       api_key=KEY,
                       backend=backend,
                       temperature=args.temperature,
                       prompt_algo=prompt_algo,#"io","minimax",
                       log_dir=args.log_dir,
                       account_configuration=AccountConfiguration(f'{USERNAME}', PASSWORD),
                       server_configuration=server_config,
                       save_replays=args.log_dir,
                       prompt_translate=state_translate2,
                       device=device,
                       llm_backend=llm_backend,
                       team_txt_path= team_file_path
                       )
    
    
    else:
        # Try to find a custom bot in the bots folder
        # custom_bot_class = get_custom_bot_class(name)
        # if custom_bot_class:
            # return custom_bot_class(
            #     battle_format=battle_format,
            #     api_key=KEY,
            #     backend=backend,
            #     temperature=args.temperature,
            #     log_dir=args.log_dir,
            #     account_configuration=AccountConfiguration(f'{USERNAME}{PNUMBER1}', PASSWORD),
            #     server_configuration=server_config,
            #     save_replays=args.log_dir,
            #     device=device,
            #     llm_backend=llm_backend
            # )

        LLMPlayer(battle_format=battle_format,
                    api_key=KEY,
                    backend=backend,
                    temperature=args.temperature,
                    prompt_algo=prompt_algo,
                #    prompt_algo="minimax",
                #    prompt_algo="io",
                    log_dir=args.log_dir,
                    account_configuration=AccountConfiguration(f'{USERNAME}{PNUMBER1}', PASSWORD),
                    server_configuration=server_config,
                    save_replays=args.log_dir,
                #    prompt_translate=prompt_translate,
                    prompt_translate=state_translate2,
                    device=device,
                    llm_backend=llm_backend,
                    team_txt_path=team_file_path)
        # else:
        #     raise ValueError(f'Bot not found: {name}')