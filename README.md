# adaptive-pokechamp
<!-- project badges -->

[![Source Code](https://img.shields.io/badge/Code-GitHub-black?logo=github&logoColor=white&style=flat)](https://github.com/sethkarten/pokechamp)

Our proposed method, which enables the agent to dynamically update its own system prompt at the start of each turn, successfully transforms the LLM into a viable defensive player. We identify model GPTOSS120b as the most proficient in strategic adherence and predictive reasoning.


This is the implementation form the original ["PokéChamp"](https://github.com/sethkarten/pokechamp)



## 🏗️ Architecture

The codebase is organized into several clean modules:

```
pokechamp/
├── pokechamp/           # 🧠 LLM player implementation
│   ├── llm_player.py    # Core LLM player class
│   ├── gpt_player.py    # OpenAI GPT backend
│   ├── llama_player.py  # Meta LLaMA backend  
│   ├── gemini_player.py # Google Gemini backend
│   ├── openrouter_player.py # OpenRouter API backend
│   ├── prompts.py       # Battle prompts & algorithms
│   └── translate.py     # Battle translation utilities
├── bayesian/            # 🔮 Bayesian prediction system
│   ├── pokemon_predictor.py    # Pokemon team predictions
│   ├── team_predictor.py       # Bayesian team predictor
│   └── live_battle_predictor.py # Live battle predictions
├── scripts/             # 🚀 Battle execution scripts
│   ├── battles/         # Battle runners (local_1v1.py, etc.)
│   ├── evaluation/      # Evaluation tools
│   └── training/        # Dataset processing
├── poke_env/            # ⚔️ Core battle engine (LLM-independent)
├── bots/                # 🤖 Custom bot implementations
└── tests/               # ✅ Comprehensive test suite
```

**Key Benefits:**
- **Clean separation**: Core battle engine (`poke_env`) is independent of LLM code
- **Modular design**: Each component has clear responsibilities
- **Extensible**: Easy to add new LLM backends or battle algorithms
- **Testable**: Comprehensive test coverage for all functionality

## 🚀 Quick Start

### Requirements

```sh
conda create -n pokechamp python=3.12
conda activate pokechamp
pip install -r requirements.txt
```

### Battle Any Agent Against Any Agent
```sh
python local_1v1.py --player_name pokechamp --opponent_name random
```



## 🤖 Available Bots

### Built-in Bots
- `pokechamp` - Main PokéChamp agent using io algorithm with prompt adoptation
- `pokellmon` - LLM-based agent with various prompt algorithms
- `abyssal` - Abyssal Bot baseline
- `max_power` - Maximum base power move selection
- `one_step` - One-step lookahead agent
- `random` - Random move selection

### Custom Bots
- `starter_kit` - Example LLM-based bot for creating custom implementations

### Creating Custom Bots

1. Create `bots/my_bot_bot.py`
2. Inherit from `LLMPlayer`:

```python
from pokechamp.llm_player import LLMPlayer

class MyCustomBot(LLMPlayer):
    def choose_move(self, battle):
        # Implement your strategy
        return self.choose_random_move(battle)
```

### Live Battle Predictions
```sh
python bayesian/live_battle_predictor.py
```

Shows turn-by-turn Bayesian predictions with probabilities for unrevealed Pokemon, predicted moves, items, and EVs.

## 🎯 Battle Execution

### Local 1v1 Battles
```sh
# Basic battle
python scripts/battles/local_1v1.py --player_name pokechamp --opponent_name random

# Custom backends
python scripts/battles/local_1v1.py --player_name starter_kit --player_backend gpt-4o
```

### Human vs Agent
```sh
python scripts/battles/human_agent_1v1.py
```

### Ladder Battles
```sh
python scripts/battles/showdown_ladder.py --USERNAME $USERNAME --PASSWORD $PASSWORD
```


## 🙏 Acknowledgments
thank you dr.nutchanon yongsatianchot and natthasit wongprang for their apis

## 📖 Citation

```bibtex
@article{karten2025pokechamp,
  title={PokéChamp: an Expert-level Minimax Language Agent},
  author={Karten, Seth and Nguyen, Andy Luu and Jin, Chi},
  journal={arXiv preprint arXiv:2503.04094},
  year={2025}
}

@inproceedings{karten2025pokeagent,
  title        = {The PokeAgent Challenge: Competitive and Long-Context Learning at Scale},
  author       = {Karten, Seth and Grigsby, Jake and Milani, Stephanie and Vodrahalli, Kiran
                  and Zhang, Amy and Fang, Fei and Zhu, Yuke and Jin, Chi},
  booktitle    = {NeurIPS Competition Track},
  year         = {2025},
  month        = apr,
}
```
