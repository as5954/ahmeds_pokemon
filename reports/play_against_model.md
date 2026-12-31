# Playing against a trained model

`pokemon_3v3_pool_ppo/play_vs_3v3.py` runs a saved policy as a Showdown bot that you can play against in your browser. It's useful for the agent video, and for seeing how the different architectures choose their moves.

## Once, on your laptop

Showdown needs its packages installed:

```bash
cd ~/ahmed_pokemon
tar -xJf node-v22.20.0-linux-x64.tar.xz          # if the folder isn't there yet
export PATH="$PWD/node-v22.20.0-linux-x64/bin:$PATH"
cd pokemon-showdown && npm install && cd ..
```

## Each session

1. **Start a local server** and leave this terminal open:
   ```bash
   cd ~/ahmed_pokemon
   export PATH="$PWD/node-v22.20.0-linux-x64/bin:$PATH"
   cd pokemon-showdown && node pokemon-showdown start --no-security 8000
   ```
2. **Open the game:** go to `http://localhost:8000` in a browser and click **Choose name**. Any name works, for example `Human`. The page loads Showdown's normal web client, so you need internet access.
3. **Make your team.** In a second terminal, from the project folder:
   ```bash
   python pokemon_3v3_pool_ppo/play_vs_3v3.py --print-team garchomp,primarina,kingambit
   ```
   - In the Teambuilder, create a team in **[Gen 9] RL 3v3 Singles** and choose **Import from text**.
   - Only use Pokémon from the 12-species pool. The agent's features only describe those, so it would play blind against anything else. The script refuses names outside the pool.
   - Your first Pokémon leads. The format has no team preview, the same as in training.
4. **Start the bot.** It challenges you, and you accept in the browser:
   ```bash
   python pokemon_3v3_pool_ppo/play_vs_3v3.py --human Human --show-probs 3 \
     --weights runs/experiments/slot_20261208_165622/seed_42/policy.pt --bot-name ScorerBot
   ```

## Which model to load

Swap `--weights` and `--bot-name` for each model:

| Model | `--weights` |
|---|---|
| Untrained | `runs/experiments/baselines/untrained/slot_seed42.pt` |
| Flat | `runs/experiments/shared_20261208_155856/seed_42/policy.pt` |
| Flat+Critic | `runs/experiments/separate_20261218_144646/seed_42/policy.pt` |
| Scorer | `runs/experiments/slot_20261208_165622/seed_42/policy.pt` |
| Scorer-TB | `runs/experiments/slot_typebot_20261218_144651/seed_42/policy.pt` |

Any other `seed_*/policy.pt` works too. The bot always plays greedily (its most likely action), as in every evaluation in the report.

## Options

| Option | What it does |
|---|---|
| `--human NAME` | Your username on the local server (required) |
| `--weights PATH` | The policy to load |
| `--bot-name NAME` | The bot's username; it must differ from yours |
| `--team A,B,C` | The bot's team, lead first. Default: `swampert,corviknight,garchomp`. Pass `''` for a random team. |
| `--show-probs K` | Print the bot's top K choices with their probabilities, plus its value estimate, every turn |
| `--battles N` | Play N games in a row |
| `--accept` | Wait for you to challenge the bot, instead of the bot challenging you |
| `--port P` | Local Showdown port (default 8000) |
| `--print-team A,B,C` | Print import text for these three pool Pokémon and exit |

## What `--show-probs` shows

These are from test games with the same team for you (Garchomp, Primarina, Kingambit) and the same bot team:

```
ScorerBot  Turn 1: move icepunch      [move icepunch 74%, move protect 16%, move waterfall 6%; value +0.19]
FlatBot    Turn 1: switch Corviknight [switch Corviknight 69%, move protect 24%, move icepunch 7%; value +0.01]
```

- **Scorer** opened with Ice Punch, which is 4× super-effective against Garchomp.
- **Flat** switched out instead.
- **The value** is the model's estimate of how well the game is going for it. It rises as the bot pulls ahead.

Showing these lines next to the battle in the video makes the difference between architectures visible: which move each one favours, and how confident it is.

## Using it in the video

- **Human games are illustrations, not results.** A human plays differently every game. For a fair side-by-side, use `experiments/record_replays.py`: it plays several models on the same teams against the same scripted opponent, for example `--policy untrained=… --policy flat=… --policy scorer=…`. Then add a short human game as a demo.
- **Show the evidence.** Keep the measured win rates on screen, and don't pick only the games the model won.
- **Informal evaluation:** if the group plays a few games each against two models, report it as informal. With about 30 games, a win rate is only accurate to about ±18 points.
- **Players:** keep it to group members. Using outside volunteers as research participants may need ethics approval.
