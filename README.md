# Flappy Bird Deep Q-Learning Agent

This repository contains the Jupyter Notebook for training and evaluating a **Deep Q-Learning (DQN)** agent to play the **Flappy Bird** game.

Youtube video link：https://youtu.be/uA6iLdWU7fM


<p align="center">
  <img src="game.png" alt="game image" width="250" style="margin-right: 20px;">
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="game demaonstration.gif" alt="game demonstration" width="250">
</p>


## Run in Jupyter Notebook

### Anaconda Navigator

Select your Python environment on **Home** and launch **Jupyter Notebook**.
Browse to the project folder and open either notebook with **Python 3 (ipykernel)**.
Use **Kernel → Restart Kernel and Run All Cells** after changing the shared Python files.
If the project dependencies are already installed, no installation cell is needed.
The notebooks also ran with Anaconda Python 3.12.4 and Notebook 7.0.8.

### Fresh environment on macOS

For a separate installation, use Python 3.12 and run these commands in the repository directory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m notebook
```

Select the Python kernel from this environment. In an existing notebook, use
`%pip install -r requirements.txt` in a dedicated kernel and restart it before running all cells.
Keep the notebooks beside `agent.py`, `dqn.py`, `experience_replay.py` and `hyperparameters.yml`.

- Open [Play flappybird.ipynb](Play%20flappybird.ipynb) and choose **Run All** to evaluate the saved model over three episodes. Set `watch = True` in the last cell for one desktop game with sound. The default works without a display or audio device.
- Open [agent.ipynb](agent.ipynb) and choose **Run All** to train each configuration for eight short episodes, reload its final weights, evaluate it and plot the losses. Adjust `episodes`, `max_steps` and `seed` in the first code cell. The temporary runs are discarded after evaluation.
- Run `python -B -m unittest -v` for target calculations, gradient updates, replay, model loading, truncation, rendering and sound checks.

## Methods

[Agent](agent.py) samples the replay buffer after each episode once it holds more than one batch.
Each transition has one TD target. Terminal states use the reward alone. A time limit ends the episode while retaining the bootstrap term.

| Configuration | double | dueling | Next action selection | Q network |
| --- | --- | --- | --- | --- |
| DQN | False | False | Target | Plain |
| Double DQN | True | False | Policy | Plain |
| Dueling DQN | False | True | Target | Value and advantage |
| YAML default | True | True | Policy | Value and advantage |

The target network evaluates the selected action in all cases. The [dueling network](dqn.py)
combines the state value with each action's advantage minus the mean advantage over actions.
The two flags can be set independently, for example `Agent(double=True, dueling=False)`.

## Saved model and new experiments

The original [training log](runs/flappybird1.log), [plot](runs/flappybird1.png) and
`runs/flappybird1.pt` stay together. The checkpoint contains policy weights for 12 inputs
(`use_lidar: false`), 512 first-layer units and two actions with the dueling head.
Plain DQN and plain Double DQN need their own weights. The Double DQN flag affects training only.

To keep a run, use the last cell of `agent.ipynb` or run this in a new cell.

```python
from agent import Agent

agent = Agent("flappybird1")
history = agent.run(is_training=True, episodes=1000, checkpoint=agent.pretrained)
print(agent.run_dir)
results = agent.run(is_training=False, checkpoint=agent.run_dir / "last.pt")
```

Omit `checkpoint` in training for fresh weights. A warm start loads only the policy.
Replay, Adam and epsilon start fresh. Each training call writes the best policy,
its log and the final updated `last.pt` under a new `runs/experiments/` directory.
An explicit `output_dir` must be a new directory. Evaluation defaults to the bundled checkpoint.
