<h1 align="center">World Models as Version Spaces:<br>Safe Tool Use under Hidden Rules</h1>

![VERSA infers hidden rules from tool interactions and uses them to choose whether to execute a plan, stop, or query.](./overview.png)

To reproduce the VERSA row of Table 1, run the following on Linux with Python 3.13 and an NVIDIA GPU.

```bash
python -m pip install -r requirements.txt
python evaluate.py
```

## 🗂️ Repository structure

```text
VERSA/
├── checkpoints/
│   ├── retail/          # Retail evaluation weights
│   ├── airline/         # Airline evaluation weights
│   └── pretrained/      # Initial weights for Retail adaptation
├── data/
│   ├── retail/          # Test tasks, training worlds and synthetic replay
│   └── airline/         # Test tasks and training worlds
├── versa/
│   ├── spec.py          # Tool definitions, rule configurations and costs
│   ├── environment.py   # Retail and Airline tool execution
│   ├── dataset.py       # Training and validation batch sampling
│   ├── models.py        # Flow posterior and rule-conditioned transition model
│   ├── losses.py        # Flow matching and transition prediction losses
│   ├── simulator.py     # Plan rollouts and settlement of delayed effects
│   └── planner.py       # Risk checks, plan selection, stopping and queries
├── third_party/         # Upstream τ-bench license
├── prepare_data.py      # Generate training trajectories for each domain
├── train.py             # Adapt Retail or train Airline from scratch
├── evaluate.py          # Evaluate the supplied or retrained checkpoints
└── requirements.txt     # Python dependencies
```

## Citation

```bibtex
@inproceedings{xu2027versa,
  title     = {World Models as Version Spaces: Safe Tool Use under Hidden Rules},
  author    = {Yi Xu and Qiang Chen and Jian Yang and
               Sijin Wang and Yi Chen and Xin Cao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
