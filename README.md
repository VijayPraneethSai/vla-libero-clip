# VLA Action-Prediction with a Frozen Vision-Language Backbone

An action-prediction model for robotic manipulation that pairs a **frozen**
CLIP vision-language backbone (`openai/clip-vit-base-patch32`, no
fine-tuning) with a prediction head **trained entirely from scratch**,
mapping dual-camera RGB observations, a natural-language task instruction,
and robot proprioception to a continuous 7-DoF action.

## Data

[LIBERO-10](https://huggingface.co/datasets/lerobot/libero_10) (via
[LeRobot](https://github.com/huggingface/lerobot)), a long-horizon
robot-manipulation benchmark with real RGB observations, natural-language
task instructions, and continuous robot actions:

- 379 demonstration episodes, 101,469 frames
- 10 distinct long-horizon instructions, e.g. *"put both moka pots on the
  stove"*, *"turn on the stove and put the moka pot on it"*
- Two camera views per frame (`observation.images.image`,
  `observation.images.wrist_image`), 8-dim proprioceptive state, 7-dim
  continuous action

## Method

1. **`src/extract_embeddings.py`** -- runs every frame's two camera images
   through CLIP's frozen vision tower, and every distinct task instruction
   through CLIP's frozen text tower (cached, since far fewer distinct
   instructions than frames), producing 512-dim embeddings. No CLIP weight
   is ever updated.
2. **`src/model.py`** -- a 3-layer MLP (`ActionHead`) takes
   `[image_embed, wrist_embed, language_embed, proprio_state]` and predicts
   the 7-DoF action. This is the only part of the system that trains.
3. **`src/train.py`** -- trains with MSE loss, Adam, 20 epochs, and
   evaluates on held-out **episodes** (whole demonstrations the model never
   saw, not just held-out frames -- a frame-level split would leak
   near-duplicate adjacent frames of the same trajectory across train/test).

## Results (held-out test episodes, never seen during training)

| | Naive baseline (predict train-mean action) | This model |
|---|---|---|
| Test MSE (normalized) | 0.973 | 0.368 |
| **Relative improvement** | | **62.2%** |

Every one of the 7 action dimensions individually improved over the
baseline (see `results/vla_results.json` for the full per-dimension
breakdown) -- the headline number isn't propped up by one easy dimension
while others regress.

## Honest limitations

This is a deliberately simple, correctly-evaluated version of a VLA
pipeline, not a from-scratch reproduction of a production system:

- The backbone is **frozen**, not fine-tuned. Real VLA systems (OpenVLA,
  RT-2) fine-tune the backbone itself.
- Actions are predicted **one frame at a time**, not as a chunk/sequence.
  Real systems (ACT, RT-1) predict short action chunks because single-step
  prediction compounds errors over a rollout.
- The metric is **offline action-prediction MSE**, not **closed-loop task
  success rate** from an actual simulator rollout. Low offline error doesn't
  guarantee a working policy -- that's the standard metric real VLA papers
  report, and it's a meaningfully larger undertaking (actual LIBERO/Robosuite
  rollouts) left as future work here.

## Running it

```bash
pip install -r requirements.txt
cd src
python extract_embeddings.py   # downloads LIBERO-10, extracts & saves embeddings (~650MB)
python train.py                # trains the action head, writes results/vla_results.json
```

A CUDA GPU is strongly recommended for `extract_embeddings.py` (CLIP forward
passes over ~200K images); `train.py` itself is cheap (the action head is
small and the backbone stays frozen).
