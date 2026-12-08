"""
Train the frozen-CLIP action head on pre-extracted embeddings
(see extract_embeddings.py) and evaluate on held-out TEST EPISODES --
whole demonstrations never seen during training, not just held-out frames.

Reports, honestly, both the model's held-out MSE and a naive baseline's
(always predict the per-dimension training-mean action), per action
dimension as well as overall, so the improvement number cannot hide a
dimension where the model actually does worse than the baseline.
"""
import json

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from model import ActionHead

EMBEDDINGS_PATH = "vla_embeddings.npz"
RESULTS_PATH = "../results/vla_results.json"
EPOCHS = 20


def to_tensor(data, mask, state_mean, state_std, action_mean, action_std):
    idx = np.where(mask)[0]
    return (
        torch.from_numpy(data["img_embeds"][idx]).float(),
        torch.from_numpy(data["wrist_embeds"][idx]).float(),
        torch.from_numpy(data["text_embeds"][idx]).float(),
        torch.from_numpy((data["states"][idx] - state_mean) / state_std).float(),
        torch.from_numpy((data["actions"][idx] - action_mean) / action_std).float(),
    )


def evaluate(model, loader, device):
    model.eval()
    total_se, n = 0.0, 0
    with torch.no_grad():
        for img, wrist, lang, state, act in loader:
            img, wrist, lang, state, act = [x.to(device) for x in (img, wrist, lang, state, act)]
            pred = model(img, wrist, lang, state)
            total_se += ((pred - act) ** 2).sum().item()
            n += act.numel()
    return total_se / n


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(EMBEDDINGS_PATH)
    train_mask, test_mask = data["train_mask"], data["test_mask"]

    state_mean = data["states"][train_mask].mean(0)
    state_std = data["states"][train_mask].std(0) + 1e-6
    action_mean = data["actions"][train_mask].mean(0)
    action_std = data["actions"][train_mask].std(0) + 1e-6

    train_img, train_wrist, train_lang, train_state, train_action = to_tensor(
        data, train_mask, state_mean, state_std, action_mean, action_std)
    test_img, test_wrist, test_lang, test_state, test_action = to_tensor(
        data, test_mask, state_mean, state_std, action_mean, action_std)
    print("Train:", train_img.shape, " Test:", test_img.shape)

    train_loader = DataLoader(
        TensorDataset(train_img, train_wrist, train_lang, train_state, train_action),
        batch_size=256, shuffle=True)
    test_loader = DataLoader(
        TensorDataset(test_img, test_wrist, test_lang, test_state, test_action),
        batch_size=512, shuffle=False)

    model = ActionHead().to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    for epoch in range(EPOCHS):
        model.train()
        for img, wrist, lang, state, act in train_loader:
            img, wrist, lang, state, act = [x.to(device) for x in (img, wrist, lang, state, act)]
            pred = model(img, wrist, lang, state)
            loss = loss_fn(pred, act)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (epoch + 1) % 4 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1}/{EPOCHS}: "
                  f"train MSE={evaluate(model, train_loader, device):.4f}  "
                  f"test MSE={evaluate(model, test_loader, device):.4f}  (normalized units)")

    final_test_mse = evaluate(model, test_loader, device)

    # Naive baseline: always predict the per-dimension TRAINING-mean action
    # (== 0 in these z-scored units).
    baseline_test_mse = (test_action ** 2).mean().item()
    improvement = 1 - final_test_mse / baseline_test_mse

    model.eval()
    with torch.no_grad():
        preds, gts = [], []
        for img, wrist, lang, state, act in test_loader:
            img, wrist, lang, state = [x.to(device) for x in (img, wrist, lang, state)]
            preds.append(model(img, wrist, lang, state).cpu())
            gts.append(act)
        preds, gts = torch.cat(preds), torch.cat(gts)
    per_dim_mse = ((preds - gts) ** 2).mean(dim=0)
    per_dim_baseline = (gts ** 2).mean(dim=0)

    print(f"\nHeld-out test MSE: model={final_test_mse:.4f}  "
          f"baseline={baseline_test_mse:.4f}  improvement={improvement * 100:.1f}%")

    results = {
        "dataset": "lerobot/libero_10",
        "num_episodes": int(len(np.unique(data["episode_idx"]))),
        "num_frames": int(len(data["episode_idx"])),
        "train_frames": int(train_mask.sum()),
        "test_frames": int(test_mask.sum()),
        "split": "by episode -- test episodes fully unseen during training",
        "model": "frozen CLIP (openai/clip-vit-base-patch32) + 3-layer MLP action head, trained from scratch",
        "naive_baseline_test_mse_normalized": round(baseline_test_mse, 4),
        "model_test_mse_normalized": round(final_test_mse, 4),
        "relative_improvement_over_baseline_pct": round(improvement * 100, 1),
        "per_dim_model_mse": [round(per_dim_mse[d].item(), 4) for d in range(7)],
        "per_dim_baseline_mse": [round(per_dim_baseline[d].item(), 4) for d in range(7)],
        "note": ("MSE in per-dimension z-scored units (normalized by TRAIN action std), "
                 "on fully held-out test EPISODES never seen in training. Baseline = "
                 "always predicting the per-dimension training-mean action."),
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print("Saved", RESULTS_PATH)


if __name__ == "__main__":
    main()
