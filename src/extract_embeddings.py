"""
Extract frozen-CLIP embeddings for the LIBERO-10 benchmark (lerobot/libero_10),
plus proprioceptive state, action, episode index and task-instruction strings.

CLIP (openai/clip-vit-base-patch32) is used purely as a frozen feature extractor:
no gradients are computed through it and no weights are updated. Two camera
views (main + wrist) are embedded separately through the vision tower, and the
language instruction is embedded once per distinct instruction string through
the text tower (cached, since the same instruction repeats across many frames).

Output: a single .npz file with per-frame arrays, plus an episode-level
train/test split mask (not a frame-level split -- whole demonstrations are
held out, so no frame from a test episode is ever seen during training).
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from transformers import CLIPModel, CLIPProcessor

DATASET_REPO_ID = "lerobot/libero_10"
OUT_PATH = "vla_embeddings.npz"

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def clip_preprocess(img_batch: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Resize to CLIP's 224x224 input size and apply CLIP's own normalization."""
    x = F.interpolate(img_batch, size=224, mode="bilinear", align_corners=False)
    return (x - CLIP_MEAN.to(device)) / CLIP_STD.to(device)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    for p in clip_model.parameters():
        p.requires_grad_(False)
    print("CLIP loaded on", device)

    ds = LeRobotDataset(DATASET_REPO_ID)
    n = ds.num_frames
    print(f"Dataset: {ds.num_episodes} episodes, {n} frames")

    img_embeds = np.zeros((n, clip_model.config.projection_dim), dtype=np.float32)
    wrist_embeds = np.zeros((n, clip_model.config.projection_dim), dtype=np.float32)
    states = np.zeros((n, 8), dtype=np.float32)
    actions = np.zeros((n, 7), dtype=np.float32)
    episode_idx = np.full((n,), -1, dtype=np.int64)
    tasks_per_frame = [None] * n
    valid_mask = np.zeros((n,), dtype=bool)

    # Single-process, per-frame loading: LeRobot's video decoder is not safe
    # to call from multiple DataLoader worker processes at once (observed
    # intermittent decode_av_frame / CAS Client errors under num_workers > 0).
    BATCH = 64
    bad_count = 0
    buf_img, buf_wrist, buf_state, buf_action, buf_ep, buf_task, buf_idx = [], [], [], [], [], [], []

    def flush():
        nonlocal bad_count
        if not buf_idx:
            return
        with torch.no_grad():
            img = clip_preprocess(torch.stack(buf_img).to(device), device)
            wrist = clip_preprocess(torch.stack(buf_wrist).to(device), device)
            img_feat = clip_model.visual_projection(
                clip_model.vision_model(pixel_values=img).pooler_output
            ).cpu().numpy()
            wrist_feat = clip_model.visual_projection(
                clip_model.vision_model(pixel_values=wrist).pooler_output
            ).cpu().numpy()
        for j, i in enumerate(buf_idx):
            img_embeds[i] = img_feat[j]
            wrist_embeds[i] = wrist_feat[j]
            states[i] = buf_state[j]
            actions[i] = buf_action[j]
            episode_idx[i] = buf_ep[j]
            tasks_per_frame[i] = buf_task[j]
            valid_mask[i] = True
        buf_img.clear(); buf_wrist.clear(); buf_state.clear()
        buf_action.clear(); buf_ep.clear(); buf_task.clear(); buf_idx.clear()

    t0 = time.time()
    for i in range(n):
        try:
            item = ds[i]
        except Exception:
            bad_count += 1
            continue
        buf_img.append(item["observation.images.image"])
        buf_wrist.append(item["observation.images.wrist_image"])
        buf_state.append(item["observation.state"].numpy())
        buf_action.append(item["action"].numpy())
        buf_ep.append(int(item["episode_index"]))
        buf_task.append(item["task"])
        buf_idx.append(i)
        if len(buf_idx) >= BATCH:
            flush()
        if (i + 1) % 6400 == 0 or i == n - 1:
            flush()
            print(f"{i + 1}/{n} frames processed, {bad_count} bad so far, "
                  f"{time.time() - t0:.0f}s elapsed")
    flush()
    print("Valid frames:", valid_mask.sum(), "/ bad/skipped:", bad_count)

    # Episode-level split: 80/20, whole demonstrations held out (never a
    # frame-level split, which would leak near-duplicate adjacent frames of
    # the same trajectory across train and test).
    rng = np.random.default_rng(42)
    unique_episodes = np.unique(episode_idx)
    rng.shuffle(unique_episodes)
    n_test_ep = max(1, int(0.2 * len(unique_episodes)))
    test_episodes = set(unique_episodes[:n_test_ep].tolist())
    train_episodes = set(unique_episodes[n_test_ep:].tolist())
    train_mask = np.array([ep in train_episodes for ep in episode_idx])
    test_mask = np.array([ep in test_episodes for ep in episode_idx])
    print(f"Train episodes: {len(train_episodes)} -> {train_mask.sum()} frames")
    print(f"Test episodes:  {len(test_episodes)} -> {test_mask.sum()} frames")

    # Cache one text embedding per distinct instruction string (far fewer
    # distinct strings than frames), then broadcast back to every frame.
    distinct_tasks = sorted(set(tasks_per_frame))
    with torch.no_grad():
        text_inputs = clip_processor(
            text=distinct_tasks, return_tensors="pt", padding=True, truncation=True
        ).to(device)
        text_pooled = clip_model.text_model(**text_inputs).pooler_output
        text_feat = clip_model.text_projection(text_pooled).cpu().numpy()
    task_to_embed = {t: text_feat[i] for i, t in enumerate(distinct_tasks)}
    text_embeds = np.stack([task_to_embed[t] for t in tasks_per_frame]).astype(np.float32)
    print("Distinct task instructions:", len(distinct_tasks))

    np.savez(
        OUT_PATH,
        img_embeds=img_embeds, wrist_embeds=wrist_embeds, text_embeds=text_embeds,
        states=states, actions=actions, episode_idx=episode_idx,
        train_mask=train_mask, test_mask=test_mask,
    )
    print("Saved to", OUT_PATH)


if __name__ == "__main__":
    main()
