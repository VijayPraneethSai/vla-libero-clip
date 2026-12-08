import torch
import torch.nn as nn


class ActionHead(nn.Module):
    """Frozen-CLIP action head.

    Takes a frozen CLIP embedding of the main camera image, a frozen CLIP
    embedding of the wrist camera image, a frozen CLIP embedding of the
    language instruction, and the robot's proprioceptive state, and predicts
    a 7-DoF continuous action. CLIP itself is never fine-tuned; only this
    head's weights are trained.
    """

    def __init__(self, img_dim: int = 512, lang_dim: int = 512,
                 state_dim: int = 8, action_dim: int = 7, hidden: int = 256):
        super().__init__()
        in_dim = img_dim * 2 + lang_dim + state_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, img_emb, wrist_emb, lang_emb, state):
        x = torch.cat([img_emb, wrist_emb, lang_emb, state], dim=-1)
        return self.net(x)
