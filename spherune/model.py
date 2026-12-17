"""Neural network parts that predict vMF parameters."""

import torch.nn as nn
import torch.nn.functional as F


class VMFProjectionHead(nn.Module):
    """
    Maps encoder features into:
      mu:    normalized mean direction
      kappa: positive concentration parameter
    """

    def __init__(
        self,
        input_dim,
        embedding_dim,
        num_layer1=2,
    ):
        super().__init__()

        layers = []

        if num_layer1 > 0:
            layers.extend([
                nn.Linear(input_dim, embedding_dim),
                nn.BatchNorm1d(embedding_dim),
                nn.ReLU(inplace=True)
            ])

            for _ in range(num_layer1 - 1):
                layers.extend([
                    nn.Linear(embedding_dim, embedding_dim),
                    nn.BatchNorm1d(embedding_dim),
                    nn.ReLU(inplace=True)
                ])

            input_dim = embedding_dim

        self.net = (
            nn.Sequential(*layers)
            if layers else nn.Identity()
        )

        # Mean direction head
        self.mean = nn.Linear(input_dim, embedding_dim)

        # Concentration head
        self.kappa = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim, 1),
            nn.Softplus()
        )

    def forward(self, x):
        x = self.net(x)
        mu = F.normalize(
            self.mean(x),
            p=2,
            dim=-1
        )

        # Faithfully preserves the original repository's
        kappa = self.kappa(x)

        return mu, kappa
