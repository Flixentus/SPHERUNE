"""The retriever: a shared text encoder plus vMF heads for queries and documents."""

import math

import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ENCODER = "BAAI/bge-base-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class VMFProjectionHead(nn.Module):
    """
    Maps encoder features into:
      mu:    normalized mean direction, (B, embedding_dim)
      kappa: positive concentration parameter, (B, 1)

    Before training, mu is the encoder's own direction (when num_layer1 = 0
    and the two sizes match) and kappa equals embedding_dim for every text.
    """

    def __init__(self, input_dim, embedding_dim, num_layer1=0):
        super().__init__()

        # LayerNorm, not BatchNorm: a text's output must not depend on
        # which other texts are in its batch.
        layers = []
        for _ in range(num_layer1):
            layers.extend([
                nn.Linear(input_dim, embedding_dim),
                nn.LayerNorm(embedding_dim),
                nn.ReLU(inplace=True)
            ])
            input_dim = embedding_dim

        self.net = nn.Sequential(*layers)

        # Mean direction head
        self.mean = nn.Linear(input_dim, embedding_dim)
        if num_layer1 == 0 and input_dim == embedding_dim:
            # Keep what the pretrained encoder already knows.
            nn.init.eye_(self.mean.weight)
            nn.init.zeros_(self.mean.bias)

        # Concentration head: kappa = embedding_dim * softplus(output).
        # A_D(kappa) depends on kappa / D, so the output is in units of D.
        self.embedding_dim = embedding_dim
        self.kappa = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim, 1),
            nn.Softplus()
        )
        last = self.kappa[-2]
        nn.init.zeros_(last.weight)
        nn.init.constant_(last.bias, math.log(math.e - 1))  # softplus(...) = 1

    def forward(self, x):
        x = self.net(x)
        mu = F.normalize(self.mean(x), p=2, dim=-1)
        kappa = self.embedding_dim * self.kappa(x)
        return mu, kappa


class VMFRetriever(nn.Module):
    """
    h = Enc(text), then one head per side:
      queries:   mu_q = f(h_q), kappa_q = g(h_q)
      documents: mu_d = v(h_d), kappa_d = w(h_d)

    encoder_name must be a model that uses the first ([CLS]) token as the text
    vector, such as BGE or Snowflake Arctic. Set query_prefix to the text that
    model expects before a query ("" for none).
    """

    def __init__(self, encoder_name=ENCODER, query_prefix=QUERY_PREFIX, max_length=256):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        self.encoder = AutoModel.from_pretrained(encoder_name, add_pooling_layer=False)
        self.query_prefix = query_prefix
        self.max_length = max_length

        dim = self.encoder.config.hidden_size
        self.query_head = VMFProjectionHead(dim, dim)
        self.doc_head = VMFProjectionHead(dim, dim)

    def encode(self, texts):
        """Encoder vectors h for a list of texts, (B, D)."""
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.encoder.device)
        return self.encoder(**tokens).last_hidden_state[:, 0]

    def encode_queries(self, queries):
        """Return (mu_q, kappa_q) for a list of strings."""
        return self.query_head(self.encode([self.query_prefix + q for q in queries]))

    def encode_docs(self, docs):
        """Return (mu_d, kappa_d) for a list of strings."""
        return self.doc_head(self.encode(docs))
