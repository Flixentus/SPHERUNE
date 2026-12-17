"""Run with: python -m pytest. Uses a tiny random encoder, so nothing is downloaded."""
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from spherune.model import VMFProjectionHead, VMFRetriever

D = 32
TEXTS = ["red fox", "blue fox jumps over the lazy dog", "dog"]


@pytest.fixture(scope="module")
def encoder_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("encoder")
    words = "[PAD] [UNK] [CLS] [SEP] [MASK] red blue fox jumps over the lazy dog".split()
    (path / "vocab.txt").write_text("\n".join(words))
    BertTokenizerFast(str(path / "vocab.txt")).save_pretrained(path)
    BertModel(BertConfig(
        vocab_size=len(words), hidden_size=D, num_hidden_layers=2,
        num_attention_heads=4, intermediate_size=64,
    )).save_pretrained(path)
    return str(path)


@pytest.fixture
def model(encoder_dir):
    torch.manual_seed(0)
    return VMFRetriever(encoder_dir, query_prefix="")


def test_output_shapes_and_start_values(model):
    model.eval()
    for encode in (model.encode_queries, model.encode_docs):
        mu, kappa = encode(TEXTS)
        assert mu.shape == (3, D) and kappa.shape == (3, 1)
        assert torch.allclose(mu.norm(dim=-1), torch.ones(3), atol=1e-5)
        assert torch.allclose(kappa, torch.full((3, 1), float(D)), rtol=1e-5)


def test_mu_starts_as_the_encoder_direction(model):
    model.eval()
    h = torch.nn.functional.normalize(model.encode(TEXTS), dim=-1)
    assert torch.allclose(model.encode_docs(TEXTS)[0], h, atol=1e-5)


@pytest.mark.parametrize("num_layer1", [0, 2])
def test_head_ignores_the_rest_of_the_batch(num_layer1):
    head = VMFProjectionHead(D, D, num_layer1)  # training mode, where BatchNorm failed
    torch.nn.init.normal_(head.kappa[-2].weight)  # so kappa differs between texts
    x = torch.randn(8, D)
    mu, kappa = head(x)
    mu_one, kappa_one = head(x[:1])
    assert torch.allclose(mu[:1], mu_one, atol=1e-5)
    assert torch.allclose(kappa[:1], kappa_one, rtol=1e-4)


def test_padding_does_not_change_a_text(model):
    model.eval()
    together = model.encode_docs(TEXTS)[0][0]
    alone = model.encode_docs(TEXTS[:1])[0][0]
    assert torch.allclose(together, alone, atol=1e-5)


def test_dropout_gives_different_versions_of_a_text(model):
    # The kappa regularizer (second objective) relies on this.
    model.train()
    assert not torch.allclose(model.encode_docs(TEXTS)[0], model.encode_docs(TEXTS)[0], atol=1e-3)


def test_every_parameter_gets_a_gradient(model):
    mu_q, kappa_q = model.encode_queries(TEXTS)
    mu_d, kappa_d = model.encode_docs(TEXTS[::-1])
    ((mu_q * mu_d).sum() + kappa_q.sum() + kappa_d.sum()).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing
    assert model.query_head.mean.weight is not model.doc_head.mean.weight


def test_query_prefix_is_only_added_to_queries(encoder_dir):
    model = VMFRetriever(encoder_dir, query_prefix="red ").eval()
    q, d = model.encode_queries(["fox"])[0], model.encode_docs(["red fox"])[0]
    assert torch.allclose(q, d, atol=1e-5)
