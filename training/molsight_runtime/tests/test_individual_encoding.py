import torch
from torch import nn

from molsight.inference import predict_images


def test_individual_encoding_keeps_decoder_batch(monkeypatch):
    model = nn.Module()
    encoded = []

    def encode(images):
        assert not model.training
        assert not torch.is_grad_enabled()
        encoded.append(images.clone())
        return images + 1

    def decode(policy, images, features, strategy, count):
        assert policy is model
        assert count == 1
        torch.testing.assert_close(features, images + 1, rtol=0, atol=0)
        return {"smiles": ["CC", "C"]}, {"raw_tokens": torch.tensor([[2, 0], [0, 0]])}

    model.get_image_features = encode
    monkeypatch.setattr("molsight.inference.sample_completions", decode)
    images = torch.arange(24).reshape(2, 3, 2, 2).float()
    result = predict_images(model, images, encode_individually=True)

    assert [len(batch) for batch in encoded] == [1, 1]
    torch.testing.assert_close(torch.cat(encoded), images, rtol=0, atol=0)
    assert result["smiles"] == ["CC", "C"]
    assert result["terminated"] == [True, False]
    assert model.training


def test_validation_resume_preserves_batches(monkeypatch):
    from fit import evaluate
    import pytest

    selected = [0, 1, 2, 3, 4]
    metadata = {
        index: dict(input_size=16 if index < 3 else 32, record_key=str(index),
                    category="complete", peptide_stratum=None)
        for index in selected
    }
    batches = []
    monkeypatch.setattr("fit.collate_characters", lambda batch: {
        "idx": torch.tensor(batch), "image": torch.tensor(batch), "smiles": ["C"] * len(batch),
    })

    def predict(model, images, **kwargs):
        batches.append(images.tolist())
        return {"smiles": ["C"] * len(images), "terminated": [True] * len(images)}

    monkeypatch.setattr("fit.predict_images", predict)

    def run(**kwargs):
        return evaluate(None, selected, selected, metadata, device=torch.device("cpu"),
                        rank=0, world_size=1, batch_size=2, precision="fp32", **kwargs)

    journal = []
    expected = run(on_batch=journal.append)
    assert batches == [[0, 1], [2], [3, 4]]
    batches.clear()
    assert run(completed=journal[0] + journal[1]) == expected
    assert batches == [[3, 4]]
    with pytest.raises(ValueError, match="batch boundary"):
        run(completed=journal[0][:1])


def test_beam_search_reports_reordered_parent_sequences():
    from molsight.decoding import BeamSearchDecoder

    decoder = BeamSearchDecoder(2, eot=4)
    tokens = torch.tensor([[0], [0]])
    scores = torch.zeros(2)
    logits = torch.tensor([[0., 3., 3., -10., -10.]]).repeat(2, 1)
    tokens, done = decoder.update(tokens, logits, scores)
    assert not done

    logits = torch.tensor([[0., 0., 0., 0., -10.], [-10., 4., 4., -10., -10.]])
    next_tokens, done = decoder.update(tokens, logits, scores)
    assert not done
    assert decoder.source_indices.tolist() == [1, 1]
    torch.testing.assert_close(next_tokens[:, :-1], tokens[decoder.source_indices])
