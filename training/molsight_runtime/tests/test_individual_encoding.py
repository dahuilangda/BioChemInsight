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
