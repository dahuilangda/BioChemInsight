import torch

from .decoding import GreedyDecoder
from .helm_targets import expand_compact_helm
from .policy import frozen_forward, policy_mode, sample_completions
from .tokenizer import EOS_ID

DOMAINS = ("attachment", "complete", "markush", "peptide")


def predict_images(model, images, *, image_features):
    with policy_mode(model, adapters=None), frozen_forward(images.device):
        predictions, intermediate = sample_completions(
            model, images, image_features, GreedyDecoder(temperature=0, eot=EOS_ID), 1
        )
    predictions["terminated"] = (
        intermediate["raw_tokens"].eq(EOS_ID).any(dim=1).tolist()
    )
    return predictions


def pool_features(model, grid):
    visual = grid - model.image_positions(grid)
    return torch.cat((visual.mean(dim=(-1, -2)), visual.amax(dim=(-1, -2))), dim=1)


class RoutedHelm:
    def __init__(self, general, specialist, router, *, library=None):
        first, second = general.state_dict(), specialist.state_dict()
        encoder_keys = {name for name in first if not name.startswith("decoder.")}
        if encoder_keys != {
            name for name in second if not name.startswith("decoder.")
        } or any(not torch.equal(first[key], second[key]) for key in encoder_keys):
            raise ValueError("Both decoders require the same frozen image encoder")
        if (
            general.tokenizer.stoi != specialist.tokenizer.stoi
            or router["domains"] != DOMAINS
        ):
            raise ValueError("Decoder or router vocabulary mismatch")
        self.general = general
        self.specialist = specialist
        self.library = library
        self.specialist.image_encoder = general.image_encoder
        device = general.image_pos_embed.device
        self.mean = router["mean"].to(device)
        self.scale = router["scale"].to(device)
        self.head = torch.nn.Linear(len(self.mean), len(DOMAINS), device=device)
        self.head.load_state_dict(router["model"])
        self.head.eval()
        self.threshold = router["threshold"]

    @torch.inference_mode()
    def predict(self, images, *, include_baseline=False):
        from peptidecore import PeptideError, from_helm

        grid = self.general.get_image_features(images)
        pooled = pool_features(self.general, grid).float()
        scores = self.head((pooled - self.mean) / self.scale).softmax(dim=-1)
        peptide_scores = scores[:, DOMAINS.index("peptide")].tolist()
        selected = [
            index
            for index, score in enumerate(peptide_scores)
            if score >= self.threshold
        ]
        result = [
            {"peptide_score": score, "source": "general"} for score in peptide_scores
        ]
        if selected:
            predictions = predict_images(
                self.specialist, images[selected], image_features=grid[selected]
            )
            for index, helm, terminated in zip(
                selected, predictions["smiles"], predictions["terminated"], strict=True
            ):
                if not terminated or not helm.startswith("PEPTIDE"):
                    continue
                try:
                    helm = expand_compact_helm(helm)
                    peptide = from_helm(helm, library=self.library)
                except PeptideError:
                    continue
                result[index].update(
                    source="helm", helm=helm, smiles=peptide.smiles, terminated=True
                )
        fallback = [
            index for index, row in enumerate(result) if row["source"] == "general"
        ]
        if include_baseline or fallback:
            indices = list(range(len(images))) if include_baseline else fallback
            predictions = predict_images(
                self.general, images[indices], image_features=grid[indices]
            )
            for index, smiles, terminated in zip(
                indices, predictions["smiles"], predictions["terminated"], strict=True
            ):
                row = result[index]
                if include_baseline:
                    row.update(baseline_smiles=smiles, baseline_terminated=terminated)
                if row["source"] == "general":
                    row.update(smiles=smiles, terminated=terminated)
        return result
