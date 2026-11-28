from transformers import Trainer

from sparse_causal_loss import sparse_causal_loss


class SparseCausalTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs or not model.training or self.label_smoother is not None:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        return sparse_causal_loss(model, inputs)


def main() -> None:
    from glyph.markush.train import sft

    sft.Trainer = SparseCausalTrainer
    sft.main()


if __name__ == "__main__":
    main()
