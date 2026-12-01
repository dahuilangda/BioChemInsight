import argparse
import sys

from transformers import Trainer, TrainerCallback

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


class StopAfterUpdates(TrainerCallback):
    def __init__(self, updates: int):
        self.updates = updates

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.updates:
            control.should_save = True
            control.should_training_stop = True
        return control


def main() -> None:
    from glyph.markush.train import sft

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stop-after-updates", type=int)
    options, remaining = parser.parse_known_args()
    if options.stop_after_updates is not None and options.stop_after_updates < 1:
        parser.error("--stop-after-updates must be positive")
    sys.argv[1:] = remaining

    class ConfiguredTrainer(SparseCausalTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if options.stop_after_updates is not None:
                self.add_callback(StopAfterUpdates(options.stop_after_updates))

    sft.Trainer = ConfiguredTrainer
    sft.main()


if __name__ == "__main__":
    main()
