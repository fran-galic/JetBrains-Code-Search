from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from typing import List, Callable
import matplotlib.pyplot as plt
import os

def fine_tune_model(
    train_path: str,
    output_path: str,
    loader_fn: Callable[[str], List[InputExample]],
    valid_path: str | None = None,
    loss_name: str = "mnr",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 16,
    epochs: int = 2,
    use_validation: bool = False,
):
    model = SentenceTransformer(model_name)

    train_examples = loader_fn(train_path)
    train_loader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)

    if loss_name == "mnr":
        loss_fn = losses.MultipleNegativesRankingLoss(model)
    elif loss_name == "triplet":
        raise NotImplementedError("Triplet loss not implemented yet.")
    else:
        raise ValueError(f"Unsupported loss: {loss_name}")

    warmup_steps = int(len(train_loader) * epochs * 0.1)

    loss_values = []

    class LoggingLoss(losses.MultipleNegativesRankingLoss):
        def __init__(self, model, log_every_n=20):
            super().__init__(model)
            self.log_every_n = log_every_n
            self.step = 0

        def forward(self, sentence_features, labels=None):
            loss = super().forward(sentence_features, labels)
            if self.step % self.log_every_n == 0:
                loss_values.append((self.step, loss.item()))
            self.step += 1
            return loss

    if loss_name == "mnr":
        loss_fn = LoggingLoss(model)

    model.fit(
        train_objectives=[(train_loader, loss_fn)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        output_path=output_path,
        show_progress_bar=True,
    )

    os.makedirs(output_path, exist_ok=True)
    if loss_values:
        steps, values = zip(*loss_values)
        plt.plot(steps, values)
        plt.title("Training Loss Over Steps")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.grid()
        plot_path = os.path.join(output_path, "loss_plot.png")
        plt.savefig(plot_path)
        print(f"Saved loss plot to {plot_path}")
    else:
        print("No loss values captured. Skipping plot.")
