"""
Bigram language model via single layer of neurons on one-hot inputs + softmax over last dimension.
Created by following this lecture by Andrej Karpathy on Youtube: https://www.youtube.com/watch?v=PaCmpygFfXo

"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

_DATA = Path(__file__).resolve().parent / "names.txt"


class NeuralBigramLM:
    """Logits = one_hot(x) @ W; probs softmax over last dim; train with NLL + L2 on W."""

    vocab_size = 27

    def __init__(
        self,
        words: list[str],
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        g = generator if generator is not None else torch.Generator().manual_seed(2147483647)

        chars = sorted(set("".join(words)))
        self.stoi: dict[str, int] = {s: i + 1 for i, s in enumerate(chars)}
        self.stoi["."] = 0
        self.itos: dict[int, str] = {i: s for s, i in self.stoi.items()}

        xs_list: list[int] = []
        ys_list: list[int] = []
        for w in words:
            chs = ["."] + list(w) + ["."]
            for ch1, ch2 in zip(chs, chs[1:]):
                xs_list.append(self.stoi[ch1])
                ys_list.append(self.stoi[ch2])
        self.xs = torch.tensor(xs_list)
        self.ys = torch.tensor(ys_list)

        self.W = torch.randn(
            (self.vocab_size, self.vocab_size),
            generator=g,
            requires_grad=True,
        )

    @property
    def num_examples(self) -> int:
        return int(self.xs.nelement())

    def _probs_from_context_indices(self, ix: torch.Tensor) -> torch.Tensor:
        xenc = F.one_hot(ix, num_classes=self.vocab_size).float()
        logits = xenc @ self.W
        counts = logits.exp()
        return counts / counts.sum(1, keepdims=True)

    def loss(self, reg: float = 0.01) -> torch.Tensor:
        num = self.num_examples
        probs = self._probs_from_context_indices(self.xs)
        return -probs[torch.arange(num), self.ys].log().mean() + reg * (self.W**2).mean()

    def train_step(self, lr: float = 50.0, reg: float = 0.01) -> float:
        self.W.grad = None
        loss = self.loss(reg=reg)
        loss.backward()
        self.W.data += -lr * self.W.grad
        return float(loss.detach().item())

    def train(
        self,
        steps: int,
        *,
        lr: float = 0.01,
        reg: float = 0.01,
        log_every: int = 100,
    ) -> float:
        last = 0.0
        for step in range(1, steps + 1):
            last = self.train_step(lr=lr, reg=reg)
            if step == 1 or step == steps or step % log_every == 0:
                print(f"step {step}/{steps}  loss={last:.6f}")
        return last

    def next_row_probs(self, ix: int) -> torch.Tensor:
        return self._probs_from_context_indices(torch.tensor([ix]))[0]

    def sample_name(self, generator: torch.Generator) -> str:
        out: list[str] = []
        ix = 0
        while True:
            p = self.next_row_probs(ix)
            ix = torch.multinomial(p, num_samples=1, replacement=True, generator=generator).item()
            out.append(self.itos[ix])
            if ix == 0:
                break
        return "".join(out)

    def sample(self, n: int, *, seed: int = 2147483647) -> list[str]:
        g = torch.Generator().manual_seed(seed)
        return [self.sample_name(g) for _ in range(n)]


def main() -> None:
    words = _DATA.read_text().splitlines()
    model = NeuralBigramLM(words)
    print("number of examples:", model.num_examples)
    model.train(1000, lr=50.0, reg=0.01, log_every=100)
    print("sampled names:")
    for name in model.sample(5):
        print(name)


if __name__ == "__main__":
    main()
