"""
Bigram language model via explicit counts + row-normalized probabilities.
Created by following this lecture by Andrej Karpathy on Youtube: https://www.youtube.com/watch?v=PaCmpygFfXo

"""


from __future__ import annotations
from pathlib import Path
import torch
from matplotlib import pyplot as plt

_DATA = Path(__file__).resolve().parent / "names.txt"


class CountingBigramLM:
    """Add-one smoothed bigram model: rows of `P` are P(next | current)."""

    vocab_size = 27

    def __init__(self, words: list[str]) -> None:
        chars = sorted(set("".join(words)))
        self.stoi: dict[str, int] = {s: i + 1 for i, s in enumerate(chars)}
        self.stoi["."] = 0
        self.itos: dict[int, str] = {i: s for s, i in self.stoi.items()}

        n = torch.zeros((self.vocab_size, self.vocab_size), dtype=torch.int32)
        for w in words:
            chs = ["."] + list(w) + ["."] # add . to the beginning and end of the word to form bigram of start and end characters
            for ch1, ch2 in zip(chs, chs[1:]):
                n[self.stoi[ch1], self.stoi[ch2]] += 1

        self.counts = n # this is N
        p = (n + 1).float() # we add 1 to avoid zero division in probabilities
        # if we add 1000 it flattens the matrix and makes it more uniform in choosing the next character
        p /= p.sum(1, keepdims=True)
        self.P = p

    def log_likelihood(self, words: list[str]) -> tuple[torch.Tensor, int]:
        """ Negative log likelihood is a good cost function because values are always positive and we want to minimize them
            We want to maximize the likelihood of the data, or the sum of the log probabilities of the data. 
            this sum is always negative because the log of a number between 0 and 1 is negative. NLL is therefore always positive.
        """
        log_likelihood = torch.tensor(0.0)
        count = 0
        for w in words:
            chs = ["."] + list(w) + ["."]
            for ch1, ch2 in zip(chs, chs[1:]):
                prob = self.P[self.stoi[ch1], self.stoi[ch2]]
                log_likelihood = log_likelihood + torch.log(prob)
                count += 1
        return log_likelihood, count

    def average_nll(self, words: list[str]) -> torch.Tensor:
        ll, n_bigrams = self.log_likelihood(words)
        return -ll / n_bigrams

    def next_row_probs(self, ix: int) -> torch.Tensor:
        return self.P[ix]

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

    def plot_matrix(self, out_path: Path | None = None) -> Path | None:
        v = self.vocab_size
        plt.figure(figsize=(16, 16))
        plt.imshow(self.counts, cmap="Blues")
        for i in range(v):
            for j in range(v):
                chstr = self.itos[i] + self.itos[j]
                plt.text(j, i, chstr, ha="center", va="bottom", color="gray")
                plt.text(j, i, self.counts[i, j].item(), ha="center", va="top", color="gray")
        plt.axis("off")
        if out_path is not None:
            plt.savefig(out_path, bbox_inches="tight")
            plt.close()
            return out_path
        plt.show()
        return None


def _print_bigram_diagram() -> None:
    print(
        """
Bigram LM: words -> N[i,j] counts -> add-1 row-normalize -> P[i,:] = P(next|i).
Sample: i='.' then j ~ P[i,:] until j='.'  (e.g. .harry. -> bigrams along .-h, h-a, ...).
"""
    )


def main() -> None:
    words = _DATA.read_text().splitlines()
    model = CountingBigramLM(words)
    log_likelihood, count = model.log_likelihood(words)
    nll = -log_likelihood

    _print_bigram_diagram()

    print(f"{log_likelihood=}")
    print(f"{nll=}")
    print(f"average nll (bits per bigram): {nll / count}")

    fig_path = Path(__file__).resolve().parent / "bigram_counts.png"
    saved = model.plot_matrix(out_path=fig_path)
    if saved is not None:
        print(f"count matrix figure: {saved}")

    print("sampled names (from row-normalized P):")
    for name in model.sample(5):
        print(name)


if __name__ == "__main__":
    main()
