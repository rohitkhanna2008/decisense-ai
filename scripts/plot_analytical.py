"""Rebuild the analytical illustration using the specified index formula."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def score(leq, lmax):
    return min(100, 1.3 * (2 * max(0, leq - 55) + 1.5 * max(0, lmax - leq - 10)))

def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    levels = [62.56, 62.56]
    scores = [score(62.56, 70), score(62.56, 88)]
    x = np.arange(2)
    a.bar(x - .18, levels, .36, label="Leq dB(A)", color="#243449")
    a.bar(x + .18, scores, .36, label="Index / 100", color="#0d9488")
    for i, (level, value) in enumerate(zip(levels, scores)):
        a.text(i-.18, level+1, f"{level:.2f}", ha="center")
        a.text(i+.18, value+1, f"{value:.1f}", ha="center")
    a.set_xticks(x, ["Steady, no impulse", "Horn, Lmax 88.0"])
    a.set_ylim(0, 85)
    a.set_title("Analytical night comparison, limit 55 dB")
    a.legend()
    crest = np.linspace(0, 35, 200)
    for excess in [0, 5, 15]:
        values = np.minimum(100, 1.3 * (2 * excess + 1.5 * np.maximum(0, crest - 10)))
        b.plot(crest, values, label=f"Leq excess {excess} dB")
    b.axvline(10, color="gray", linestyle=":")
    b.set_xlabel("Lmax − Leq (dB)")
    b.set_ylabel("Index / 100")
    b.set_title("Night index sensitivity")
    b.legend()
    out = Path(__file__).resolve().parents[1] / "paper/figures/fig4_analytical.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)

if __name__ == "__main__":
    main()
