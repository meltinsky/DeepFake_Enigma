
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

attacks = [
    "Brightness", "Contrast", "Gaussian Noise",
    "Gaussian Blur", "JPEG Compression",
    "Motion Blur", "Occlusion"
]

models = ["Baseline", "AdvTrain", "AugMix", "GaussAug"]

data = np.array([
    [[99.0,100,99.2],[99.4,100,99.4],[99.4,99.8,98.6],[97.2,99.4,97.6]],
    [[99.4,100,99.8],[99.6,100,99.4],[99.6,99.8,99.0],[98.8,99.6,99.2]],
    [[98.0,80.8,67.0],[50.6,50.0,50.0],[99.6,87.2,74.0],[99.6,97.4,72.4]],
    [[81.0,53.6,50.4],[83.8,56.6,50.4],[84.6,67.0,61.6],[86.2,68.0,58.2]],
    [[66.8,68.8,68.6],[69.0,65.6,68.4],[83.8,87.8,87.4],[71.6,74.6,78.4]],
    [[60.2,50.0,50.0],[64.4,50.2,50.0],[77.4,64.6,57.0],[74.0,52.4,50.4]],
    [[99.8,99.0,94.6],[99.6,99.0,94.6],[98.6,98.4,93.6],[98.8,96.0,86.2]]
])

# Color scale
cmap = plt.cm.RdYlGn
norm = Normalize(vmin=50, vmax=100)

fig, ax = plt.subplots(figsize=(12, 6.5))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# Table structure
ax.set_xlim(-0.5, len(models)-0.5)
ax.set_ylim(len(attacks)-0.5, -0.5)

ax.set_xticks(range(len(models)))
ax.set_xticklabels(models, fontsize=11, fontweight="bold")

ax.set_yticks(range(len(attacks)))
ax.set_yticklabels(attacks, fontsize=10)

# White cell borders
ax.set_xticks(np.arange(-0.5, len(models), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(attacks), 1), minor=True)
ax.grid(which="minor", color="#D9D9D9", linewidth=1.2)
ax.tick_params(which="minor", bottom=False, left=False)

# Individual coloured values
for i in range(len(attacks)):
    for j in range(len(models)):
        values = data[i, j]

        positions = [-0.25, 0, 0.25]

        for value, offset in zip(values, positions):
            ax.text(
                j + offset, i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color=cmap(norm(value))
            )

# Color scale legend
sm = ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])

cbar = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.025)
cbar.set_label("Accuracy (%)")

ax.set_title(
    "Corruption Robustness Comparison",
    fontsize=15,
    fontweight="bold",
    pad=18
)

fig.text(
    0.5, 0.025,
    "Values: Low | Medium | High",
    ha="center",
    fontsize=10
)

for spine in ax.spines.values():
    spine.set_visible(False)

plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.savefig("corruption_robustness_table.png",
            dpi=300, bbox_inches="tight")
plt.show()
