import pandas as pd
import matplotlib.pyplot as plt

# Load the output CSV written by C++
df = pd.read_csv("csv/output.csv")

# Color code by hash_mismatch: red = suspicious, green = clean
colors = df["hash_mismatch"].map({1: "red", 0: "green"})

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Forensics File Analysis — C++ Pipeline Output", fontsize=14, fontweight="bold")

# Plot 1: File Size vs Access Count (scatter, colored by suspicion)
axes[0].scatter(df["file_size_kb"], df["access_counts"], c=colors, s=100, edgecolors="black")
axes[0].set_title("File Size vs Access Count")
axes[0].set_xlabel("File Size (KB)")
axes[0].set_ylabel("Access Count")

# Legend
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='red',   markersize=10, label='Suspicious (hash mismatch)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=10, label='Clean'),
]
axes[0].legend(handles=legend_elements)

# Plot 2: Time Since Modified (bar chart, colored by suspicion)
bar_colors = df["hash_mismatch"].map({1: "red", 0: "green"})
axes[1].bar(range(len(df)), df["time_since_modified_hrs"], color=bar_colors, edgecolor="black")
axes[1].set_title("Time Since Modified per File")
axes[1].set_xlabel("File Index")
axes[1].set_ylabel("Hours Since Modified")
axes[1].legend(handles=legend_elements)

plt.tight_layout()
plt.savefig("csv/forensics_plot.png", dpi=150)
plt.show()
print("Plot saved to csv/forensics_plot.png")