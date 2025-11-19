import csv
import matplotlib.pyplot as plt

def load_multi_loss(file_path):
    epochs = []
    train, edge, seg = [], [], []
    with open(file_path, mode="r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            epochs.append(int(row[0]))
            train.append(float(row[1]))
            edge.append(float(row[2]))
            seg.append(float(row[3]))
    return epochs, train, edge, seg

epochs, t1, e1, s1 = load_multi_loss("loss-flr.csv")
_,   t2, e2, s2 = load_multi_loss("loss-ab-flr.csv")


#plt.rcParams['font.family'] = 'Times New Roman'

# plt.plot(epochs, t1, label="Train Loss - Proposed", color='blue')
# plt.plot(epochs, t2, label="Train Loss - Abl5", linestyle='--', color='blue')

plt.plot(epochs, e1, label="Edge Loss - Proposed", color='green')
plt.plot(epochs, e2, label="Edge Loss - abl5", linestyle='--', color='green')

plt.plot(epochs, s1, label="Segmentation Loss - Proposed", color='red')
plt.plot(epochs, s2, label="Segmentation Loss - abl5", linestyle='--', color='red')

plt.axvline(x=40, color='black', linestyle='--', linewidth=1)

plt.xlabel("Epoch")
plt.ylabel("Loss")
#plt.title("Loss Comparison Between Models")
plt.legend()
plt.grid(True)
plt.yscale("log")
plt.tight_layout()
plt.show()

plt.savefig("comparison-flr.eps", format="eps", dpi=300)