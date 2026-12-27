"""Fine-tune bert-base-cased on the Davidson corpus and write results.tex.
pip install torch transformers scikit-learn pandas   (install a CUDA build of torch)
Put labeled_data.csv beside this file, run it, then recompile paper.tex."""
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             precision_recall_fscore_support)

dev = "cuda" if torch.cuda.is_available() else "cpu"
d = pd.read_csv("labeled_data.csv")
d["t"] = d.tweet.str.replace(r"@[A-Za-z0-9]+\s?", "", regex=True)
tok = AutoTokenizer.from_pretrained("bert-base-cased")

def collate(rows):
    x = tok([r[0] for r in rows], truncation=True, max_length=128,
            padding=True, return_tensors="pt")
    x["labels"] = torch.tensor([r[1] for r in rows])
    return x

def loader(f, shuffle=False):
    return DataLoader(list(zip(f.t, f["class"])), batch_size=8,
                      shuffle=shuffle, collate_fn=collate)

@torch.no_grad()
def predict(model, dl):
    model.eval(); y, p = [], []
    for b in dl:
        y += b.pop("labels").tolist()
        with torch.autocast(dev, enabled=dev == "cuda"):
            p += model(**b.to(dev)).logits.argmax(1).tolist()
    return y, p

runs, total = [], np.zeros((3, 3), int)
for seed in range(5):
    torch.manual_seed(seed)
    tr, rest = train_test_split(d, train_size=18587, random_state=seed, stratify=d["class"])
    va, te = train_test_split(rest, test_size=1549, random_state=seed, stratify=rest["class"])
    model = AutoModelForSequenceClassification.from_pretrained(
        "bert-base-cased", num_labels=3).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=5e-5)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    best, state = -1, None
    for epoch in range(3):
        model.train()
        for b in loader(tr, True):
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = model(**b.to(dev)).loss
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            opt.zero_grad()
        y, p = predict(model, loader(va))
        score = f1_score(y, p, average="macro")
        print(f"seed {seed} epoch {epoch+1} val macro-F1 {score:.4f}")
        if score > best:
            best = score
            state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    y, p = predict(model, loader(te))
    P, R, F, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    runs.append([100 * accuracy_score(y, p), F.mean(),
                 f1_score(y, p, average="weighted"), P[0], R[0], F[0], F[1], F[2]])
    total += confusion_matrix(y, p, labels=[0, 1, 2])
    print(runs[-1])

m = np.mean(runs, 0)
names = ["Acc", "MF", "WF", "HP", "HR", "HF", "OF", "NF"]
with open("../paper/results.tex", "w") as f:
    for i, (n, v) in enumerate(zip(names, m)):
        text = f"{v:.2f}" if i == 0 else f"{v:.3f}"
        f.write(f"\\newcommand{{\\bert{n}}}{{{text}}}\n")
    rows = "; ".join(f"{n}: " + ", ".join(map(str, r))
                     for n, r in zip(["Hate", "Offensive", "Neither"], total))
    f.write(f"\\newcommand{{\\bertcm}}{{rows are true classes, columns predicted "
            f"(Hate, Offensive, Neither). {rows}.}}\n")
print("wrote results.tex")
