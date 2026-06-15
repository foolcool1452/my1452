Exit code: 0
Wall time: 0.2 seconds
Output:
import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import EEGModelOnlyPre  # noqa: E402


class EEGDataset(Dataset):
    def __init__(self, eeg_files, label_files):
        self.eeg_files = eeg_files
        self.label_files = label_files

    def __len__(self):
        return len(self.eeg_files)

    def __getitem__(self, index):
        eeg = torch.tensor(np.load(self.eeg_files[index]), dtype=torch.float32)
        mel = torch.tensor(np.load(self.label_files[index]), dtype=torch.float32)
        return eeg, mel, Path(self.label_files[index]).stem.split("_")[1]


def list_npy(path):
    return sorted(str(file) for file in Path(path).glob("*.npy"))


def group_pairs(eeg_dir, label_dir):
    eeg_files = list_npy(eeg_dir)
    label_files = list_npy(label_dir)
    if len(eeg_files) != len(label_files):
        raise ValueError(f"EEG/label count mismatch: {len(eeg_files)} vs {len(label_files)}")
    grouped = {}
    for eeg_file, label_file in zip(eeg_files, label_files):
        target = Path(label_file).stem.split("_")[1]
        grouped.setdefault(target, []).append((eeg_file, label_file))
    return grouped


def word_folds(eeg_dir, label_dir):
    grouped = group_pairs(eeg_dir, label_dir)
    np.random.seed(42)
    test_indices = {
        target: np.random.permutation(len(files)).tolist()
        for target, files in grouped.items()
    }
    folds = []
    for fold in range(6):
        train_eeg, test_eeg, train_label, test_label = [], [], [], []
        for target, files in grouped.items():
            if fold >= len(files):
                train_eeg.extend(eeg for eeg, _ in files)
                train_label.extend(label for _, label in files)
                continue
            held_out = files[test_indices[target][fold % len(files)]]
            test_eeg.append(held_out[0])
            test_label.append(held_out[1])
            for pair in files:
                if pair != held_out:
                    train_eeg.append(pair[0])
                    train_label.append(pair[1])
        folds.append((train_eeg, test_eeg, train_label, test_label))
    return folds


def sentence_folds(eeg_dir, label_dir):
    grouped = group_pairs(eeg_dir, label_dir)
    targets = list(grouped)
    folds = []
    for fold in range(6):
        ranges = [(0, 33), (33, 66), (66, 100)]
        start, end = ranges[fold % 3]
        repetition = 0 if fold < 3 else 1
        test_targets = set(targets[start:end])
        train_eeg, test_eeg, train_label, test_label = [], [], [], []
        for target, files in grouped.items():
            if target in test_targets:
                held_out = files[repetition]
                test_eeg.append(held_out[0])
                test_label.append(held_out[1])
                for pair in files:
                    if pair != held_out:
                        train_eeg.append(pair[0])
                        train_label.append(pair[1])
            else:
                train_eeg.extend(eeg for eeg, _ in files)
                train_label.extend(label for _, label in files)
        folds.append((train_eeg, test_eeg, train_label, test_label))
    return folds


def mean_pcc(outputs, labels):
    outputs = np.concatenate(outputs, axis=0)
    labels = np.concatenate(labels, axis=0)
    correlations = []
    for output, label in zip(outputs, labels):
        for mel_bin in range(output.shape[1]):
            x = output[:, mel_bin]
            y = label[:, mel_bin]
            if np.std(x) > 1e-8 and np.std(y) > 1e-8:
                correlations.append(np.corrcoef(x, y)[0, 1])
    return float(np.mean(correlations)) if correlations else float("nan")


def evaluate(model, loader, loss_fn, device):
    model.eval()
    loss_total = 0.0
    outputs, labels = [], []
    with torch.no_grad():
        for eeg, mel, _ in loader:
            prediction = model(eeg.to(device, non_blocking=True))
            mel = mel.to(device, non_blocking=True)
            loss_total += loss_fn(prediction, mel).item()
            outputs.append(prediction.cpu().numpy())
            labels.append(mel.cpu().numpy())
    return loss_total / len(loader), mean_pcc(outputs, labels)


def save_predictions(model, loader, destination, device):
    destination.mkdir(parents=True, exist_ok=True)
    model.eval()
    count = 0
    with torch.no_grad():
        for eeg, mel, targets in loader:
            predictions = model(eeg.to(device, non_blocking=True)).cpu().numpy()
            mel = mel.numpy()
            for index, target in enumerate(targets):
                count += 1
                sample_dir = destination / f"{count:03d}_{target}"
                sample_dir.mkdir(parents=True, exist_ok=True)
                np.save(sample_dir / "pred_mel.npy", predictions[index])
                np.save(sample_dir / "true_mel.npy", mel[index])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["Vocalized", "Mimed", "Imagined"], required=True)
    parser.add_argument("--data", choices=["Word", "Sentence"], required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chance", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    seed = 42 + args.run - 1
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    eeg_dir = ROOT / "data" / f"Processed_sEEG_{args.mode}_{args.data}"
    label_dir = ROOT / "data" / f"Processed_Audio_{args.data}"
    folds = word_folds(eeg_dir, label_dir) if args.data == "Word" else sentence_folds(eeg_dir, label_dir)
    train_eeg, test_eeg, train_label, test_label = folds[args.fold - 1]

    train_loader = DataLoader(EEGDataset(train_eeg, train_label), batch_size=args.batch_size,
                              shuffle=True, num_workers=2, pin_memory=device.type == "cuda")
    test_loader = DataLoader(EEGDataset(test_eeg, test_label), batch_size=args.batch_size,
                             shuffle=False, num_workers=2, pin_memory=device.type == "cuda")

    task = f"{args.mode}_{args.data}"
    run_dir = ROOT / "full_reproduction" / task / f"run_{args.run}" / f"fold_{args.fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "train.log"), logging.StreamHandler()])

    model = EEGModelOnlyPre(in_channels=220, cnn_dim=64, rnn_dim=256, KS=4,
                            num_rnn_layers=3, num_transformer_layers=8,
                            num_transformer_heads=10, dropout_cnn_pre=0.7,
                            dropout_rnn=0.7, dropout_cnn_post=0.7,
                            bidirectional=True, n_classes=80, rnn_type="biGRU",
                            relu1=False, sigmoid1=False, leaky_relu1=False, bn1=False).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[20000], gamma=0.5)
    best_loss = float("inf")
    best_pcc = -float("inf")
    history = []
    started = time.time()
    logging.info("task=%s fold=%s run=%s device=%s train=%s test=%s", task, args.fold,
                 args.run, device, len(train_eeg), len(test_eeg))

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for eeg, mel, _ in train_loader:
            eeg = eeg.to(device, non_blocking=True)
            mel = mel.to(device, non_blocking=True)
            if args.chance:
                split = torch.randint(1, mel.shape[1], (1,)).item()
                mel = torch.cat((mel[:, split:], mel[:, :split]), dim=1)
            optimizer.zero_grad()
            prediction = model(eeg)
            loss = loss_fn(prediction, mel)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()
        train_loss /= len(train_loader)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_loss, val_pcc = evaluate(model, test_loader, loss_fn, device)
            row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_pcc": val_pcc}
            history.append(row)
            logging.info("epoch=%s/%s train_loss=%.6f val_loss=%.6f val_pcc=%.4f",
                         epoch, args.epochs, train_loss, val_loss, val_pcc)
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(model.state_dict(), run_dir / "best_loss.pth")
            if val_pcc > best_pcc:
                best_pcc = val_pcc
                torch.save(model.state_dict(), run_dir / "best_pcc.pth")

    torch.save(model.state_dict(), run_dir / "last.pth")
    summary = {"args": vars(args), "seed": seed, "best_loss": best_loss,
               "best_pcc": best_pcc, "elapsed_seconds": time.time() - started, "history": history}
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    model.load_state_dict(torch.load(run_dir / "best_pcc.pth", map_location=device))
    save_predictions(model, test_loader, run_dir / "predictions", device)
    logging.info("complete best_loss=%.6f best_pcc=%.4f elapsed=%.1fs", best_loss,
                 best_pcc, time.time() - started)


if __name__ == "__main__":
    main()

