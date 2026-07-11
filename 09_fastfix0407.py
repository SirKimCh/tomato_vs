"""
09_fastfix0407.py
=================
CONFIRMATION RUN (chữa cháy) — re-run the training-configuration comparison at
**learning rate = 1e-3** to verify the hypothesis raised in the analysis:

    "Config 1 (Transfer Learning + Partial Freezing) was the best configuration
     in the ORIGINAL paper only because the original submission used lr = 1e-3.
     When the datasets were re-run at lr = 1e-4, Config 3 (Fine-Tune All) caught
     up / overtook Config 1.  Therefore the learning rate — not the augmentation —
     drives which training configuration wins."

If the hypothesis is correct, then at lr = 1e-3 this script should REPRODUCE the
original paper's ranking:  Config 1  >  Config 3  >  Config 2  (on the CDA dataset,
and Config 1 baseline being the strongest baseline).

--------------------------------------------------------------------------------
WHAT IT RUNS  (per dataset, 15-fold RepeatedStratifiedKFold, seed 42, lr = 1e-3)
--------------------------------------------------------------------------------
  PART A — augmentation comparison, ALL under Training Config 1 (Partial Freezing):
      baseline , tda_x5 (TDA) , sd_x5 (GDA) , cda_x9 (CDA)
      → written like 03_run_experiments.py : metrics_summary.csv

  PART B — 3-config comparison, on {baseline, combined_tda_sd (CDA)}:
      Config1_PartialFreezing , Config2_FromScratch , Config3_FineTuneAll
      → written like 06_transfer_learning_comparison.py : all_configs_comparison.csv
      (Config 1's baseline & CDA folds are shared with PART A — computed once.)

--------------------------------------------------------------------------------
SCIENTIFIC FIDELITY
--------------------------------------------------------------------------------
Everything is identical to the legacy pipeline EXCEPT the learning rate:
  * Same model            : EfficientNet-B0 (torchvision), same freeze logic.
  * Same optimiser/sched  : AdamW + CosineAnnealingWarmRestarts(T0=10,T_mult=2).
  * Same training loop     : 50 epochs, patience 10 on val-loss, AMP, grad-clip 1.0.
  * Same CV                : RepeatedStratifiedKFold(5×3=15), random_state=42,
                             seed = 42 + fold  (bit-identical folds to legacy).
  * Same data              : baseline / test / tda_x5 / sd_x5 / combined_tda_sd are
                             REBUILT from ResultLegacy (no regeneration).  The test
                             split is reconstructed with the SAME seeded procedure as
                             01_data_setup.py and VERIFIED: the derived 20-image/class
                             baseline must exactly equal the archived baseline backup,
                             which guarantees the 100-image/class test set is identical
                             to the legacy run.  => the ONLY changed variable is lr.
  ONLY DIFFERENCE:  LEARNING_RATE = 1e-3   (legacy re-runs used 1e-4).

--------------------------------------------------------------------------------
RESUMABILITY  (most important operational requirement)
--------------------------------------------------------------------------------
The unit of work is one (dataset, config, method, fold).  Each completed unit is
appended as one JSON line to  <result_root>/_progress.jsonl  and fsync'd to disk.
On restart the script reads the checkpoint, skips every finished unit, and
continues exactly where it stopped.  The output CSVs are regenerated from the
checkpoint every time (idempotent), so a partial run always has up-to-date CSVs.
Killing the process at any point (Ctrl-C, power loss) loses at most the single
fold that was mid-training.

--------------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------------
  python 09_fastfix0407.py                       # both datasets, full run (needs GPU)
  python 09_fastfix0407.py --dataset PlantVillage
  python 09_fastfix0407.py --dry_run             # verify data + folds, NO training/GPU
  python 09_fastfix0407.py --max_folds 1 --epochs 2   # quick smoke test of the loop
  python 09_fastfix0407.py --fresh               # ignore checkpoint, start over

Results are written under  Results/fastfix0407_lr1e3/  (NOT under docs/ — this is a
firefighting confirmation artefact only).
"""

import argparse
import sys
import os
import re
import gc
import json
import time
import random
import shutil
from pathlib import Path

import numpy as np

# ─────────────────────────── CLI ─────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__.split('\n')[3])
parser.add_argument('--dataset', choices=['PlantVillage', 'PDR2018', 'both'],
                    default='both', help='Which dataset(s) to confirm on (default: both)')
parser.add_argument('--result_root', type=str, default=None,
                    help='Output root (default: Results/fastfix0407_lr1e3)')
parser.add_argument('--legacy_root', type=str, default=None,
                    help='ResultLegacy root (default: <this_dir>/ResultLegacy)')
parser.add_argument('--combo', type=str, default='s0.35_g7.5',
                    help='SD combo tag whose generated_images_backup holds sd_x5+CDA '
                         '(default s0.35_g7.5 = paper main combo)')
parser.add_argument('--lr', type=float, default=1e-3,
                    help='Learning rate for this confirmation run (default 1e-3)')
parser.add_argument('--epochs', type=int, default=50, help='Max epochs (default 50)')
parser.add_argument('--max_folds', type=int, default=15,
                    help='Limit folds (for smoke testing; default 15 = full)')
parser.add_argument('--dry_run', action='store_true',
                    help='Reconstruct data + build folds + report counts, NO training '
                         '(no GPU needed).  Use to validate before the long run.')
parser.add_argument('--fresh', action='store_true',
                    help='Ignore existing checkpoint and recompute everything.')
args = parser.parse_args()

# ─────────────────────────── Constants (identical to legacy, except LR) ───────
BATCH_SIZE    = 8
EPOCHS        = args.epochs
PATIENCE      = 10
LEARNING_RATE = args.lr            # ← THE ONLY INTENDED DIFFERENCE vs legacy (1e-4)
WEIGHT_DECAY  = 1e-4
N_SPLITS      = 5
N_REPEATS     = 3
N_FOLDS       = N_SPLITS * N_REPEATS
AUG_LIMIT     = 4                  # 4 per type → CDA = 4 TDA + 4 SD + 1 orig = 9×
TRAIN_COUNT   = 20
TEST_COUNT    = 100
USE_AMP       = True
VALID_EXT     = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

import platform
NUM_WORKERS = 0 if platform.system() == 'Windows' else min(4, os.cpu_count() or 4)

base_dir     = Path(__file__).parent.resolve()
legacy_root  = Path(args.legacy_root) if args.legacy_root else (base_dir / 'ResultLegacy')
result_root  = Path(args.result_root) if args.result_root else (base_dir / 'Results' / 'fastfix0407_lr1e3')
result_root.mkdir(parents=True, exist_ok=True)
progress_path = result_root / '_progress.jsonl'

# The three training configurations (identical definitions to 06_transfer_learning_comparison.py)
TRAINING_CONFIGS = {
    'Config1_PartialFreezing': {'pretrained': True,  'freeze_mode': 'partial'},
    'Config2_FromScratch':     {'pretrained': False, 'freeze_mode': 'none'},
    'Config3_FineTuneAll':     {'pretrained': True,  'freeze_mode': 'none'},
}

# Canonical training-set method names (internal).  'cda_x9' in PART A == 'combined_tda_sd'.
METHOD_DIRKEY = {                # method → which reconstructed dataset dir it reads from
    'baseline':        'baseline',
    'tda_x5':          'tda_x5',
    'sd_x5':           'sd_x5',
    'combined_tda_sd': 'combined_tda_sd',
}

# Which (config, method) units to run  (matches the user's spec exactly)
def units_for_config(config_name):
    if config_name == 'Config1_PartialFreezing':
        return ['baseline', 'tda_x5', 'sd_x5', 'combined_tda_sd']   # PART A + Config1 of PART B
    return ['baseline', 'combined_tda_sd']                           # Config2 / Config3 (PART B)

# ─────────────────────────── Torch (deferred until needed) ────────────────────
# In --dry_run we avoid requiring a GPU so the data/fold logic can be validated anywhere.
import torch
if not args.dry_run:
    if not torch.cuda.is_available():
        print("No GPU Found — training requires CUDA.  (Use --dry_run to validate data only.)")
        sys.exit(1)
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold

# Model import — SAME mechanism as legacy scripts (src package lives one level up).
project_root = base_dir.parent.resolve()
sys.path.insert(0, str(project_root))
from src.models.efficientnet_b0 import EfficientNetB0Model     # noqa: E402

# ─────────────────────────── Transforms (identical to legacy) ─────────────────
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ─────────────────────────── Dataset & fold helpers (verbatim from legacy) ────
class FoldDataset(Dataset):
    """Dataset from explicit (path, label) sample list — used for k-fold."""
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


def get_baseline_samples(bl_dir):
    """Return (paths, labels, class_names) for all baseline training originals.
    IDENTICAL ordering to legacy get_baseline_samples() → identical fold splits."""
    bl_dir = Path(bl_dir)
    class_names = sorted(d.name for d in bl_dir.iterdir() if d.is_dir())
    if not class_names:
        raise RuntimeError(f"No class directories in {bl_dir}")
    c2i = {c: i for i, c in enumerate(class_names)}
    paths, labels = [], []
    for cls in class_names:
        for f in sorted((bl_dir / cls).iterdir()):
            if f.is_file() and f.suffix.lower() in VALID_EXT:
                paths.append(str(f))
                labels.append(c2i[cls])
    if not paths:
        raise RuntimeError(f"No images in {bl_dir}")
    return paths, labels, class_names


def get_fold_aug_samples(aug_dir, train_stems, class_names, aug_limit=4, per_type=False):
    """Collect (path, label) from an augmented dataset, keeping only images whose
    source-original stem is in `train_stems` (leakage prevention).  VERBATIM copy of
    the legacy implementation (03/06) so sample selection is bit-identical."""
    aug_dir = Path(aug_dir)
    c2i = {c: i for i, c in enumerate(class_names)}
    SUFFIX_PATTERNS = [
        re.compile(r'_aug\d+$'),
        re.compile(r'_sdlo\d+$'),
        re.compile(r'_sd\d+$'),
        re.compile(r'_ra\d+$'),
    ]
    TDA_PAT_STRS = {'_aug\\d+$', '_ra\\d+$'}
    samples = []
    for cls_dir in sorted(aug_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        label = c2i.get(cls_dir.name, -1)
        if label < 0:
            continue
        aug_cnt, tda_aug_cnt, sd_aug_cnt = {}, {}, {}
        for f in sorted(cls_dir.iterdir()):
            if not f.is_file() or f.suffix.lower() not in VALID_EXT:
                continue
            stem = f.stem
            source_stem = stem
            is_aug = False
            matched_pat = None
            for pat in SUFFIX_PATTERNS:
                m = pat.search(stem)
                if m:
                    source_stem = stem[:m.start()]
                    is_aug = True
                    matched_pat = pat
                    break
            if source_stem not in train_stems:
                continue
            if is_aug:
                if per_type and matched_pat is not None:
                    is_tda_type = matched_pat.pattern in TDA_PAT_STRS
                    cnt_dict = tda_aug_cnt if is_tda_type else sd_aug_cnt
                    cnt = cnt_dict.get(source_stem, 0)
                    if cnt >= aug_limit:
                        continue
                    cnt_dict[source_stem] = cnt + 1
                else:
                    cnt = aug_cnt.get(source_stem, 0)
                    if cnt >= aug_limit:
                        continue
                    aug_cnt[source_stem] = cnt + 1
            samples.append((str(f), label))
    return samples


# ─────────────────────────── Data reconstruction from ResultLegacy ────────────
def _seeded_split_selection(data_og_dir):
    """Replicate 01_data_setup.py's seeded selection EXACTLY.
    Returns {class: (train_files[list], test_files[list])}."""
    data_og_dir = Path(data_og_dir)
    random.seed(42)                     # 01_data_setup.py sets seed once, before the class loop
    # MUST mirror 01_data_setup.py EXACTLY: it iterates classes via raw iterdir() order
    # (NOT sorted).  Because random.shuffle() consumes the shared RNG stream once per
    # class, the class order determines which images each class draws — so any reorder
    # changes the selection.  The determinism check below verifies this matches the
    # archived baseline (which case-sensitive sorted() does NOT — verified).
    classes = [d.name for d in data_og_dir.iterdir() if d.is_dir()]
    out = {}
    for cls in classes:
        cls_path = data_og_dir / cls
        all_images = [f for f in os.listdir(cls_path)
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(all_images)
        selected = all_images[:TRAIN_COUNT + TEST_COUNT]
        train_files = selected[:TRAIN_COUNT]
        test_files = selected[TRAIN_COUNT:TRAIN_COUNT + TEST_COUNT]
        out[cls] = (train_files, test_files)
    return out


def prepare_dataset(ds_name, copy_test=True):
    """Rebuild the datasets/{baseline,test,tda_x5,sd_x5,combined_tda_sd} needed for
    `ds_name` from ResultLegacy, WITHOUT regenerating any images, and VERIFY the
    reconstruction against the archived baseline backup.

    Returns a dict with paths, or raises on any integrity failure."""
    ds_legacy = legacy_root / ds_name
    results_l = ds_legacy / 'Results'
    data_og   = ds_legacy / 'Data_OG'
    baseline_backup = results_l / '_phase0_backup' / 'baseline' / 'train'
    tda_backup      = results_l / '_phase0_backup' / 'tda_x5'   / 'train'

    for p in (data_og, baseline_backup, tda_backup):
        if not p.exists():
            raise RuntimeError(f"[{ds_name}] required legacy path missing: {p}")

    # Locate the best-combo run that holds sd_x5 (GDA) + combined_tda_sd (CDA) backups.
    combo_dir = None
    candidates = sorted(results_l.glob(f'*{args.combo}*'))
    for c in candidates:
        gib = c / 'generated_images_backup'
        if (gib / 'sd_x5' / 'train').exists() and (gib / 'combined_tda_sd' / 'train').exists():
            combo_dir = c                     # take the last (latest timestamp) match
    if combo_dir is None:
        raise RuntimeError(f"[{ds_name}] no run matching '*{args.combo}*' with both "
                           f"sd_x5 and combined_tda_sd backups under {results_l}")
    sd_backup  = combo_dir / 'generated_images_backup' / 'sd_x5'          / 'train'
    cda_backup = combo_dir / 'generated_images_backup' / 'combined_tda_sd' / 'train'

    # ── Reconstruct + VERIFY the seeded split (baseline must match the archive) ──
    sel = _seeded_split_selection(data_og)
    for cls, (train_files, test_files) in sel.items():
        backup_cls = baseline_backup / cls
        archived = {f.name for f in backup_cls.iterdir() if f.is_file()}
        derived = set(train_files)
        if derived != archived:
            raise RuntimeError(
                f"[{ds_name}/{cls}] DETERMINISM CHECK FAILED: reconstructed baseline "
                f"({len(derived)}) != archived baseline ({len(archived)}); "
                f"overlap={len(derived & archived)}.  Test-set reconstruction cannot be "
                f"trusted — aborting to preserve scientific validity.")
        if len(test_files) != TEST_COUNT:
            raise RuntimeError(f"[{ds_name}/{cls}] expected {TEST_COUNT} test imgs, got {len(test_files)}")

    # ── Build the test/ ImageFolder (copy the verified 100/class), cached ──
    ds_work = result_root / ds_name / '_datasets'
    test_dir = ds_work / 'test'
    flag = ds_work / 'test_ok.flag'
    if copy_test and not flag.exists():
        if test_dir.exists():
            shutil.rmtree(test_dir)
        for cls, (_, test_files) in sel.items():
            (test_dir / cls).mkdir(parents=True, exist_ok=True)
            for fn in test_files:
                shutil.copy(str(data_og / cls / fn), str(test_dir / cls / fn))
        flag.write_text(f"verified test set: {TEST_COUNT}/class from {data_og}\n")

    return {
        'baseline':        baseline_backup,   # archived == verified-identical to legacy
        'tda_x5':          tda_backup,
        'sd_x5':           sd_backup,
        'combined_tda_sd': cda_backup,
        'test':            test_dir,
        'combo_dir':       combo_dir,
    }


# ─────────────────────────── Core train + eval (merges 03/06 logic) ───────────
def train_and_eval(tr_samples, val_samples, test_dir, class_names,
                   pretrained, freeze_mode, seed):
    """Identical to legacy _train_eval / _train_and_eval, parameterised by
    (pretrained, freeze_mode).  Uses module LEARNING_RATE (=1e-3 here)."""
    torch.manual_seed(seed);   np.random.seed(seed)
    random.seed(seed);         torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    num_classes = len(class_names)
    tr_ds = FoldDataset(tr_samples, transform_train)
    vl_ds = FoldDataset(val_samples, transform_test)
    te_ds = datasets.ImageFolder(str(test_dir), transform=transform_test)

    model = EfficientNetB0Model(num_classes=num_classes, pretrained=pretrained)
    if freeze_mode == 'partial':
        for p in model.parameters():
            p.requires_grad = False
        for p in model.model.classifier.parameters():
            p.requires_grad = True
        for p in model.model.features[-3:].parameters():
            p.requires_grad = True
    # freeze_mode == 'none' → all trainable
    model = model.to(device)

    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True,
                           num_workers=NUM_WORKERS, pin_memory=True, drop_last=False,
                           persistent_workers=(NUM_WORKERS > 0))
    vl_loader = DataLoader(vl_ds, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=True,
                           persistent_workers=(NUM_WORKERS > 0))
    te_loader = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=True,
                           persistent_workers=(NUM_WORKERS > 0))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-7)

    try:
        scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    best_vl, patience, best_state = float('inf'), 0, None
    for epoch in range(EPOCHS):
        model.train()
        for X, y in tr_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                out = model(X)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        vl_run = vl_tot = 0
        with torch.no_grad():
            for X, y in vl_loader:
                X, y = X.to(device), y.to(device)
                with torch.amp.autocast('cuda', enabled=USE_AMP):
                    out = model(X)
                vl_run += criterion(out.float(), y).item()
                vl_tot += 1
        scheduler.step()
        vl = vl_run / max(1, vl_tot)
        if vl < best_vl:
            best_vl = vl; patience = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= PATIENCE:
                break

    if best_state:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    preds_all, labels_all, probs_all = [], [], []
    with torch.no_grad():
        for X, y in te_loader:
            X, y = X.to(device), y.to(device)
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                out = model(X)
            probs_all.extend(torch.softmax(out.float(), 1).cpu().numpy())
            preds_all.extend(out.argmax(1).cpu().numpy())
            labels_all.extend(y.cpu().numpy())

    probs_all = np.array(probs_all)
    acc  = accuracy_score(labels_all, preds_all)
    prec = precision_score(labels_all, preds_all, average='weighted', zero_division=0)
    rec  = recall_score(labels_all, preds_all, average='weighted', zero_division=0)
    f1   = f1_score(labels_all, preds_all, average='weighted', zero_division=0)
    mcc  = matthews_corrcoef(labels_all, preds_all)
    try:
        auc = (roc_auc_score(labels_all, probs_all[:, 1]) if num_classes == 2
               else roc_auc_score(labels_all, probs_all, multi_class='ovr', average='weighted'))
    except Exception:
        auc = 0.0

    del model, optimizer, scheduler, tr_loader, vl_loader, te_loader
    if not args.dry_run:
        torch.cuda.empty_cache()
    gc.collect()
    return dict(acc=float(acc), prec=float(prec), rec=float(rec),
                f1=float(f1), mcc=float(mcc), auc=float(auc))


# ─────────────────────────── Checkpoint (resume) ──────────────────────────────
def load_progress():
    """Read the append-only checkpoint into {key_tuple: record}."""
    done = {}
    if args.fresh or not progress_path.exists():
        return done
    with open(progress_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                      # tolerate a half-written trailing line
            done[(r['dataset'], r['config'], r['method'], int(r['fold']))] = r
    return done


def append_progress(record):
    """Append one completed unit and force it to disk (crash-safe)."""
    with open(progress_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record) + '\n')
        f.flush()
        os.fsync(f.fileno())


# ─────────────────────────── CSV generation from checkpoint ───────────────────
def _agg_rows(records, key_order):
    """Given per-fold dicts, append AVG/STD (population std, matching legacy np.std)."""
    accs = {k: [] for k in ['acc', 'prec', 'rec', 'f1', 'mcc', 'auc']}
    for r in records:
        for k in accs:
            accs[k].append(r[k])
    avg = {k: float(np.mean(v)) for k, v in accs.items()}
    std = {k: float(np.std(v)) for k, v in accs.items()}
    return avg, std


def write_csvs(ds_name, done):
    """Rebuild both CSVs for `ds_name` from the checkpoint (idempotent).
    Directly comparable to the legacy files of the same name."""
    import csv
    ds_out = result_root / ds_name
    partA_dir = ds_out / 'aug_comparison_config1_lr1e3'
    partB_dir = ds_out / 'training_config_comparison'
    partA_dir.mkdir(parents=True, exist_ok=True)
    partB_dir.mkdir(parents=True, exist_ok=True)

    # ---- PART A : metrics_summary.csv  (Config 1 only; cda label = cda_x9) ----
    A_LABEL = {'baseline': 'baseline', 'tda_x5': 'tda_x5',
               'sd_x5': 'sd_x5', 'combined_tda_sd': 'cda_x9'}
    rowsA = []
    for method in ['baseline', 'tda_x5', 'sd_x5', 'combined_tda_sd']:
        recs = [done[k] for k in sorted(done) if k[0] == ds_name
                and k[1] == 'Config1_PartialFreezing' and k[2] == method]
        recs = sorted(recs, key=lambda r: int(r['fold']))
        for r in recs:
            rowsA.append({'Exp': A_LABEL[method], 'Trial': r['fold'],
                          'Acc': r['acc'], 'Prec': r['prec'], 'Rec': r['rec'],
                          'F1': r['f1'], 'MCC': r['mcc'], 'AUC': r['auc'],
                          'Train_Count': TRAIN_COUNT})
        if len(recs) == N_FOLDS:
            avg, std = _agg_rows(recs, None)
            for kind, d in [('AVG', avg), ('STD', std)]:
                rowsA.append({'Exp': A_LABEL[method], 'Trial': kind,
                              'Acc': d['acc'], 'Prec': d['prec'], 'Rec': d['rec'],
                              'F1': d['f1'], 'MCC': d['mcc'], 'AUC': d['auc'],
                              'Train_Count': TRAIN_COUNT})
    if rowsA:
        with open(partA_dir / 'metrics_summary.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['Exp', 'Trial', 'Acc', 'Prec', 'Rec',
                                              'F1', 'MCC', 'AUC', 'Train_Count'])
            w.writeheader(); w.writerows(rowsA)

    # ---- PART B : all_configs_comparison.csv  (3 configs × {baseline, CDA}) ----
    rowsB = []
    for config_name in TRAINING_CONFIGS:
        for method in ['baseline', 'combined_tda_sd']:
            recs = [done[k] for k in sorted(done) if k[0] == ds_name
                    and k[1] == config_name and k[2] == method]
            recs = sorted(recs, key=lambda r: int(r['fold']))
            for r in recs:
                rowsB.append({'Config': config_name, 'Dataset': method, 'Fold': r['fold'],
                              'Acc': r['acc'], 'Prec': r['prec'], 'Rec': r['rec'],
                              'F1': r['f1'], 'MCC': r['mcc'], 'AUC': r['auc']})
            if len(recs) == N_FOLDS:
                avg, std = _agg_rows(recs, None)
                for kind, d in [('AVG', avg), ('STD', std)]:
                    rowsB.append({'Config': config_name, 'Dataset': method, 'Fold': kind,
                                  'Acc': d['acc'], 'Prec': d['prec'], 'Rec': d['rec'],
                                  'F1': d['f1'], 'MCC': d['mcc'], 'AUC': d['auc']})
    if rowsB:
        with open(partB_dir / 'all_configs_comparison.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['Config', 'Dataset', 'Fold', 'Acc', 'Prec',
                                              'Rec', 'F1', 'MCC', 'AUC'])
            w.writeheader(); w.writerows(rowsB)


# ─────────────────────────── Legacy comparison summary ───────────────────────
def _read_legacy_avg(ds_name):
    """Read legacy (lr=1e-4) config AVG accuracies for side-by-side comparison."""
    import csv
    p = legacy_root / ds_name / 'Results' / 'training_config_comparison' / 'all_configs_comparison.csv'
    out = {}
    if not p.exists():
        return out
    with open(p, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['Fold'] == 'AVG':
                out[(r['Config'], r['Dataset'])] = float(r['Acc'])
    return out


def print_and_save_summary(ds_name, done):
    """Print the confirmation verdict and save RUN_SUMMARY.txt (NOT in docs)."""
    def avg_of(config, method):
        recs = [done[k] for k in done if k[0] == ds_name and k[1] == config and k[2] == method]
        if len(recs) < N_FOLDS:
            return None
        return float(np.mean([r['acc'] for r in recs]))

    legacy = _read_legacy_avg(ds_name)
    lines = []
    lines.append(f"\n{'='*76}")
    lines.append(f"CONFIRMATION SUMMARY — {ds_name}   (this run lr={LEARNING_RATE:g}  vs  legacy lr=1e-4)")
    lines.append(f"{'='*76}")
    lines.append(f"{'Config':<26}{'Dataset':<18}{'1e-3 (this)':>14}{'1e-4 (legacy)':>16}")
    for config in TRAINING_CONFIGS:
        for method in ['baseline', 'combined_tda_sd']:
            a = avg_of(config, method)
            l = legacy.get((config, method))
            a_s = f"{a*100:.2f}%" if a is not None else "  (pending)"
            l_s = f"{l*100:.2f}%" if l is not None else "     n/a"
            lines.append(f"{config:<26}{method:<18}{a_s:>14}{l_s:>16}")

    c1b, c3b = avg_of('Config1_PartialFreezing', 'baseline'), avg_of('Config3_FineTuneAll', 'baseline')
    c1c, c3c = avg_of('Config1_PartialFreezing', 'combined_tda_sd'), avg_of('Config3_FineTuneAll', 'combined_tda_sd')
    lines.append("-" * 76)
    if None not in (c1b, c3b, c1c, c3c):
        verdict_b = "Config1 > Config3" if c1b > c3b else "Config3 >= Config1"
        verdict_c = "Config1 > Config3" if c1c > c3c else "Config3 >= Config1"
        lines.append(f"  baseline: {verdict_b}  (C1 {c1b*100:.2f} vs C3 {c3b*100:.2f}, Δ={ (c1b-c3b)*100:+.2f} pp)")
        lines.append(f"  CDA     : {verdict_c}  (C1 {c1c*100:.2f} vs C3 {c3c*100:.2f}, Δ={ (c1c-c3c)*100:+.2f} pp)")
        hyp = (c1b > c3b) and (c1c > c3c)
        lines.append(f"  ⇒ At lr={LEARNING_RATE:g}, Config 1 {'IS' if hyp else 'is NOT'} the best config "
                     f"→ hypothesis {'CONFIRMED' if hyp else 'NOT reproduced'}.")
    else:
        lines.append("  (verdict pending — not all 15 folds complete yet)")
    text = '\n'.join(lines)
    print(text)
    (result_root / ds_name / 'RUN_SUMMARY.txt').write_text(text + '\n', encoding='utf-8')


# ─────────────────────────── Per-dataset driver ──────────────────────────────
def run_dataset(ds_name, done):
    print(f"\n{'#'*76}\n# DATASET: {ds_name}   (lr={LEARNING_RATE:g}, {N_FOLDS} folds, "
          f"epochs={EPOCHS})\n{'#'*76}")
    paths = prepare_dataset(ds_name, copy_test=not args.dry_run)
    print(f"  combo run : {paths['combo_dir'].name}")
    print(f"  data      : baseline={paths['baseline']}")
    print(f"              tda_x5={paths['tda_x5']}")
    print(f"              sd_x5 ={paths['sd_x5']}")
    print(f"              cda   ={paths['combined_tda_sd']}")

    bl_paths, bl_labels, class_names = get_baseline_samples(paths['baseline'])
    print(f"  baseline  : {len(bl_paths)} imgs, {len(class_names)} classes "
          f"({len(bl_paths)//len(class_names)}/class)")

    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)
    folds = list(rskf.split(bl_paths, bl_labels))

    # Log model param counts once per config (verification artefact, like legacy).
    if not args.dry_run:
        _log_params(ds_name)

    total = done_count = 0
    for fold_idx, (tr_idx, vl_idx) in enumerate(folds):
        if fold_idx >= args.max_folds:
            break
        train_stems = {Path(bl_paths[i]).stem for i in tr_idx}
        val_samples = [(bl_paths[i], bl_labels[i]) for i in vl_idx]
        tr_baseline = [(bl_paths[i], bl_labels[i]) for i in tr_idx]

        for config_name, cfg in TRAINING_CONFIGS.items():
            for method in units_for_config(config_name):
                total += 1
                key = (ds_name, config_name, method, fold_idx + 1)
                if key in done:
                    done_count += 1
                    continue

                # Build this fold's training sample list (identical rules to legacy).
                if method == 'baseline':
                    tr_samples = tr_baseline
                elif method == 'combined_tda_sd':
                    tr_samples = get_fold_aug_samples(paths['combined_tda_sd'], train_stems,
                                                      class_names, aug_limit=AUG_LIMIT, per_type=True)
                else:   # tda_x5 or sd_x5
                    tr_samples = get_fold_aug_samples(paths[method], train_stems,
                                                      class_names, aug_limit=AUG_LIMIT)
                if not tr_samples:
                    print(f"    [skip] {config_name}/{method} F{fold_idx+1}: no samples")
                    continue

                if args.dry_run:
                    print(f"    [dry] {config_name:<24} {method:<16} F{fold_idx+1:<2} "
                          f"train={len(tr_samples):4d}  val={len(val_samples)}")
                    continue

                t0 = time.time()
                m = train_and_eval(tr_samples, val_samples, paths['test'], class_names,
                                   cfg['pretrained'], cfg['freeze_mode'], seed=42 + fold_idx)
                rec = {'dataset': ds_name, 'config': config_name, 'method': method,
                       'fold': fold_idx + 1, 'n_train': len(tr_samples),
                       'lr': LEARNING_RATE, 'ts': time.strftime('%Y-%m-%dT%H:%M:%S'),
                       **m}
                append_progress(rec)
                done[key] = rec
                done_count += 1
                write_csvs(ds_name, done)      # keep CSVs fresh after every unit
                print(f"    {config_name:<24} {method:<16} F{fold_idx+1:<2} | "
                      f"Acc={m['acc']:.4f} F1={m['f1']:.4f} MCC={m['mcc']:.4f} "
                      f"({time.time()-t0:.0f}s)  [{done_count} done]")

    if not args.dry_run:
        write_csvs(ds_name, done)
        print_and_save_summary(ds_name, done)
    else:
        print(f"\n  [dry-run] {ds_name}: reconstruction + folds validated "
              f"({total} total units would run).")


def _log_params(ds_name):
    """Write model_params_<config>.csv for each config (trainable/frozen counts)."""
    import csv
    out = result_root / ds_name / 'training_config_comparison'
    out.mkdir(parents=True, exist_ok=True)
    for config_name, cfg in TRAINING_CONFIGS.items():
        model = EfficientNetB0Model(num_classes=5, pretrained=cfg['pretrained'])
        if cfg['freeze_mode'] == 'partial':
            for p in model.parameters():
                p.requires_grad = False
            for p in model.model.classifier.parameters():
                p.requires_grad = True
            for p in model.model.features[-3:].parameters():
                p.requires_grad = True
        tot = sum(p.numel() for p in model.parameters())
        tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        cdir = out / config_name
        cdir.mkdir(parents=True, exist_ok=True)
        with open(cdir / f'model_params_{config_name}.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['config', 'total_params', 'trainable_params', 'frozen_params',
                        'pretrained', 'freeze_mode', 'learning_rate'])
            w.writerow([config_name, tot, tr, tot - tr, cfg['pretrained'],
                        cfg['freeze_mode'], LEARNING_RATE])
        del model
        gc.collect()


# ─────────────────────────── Main ────────────────────────────────────────────
def main():
    print(f"\n{'='*76}")
    print(f"09_fastfix0407.py — CONFIRMATION RUN at lr = {LEARNING_RATE:g}")
    print(f"  result_root : {result_root}")
    print(f"  legacy_root : {legacy_root}")
    print(f"  datasets    : {args.dataset}")
    print(f"  resume      : checkpoint has "
          f"{0 if args.fresh else len(load_progress())} completed units"
          f"{' (IGNORED: --fresh)' if args.fresh else ''}")
    print(f"  mode        : {'DRY-RUN (no training)' if args.dry_run else 'TRAIN'}")
    print(f"{'='*76}")

    ds_list = ['PlantVillage', 'PDR2018'] if args.dataset == 'both' else [args.dataset]
    done = load_progress()

    # Persist an immutable record of the run configuration (not in docs/).
    (result_root / 'RUN_INFO.txt').write_text(
        f"09_fastfix0407.py confirmation run\n"
        f"learning_rate = {LEARNING_RATE:g}  (legacy re-runs used 1e-4)\n"
        f"optimizer=AdamW wd={WEIGHT_DECAY}  sched=CosineAnnealingWarmRestarts(T0=10,T_mult=2)\n"
        f"cv=RepeatedStratifiedKFold({N_SPLITS}x{N_REPEATS}={N_FOLDS}) seed=42  seed_per_fold=42+fold\n"
        f"epochs={EPOCHS} patience={PATIENCE} batch={BATCH_SIZE} amp={USE_AMP} aug_limit={AUG_LIMIT}\n"
        f"data reconstructed & verified from ResultLegacy (only lr differs from legacy)\n",
        encoding='utf-8')

    for ds in ds_list:
        try:
            run_dataset(ds, done)
        except Exception as e:
            print(f"\n[ERROR] dataset {ds}: {e}")
            import traceback; traceback.print_exc()
            # Continue to the next dataset; checkpoint preserves completed units.

    print(f"\n{'='*76}\nDONE.  Re-run the same command any time to resume/refresh CSVs.\n{'='*76}")


if __name__ == '__main__':
    main()
