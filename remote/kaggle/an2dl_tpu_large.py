# %% [code]
# Kaggle script kernel (TPU v5e-8): writes train_tpu.py and runs the two recipes in parallel, one TPU chip each.
# SMOKE = 1: short check (30 steps, 64 val / test images); SMOKE = 0: real fold-0 runs.
import os, subprocess, sys, threading, time

SMOKE = 0
JOBS = [("convnext_l", 0, 0), ("convnext_l", 1, 1), ("convnext_l", 2, 2), ("dinov3_l", 0, 3), ("dinov3_l", 1, 4)]
TRAIN_SRC = r'''# AN2DL SPAGHETTI-1: one model, one fold, on ONE TPU chip (torch_xla, bf16). Started by the launcher.
# Recipes (agreed 2026-12-07):
#   convnext_l: ConvNeXt-Large 384, soft pseudo-labels of the Kaggle-0.8652 ensemble on all test images
#               (target = teacher probs x teacher confidence), TrivialAugment + MixUp/CutMix (noisy student)
#   dinov3_l:   DINOv3 ViT-Large 384, no pseudo-labels, layer-wise lr decay, TrivialAugment + MixUp/CutMix
# Both: no E/C cleaning, copies trained with their original's label, selection on the original validation
# images (weighted F1), EMA weights, 8-view TTA (4 rotations x flip) on the test.
import argparse, copy, glob, json, math, os, random, time
import numpy as np, pandas as pd
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode, TrivialAugmentWide
from sklearn.metrics import f1_score
import timm, timm.optim
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.distributed.parallel_loader as pl

RECIPES = {
    "convnext_l": dict(model="convnext_large.fb_in22k_ft_in1k_384", img=384, epochs=12, warmup=1, lr=1e-4, wd=0.05,
                       drop_path=0.2, layer_decay=None, pseudo=True, ema=0.999),
    "dinov3_l": dict(model="vit_large_patch16_dinov3.lvd1689m", img=384, epochs=20, warmup=2, lr=1.5e-4, wd=0.05,
                     drop_path=0.2, layer_decay=0.85, pseudo=False, ema=0.998),
}
N_CLASSES, BATCH, EVAL_BATCH, SMOOTH = 10, 16, 32, 0.1
FACTORS = np.array([1.5, 1, 1, 1, 1, 1, 0.7, 1, 1, 1], dtype=np.float32)   # the 0.8652 class factors
NOISE_P, NOISE_SIGMA = 0.3, (0.005, 0.04)
NUM_WORKERS = 8   # per process (two processes share the host)


DATA_ROOT = os.environ.get("DATA_ROOT", "/kaggle/input")   # Kaggle default; Colab: the folder with the unzipped data


def find(name):
    hits = sorted(glob.glob(f"{DATA_ROOT}/**/{name}", recursive=True))
    assert hits, f"{name} not found under {DATA_ROOT}"
    return hits[0]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_uint8(path):
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1)   # 3x256x256


class TrainAug:
    def __init__(self):
        self.ta = TrivialAugmentWide()

    def __call__(self, x):                                   # x uint8 CxHxW
        x = torch.rot90(x, random.randrange(4), dims=(1, 2))
        if random.random() < 0.5:
            x = torch.flip(x, dims=(2,))
        size = x.shape[-1]
        pad = math.ceil(size * (math.sqrt(2) - 1) / 2) + 1   # free rotation without black corners
        x = TF.pad(x, [pad] * 4, padding_mode="reflect")
        x = TF.rotate(x, random.uniform(0, 360), interpolation=InterpolationMode.BILINEAR)
        x = TF.center_crop(x, [size, size])
        x = self.ta(x).float() / 255
        if random.random() < NOISE_P:
            x = x + torch.randn_like(x) * random.uniform(*NOISE_SIGMA)
        return x.clamp(0, 1)


class DS(torch.utils.data.Dataset):
    def __init__(self, paths, targets=None, aug=None, view=0, mean=None, std=None, perms=None):
        self.paths, self.targets, self.aug, self.view, self.perms = paths, targets, aug, view, perms
        self.mean, self.std = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = load_uint8(self.paths[i])
        if self.perms is not None and self.perms[i] is not None:   # RGB fix: channels back in order
            x = x[list(self.perms[i])]
        if self.aug is not None:
            x = self.aug(x)
        else:
            x = torch.rot90(x, self.view % 4, dims=(1, 2))
            if self.view >= 4:
                x = torch.flip(x, dims=(2,))
            x = x.float() / 255
        x = (x - self.mean) / self.std
        y = self.targets[i] if self.targets is not None else torch.zeros(N_CLASSES)
        return x, y


def collate_mix(batch):
    """MixUp (alpha 0.2) or CutMix (alpha 1) on half of the batches, on the CPU: shapes stay fixed for XLA."""
    x = torch.stack([b[0] for b in batch]); y = torch.stack([b[1] for b in batch])
    if random.random() < 0.5:
        if random.random() < 0.5:
            lam = float(np.random.beta(0.2, 0.2))
            x = lam * x + (1 - lam) * x.flip(0)
        else:
            lam = float(np.random.beta(1.0, 1.0))
            H, W = x.shape[-2:]
            rh, rw = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
            cy, cx = random.randrange(H), random.randrange(W)
            y1, y2, x1, x2 = max(cy - rh // 2, 0), min(cy + rh // 2, H), max(cx - rw // 2, 0), min(cx + rw // 2, W)
            x = x.clone(); x[:, :, y1:y2, x1:x2] = x.flip(0)[:, :, y1:y2, x1:x2]
            lam = 1 - (y2 - y1) * (x2 - x1) / (H * W)
        y = lam * y + (1 - lam) * y.flip(0)
    return x, y


class Net(nn.Module):
    def __init__(self, m, img):
        super().__init__()
        self.m, self.img = m, img

    def forward(self, x):                                     # 256 px in, model size on the TPU
        if x.shape[-1] != self.img:
            x = F.interpolate(x, size=(self.img, self.img), mode="bilinear", align_corners=False)
        return self.m(x)


def soft_ce(logits, y):
    return -(y * F.log_softmax(logits.float(), dim=1)).sum(1).mean()


@torch.no_grad()
def ema_update(ema, model, d):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.mul_(d).add_(p.detach(), alpha=1 - d)
    for e, b in zip(ema.buffers(), model.buffers()):
        e.copy_(b)


@torch.no_grad()
def predict(model, ds, device, n_limit=None):
    """Softmax probabilities; the last batch is padded so every batch has the same shape (no recompilation)."""
    model.eval()
    if n_limit is not None:
        ds = torch.utils.data.Subset(ds, range(min(n_limit, len(ds))))
    loader = torch.utils.data.DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False, num_workers=NUM_WORKERS)
    out = []
    for x, _ in loader:
        k = len(x)
        if k < EVAL_BATCH:
            x = torch.cat([x, x[:1].expand(EVAL_BATCH - k, *x.shape[1:])])
        with torch.autocast("xla", dtype=torch.bfloat16):
            p = torch.softmax(model(x.to(device)).float(), dim=1)
        out.append((p, k))
        xm.mark_step()
    return np.concatenate([p.cpu().numpy()[:k] for p, k in out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0); ap.add_argument("--out", default="/kaggle/working")
    a = ap.parse_args()
    R = RECIPES[a.recipe]
    out = os.path.join(a.out, f"{a.recipe}_fold{a.fold}"); os.makedirs(out, exist_ok=True)
    random.seed(a.fold); np.random.seed(a.fold); torch.manual_seed(a.fold)
    device = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
    log(f"{a.recipe} fold {a.fold} smoke={a.smoke} | device {device} | timm {timm.__version__} | torch {torch.__version__}")

    folds = pd.read_csv(find("train_folds_v4.csv"), dtype={"id": str})
    man = pd.read_csv(find("team_train_manifest.csv"), dtype={"id": str}).set_index("id")
    sample = pd.read_csv(find("sample_submission.csv"), dtype={"id": str})
    train_dir, test_dir = os.path.dirname(find("train_00000.png")), os.path.dirname(find("test_00000.png"))
    is_copy = man.loc[folds["id"], "is_copy"].astype(str).str.lower().eq("true").to_numpy()
    y_orig = man.loc[folds["id"], "original_label"].astype(int).to_numpy()   # copies: label of their original
    is_val = (folds["fold"] == a.fold).to_numpy()
    tr_paths = [os.path.join(train_dir, f"{i}.png") for i in folds["id"][~is_val]]
    va_paths = [os.path.join(train_dir, f"{i}.png") for i in folds["id"][is_val]]
    te_paths = [os.path.join(test_dir, f"{i}.png") for i in sample["id"]]
    te_perms = [None] * len(te_paths)                      # RGB fix: test images with permuted channels
    perm_file = glob.glob(f"{DATA_ROOT}/**/test_rgb_perm.csv", recursive=True)
    if os.environ.get("RGB_FIX", "1") != "0" and perm_file:
        pm = pd.read_csv(perm_file[0], dtype={"id": str}).set_index("id")["perm"].to_dict()
        te_perms = [tuple(int(c) for c in pm[i].split(",")) if i in pm else None for i in sample["id"]]
    log(f"RGB fix: {sum(p is not None for p in te_perms)} test images with channels put back in order")
    eye = np.eye(N_CLASSES, dtype=np.float32)
    tr_targets = eye[y_orig[~is_val]] * (1 - SMOOTH) + SMOOTH / N_CLASSES
    paths, targets = list(tr_paths), [tr_targets]
    if R["pseudo"]:
        t = np.load(find("teacher_0.8652_probs_no_factors.npy")).astype(np.float32) * FACTORS
        t /= t.sum(1, keepdims=True)
        assert len(t) == len(te_paths)
        w = t.max(1, keepdims=True)                           # weight = teacher confidence (pl_conf_weight 1)
        paths += te_paths; targets.append((w * ((1 - SMOOTH) * t + SMOOTH / N_CLASSES)).astype(np.float32))
    targets = torch.from_numpy(np.concatenate(targets))
    log(f"train {len(tr_paths)} real + {len(paths) - len(tr_paths)} pseudo | val {len(va_paths)} "
        f"({int((~is_copy[is_val]).sum())} originals) | test {len(te_paths)}")

    m = timm.create_model(R["model"], pretrained=True, num_classes=N_CLASSES, drop_path_rate=R["drop_path"],
                          **({"img_size": R["img"]} if "vit" in R["model"] else {}))
    mean, std = m.pretrained_cfg["mean"], m.pretrained_cfg["std"]
    model = Net(m, R["img"]).to(device)
    ema = copy.deepcopy(model)
    opt = timm.optim.create_optimizer_v2(model.m, opt="adamw", lr=R["lr"], weight_decay=R["wd"],
                                         **({"layer_decay": R["layer_decay"]} if R["layer_decay"] else {}))
    train_perms = [None] * len(tr_paths) + (te_perms if R["pseudo"] else [])
    train_ds = DS(paths, targets, aug=TrainAug(), mean=mean, std=std, perms=train_perms)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH, shuffle=True, drop_last=True, num_workers=NUM_WORKERS,
                                         collate_fn=collate_mix, persistent_workers=True, prefetch_factor=4)
    steps_ep = len(loader) if not a.smoke else 30
    epochs = R["epochs"] if not a.smoke else 1
    total, warm = epochs * steps_ep, R["warmup"] * steps_ep if not a.smoke else 5
    base_lrs = [g["lr"] for g in opt.param_groups]
    val_ds = DS(va_paths, mean=mean, std=std)
    val_orig = ~is_copy[is_val]; y_val = y_orig[is_val]
    step, best, best_state, hist = 0, -1.0, None, []
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); losses = []
        for i, (x, y) in enumerate(pl.MpDeviceLoader(loader, device)):
            if i >= steps_ep:
                break
            f = step / max(1, warm) if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            f = min(max(f, 1e-6), 1 - 1e-6)    # never exactly 0 or 1: XLA would compile a new graph for them
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * f
            with torch.autocast("xla", dtype=torch.bfloat16):
                logits = model(x)
            loss = soft_ce(logits, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            ema_update(ema, model, min(R["ema"], (1 + step) / (10 + step)))
            xm.mark_step()
            losses.append(loss.detach()); step += 1
            if a.smoke and i in (0, 1, 2, 10, 29):
                log(f"  step {i}: {time.time() - t0:.1f} s since epoch start")
        tl = float(torch.stack(losses).mean().cpu())
        p = predict(ema, val_ds, device, n_limit=64 if a.smoke else None)
        n = len(p); f1o = f1_score(y_val[:n][val_orig[:n]], p.argmax(1)[val_orig[:n]], average="weighted")
        improved = f1o > best
        if improved:
            best = f1o; best_state = {k: v.cpu() for k, v in ema.state_dict().items()}
            np.save(os.path.join(out, "val_probs.npy"), p)
        hist.append({"epoch": ep, "train_loss": tl, "f1_originals": f1o, "seconds": time.time() - t0})
        pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
        log(f"epoch {ep}/{epochs} | loss {tl:.3f} | wF1 originals {f1o:.4f}{' *best*' if improved else ''} | {time.time() - t0:.0f} s")
    ema.load_state_dict(best_state)
    t0 = time.time(); views = range(2) if a.smoke else range(8)
    tp = np.mean([predict(ema, DS(te_paths, view=v, mean=mean, std=std, perms=te_perms), device, n_limit=64 if a.smoke else None)
                  for v in views], axis=0)
    np.save(os.path.join(out, "test_probs.npy"), tp)
    if not a.smoke:
        pd.DataFrame({"id": sample["id"], "label": tp.argmax(1)}).to_csv(os.path.join(out, "submission.csv"), index=False)
    pd.DataFrame({"id": folds["id"][is_val].to_numpy()[:len(p)]}).to_csv(os.path.join(out, "val_ids.csv"), index=False)
    torch.save(best_state, os.path.join(out, "best_ema.pt"))   # weights of the best epoch (EMA)
    json.dump({"recipe": a.recipe, **R, "best_f1_originals": best}, open(os.path.join(out, "summary.json"), "w"), indent=1)
    log(f"DONE {a.recipe}: best wF1 originals {best:.4f} | test TTA {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
'''

print(time.strftime("%H:%M:%S"), "launcher start | SMOKE", SMOKE, flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "--no-deps", "timm"], check=False)
subprocess.run([sys.executable, "-c", "import torch, torch_xla, timm; print('torch', torch.__version__, '| torch_xla', "
                "torch_xla.__version__, '| timm', timm.__version__)"], check=False)
subprocess.run("ls /kaggle/input; ls /kaggle/input/* | head -20; nproc; free -g | head -2", shell=True, check=False)
os.makedirs("/kaggle/working", exist_ok=True)
script = "/kaggle/working/train_tpu.py"
with open(script, "w") as f:
    f.write(TRAIN_SRC)


def env_for(chip):
    e = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", PJRT_DEVICE="TPU", TPU_VISIBLE_CHIPS=str(chip), TPU_CHIPS_PER_PROCESS_BOUNDS="1,1,1",
             TPU_PROCESS_BOUNDS="1,1,1", TPU_PROCESS_PORT=str(8476 + chip),
             TPU_PROCESS_ADDRESSES=f"localhost:{8476 + chip}", CLOUD_TPU_TASK_ID="0")
    return e


codes = {}


def run(recipe, fold, chip):
    with open(f"/kaggle/working/log_{recipe}_fold{fold}.txt", "w") as lf:
        p = subprocess.Popen([sys.executable, "-u", script, "--recipe", recipe, "--fold", str(fold), "--smoke", str(SMOKE)],
                             env=env_for(chip), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            lf.write(line); lf.flush()
            print(f"[{recipe} f{fold}] {line}", end="", flush=True)
        codes[f"{recipe}_f{fold}"] = p.wait()


threads = [threading.Thread(target=run, args=job) for job in JOBS]
for t in threads:
    t.start(); time.sleep(20)                          # staggered start
for t in threads:
    t.join()
print(time.strftime("%H:%M:%S"), "launcher end | exit codes", codes, flush=True)
