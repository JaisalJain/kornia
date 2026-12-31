"""Time RandomCutMixV2 for random, empty, small and full cuts. Run once per checkout and round; prints CSV."""
import os, statistics, sys, time, warnings
import torch
import kornia
import kornia.augmentation as K

warnings.simplefilter("ignore")
label, devices = sys.argv[1], sys.argv[2].split(",")
if os.environ.get("THREADS"):
    torch.set_num_threads(int(os.environ["THREADS"]))
print(f"# {label} {kornia.__file__} torch {torch.__version__} threads {torch.get_num_threads()}", file=sys.stderr)
SYNC = {"cpu": lambda: None, "cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}
AREAS = {"empty": 0.0, "1%": 0.01, "2%": 0.02, "5%": 0.05, "10%": 0.10, "15%": 0.15, "full": 1.0}


def fixed_cuts(shape, area, dtype):
    b, _, h, w = shape
    cut_h, cut_w = round(h * area**0.5), round(w * area**0.5)
    gen = torch.Generator().manual_seed(0)
    x0 = (torch.rand(b, generator=gen) * (w - cut_w + 1)).floor()
    y0 = (torch.rand(b, generator=gen) * (h - cut_h + 1)).floor()
    x1, y1 = x0 + cut_w - 1, y0 + cut_h - 1
    corners = [torch.stack(c, -1) for c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    return torch.stack(corners, 1)[None].to(dtype)


for dev in devices:
    for shape in ((128, 3, 32, 32), (8, 3, 224, 224), (32, 3, 224, 224)):
        x = torch.rand(shape, generator=torch.Generator().manual_seed(0)).to(dev)
        y = torch.arange(shape[0], device=dev)
        aug = K.RandomCutMixV2(p=1.0, data_keys=["input", "class"], use_correct_lambda=True)
        cases = {}
        for seed in range(5):  # five draws, so one lucky draw does not stand for "random"
            torch.manual_seed(seed)
            aug(x, y)
            cases[f"random{seed}"] = dict(aug._params)
        for name, area in AREAS.items():
            cases[name] = {**cases["random0"], "crop_src": fixed_cuts(shape, area, cases["random0"]["crop_src"].dtype)}
        for name, params in cases.items():
            times = []
            for i in range(35):
                SYNC[dev]()
                start = time.perf_counter()
                out, _ = aug(x, y, params=params)
                SYNC[dev]()
                times.append(1e3 * (time.perf_counter() - start))
            times = times[5:]
            q = statistics.quantiles(times, n=4)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                aug(x, y, params=params)
            n = {e.key: e.count for e in prof.key_averages()}
            print(",".join(map(str, (label, dev, "x".join(map(str, shape)), name, f"{statistics.median(times):.4f}",
                  f"{q[2] - q[0]:.4f}", n.get("aten::nonzero", 0), n.get("aten::_local_scalar_dense", 0),
                  f"{out.double().sum().item() if dev != 'mps' else out.cpu().double().sum().item():.6f}"))), flush=True)
