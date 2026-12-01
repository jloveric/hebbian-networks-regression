import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageOps

from hebbian_fit.gpu import MojoModel
from hebbian_fit.model import ModelConfig, NumpyModel

ROOT = Path(__file__).resolve().parent
IMAGE = ROOT / "assets/blue-marble-128.png"
OUT = Path("runs")
SINE_SIZES = ((1, 512), (4, 64), (12, 64), (24, 64))
JUMP_X, JUMP_HEIGHT, AMPLITUDE = .25, .5, .5
INK, TEAL = "#293942", "#00767b"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK})


@dataclass
class Dataset:
    x: np.ndarray
    y: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    shape: tuple | None = None


def sine(x):
    return AMPLITUDE * np.sin(2 * np.pi * np.asarray(x, dtype=np.float64))


def target(x):
    return sine(x) + JUMP_HEIGHT * (x > JUMP_X)


def curve_data(count):
    grid = -1 + (np.arange(3 * count) + 0.5) * (2 / (3 * count))
    x = grid.astype(np.float32)[:, None]
    return Dataset(x, target(x).astype(np.float32), np.arange(0, len(grid), 3),
                   np.arange(1, len(grid), 3), np.arange(2, len(grid), 3))


def rgb_data(image=IMAGE, size=128):
    with Image.open(image) as opened:
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
        rgb = ImageOps.fit(rgb, (size, size), method=Image.Resampling.LANCZOS)
        y = np.asarray(rgb, dtype=np.float32).reshape(-1, 3) / np.float32(127.5) - 1
    axis = np.linspace(-1, 1, size, dtype=np.float32)
    x = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    return Dataset(x, y, np.arange(len(x)), np.empty(0, dtype=int), np.empty(0, dtype=int), (size, size))


def training_epochs(model, data, args, indices, epochs, *, start_epoch=0, epoch_offset=0):
    rng = np.random.default_rng(args.seed + 1)
    hold = 0.2 if getattr(args, "schedule", "hold-cosine") == "hold-cosine" else 0.
    for epoch in range(1, epochs + 1):
        order = rng.permutation(indices)
        if epoch <= start_epoch:
            continue
        progress = max(0, (epoch_offset + epoch - 1) / args.epochs - hold) / (1 - hold)
        schedule = (1 + np.cos(np.pi * progress)) / 2
        for start in range(0, len(order), args.batch):
            batch = order[start:start + args.batch]
            model.step(data.x[batch], data.y[batch], args.rate * schedule)
        yield epoch


def predict(model, data, indices):
    return np.concatenate([model.predict_values(data.x[indices[start:start + 256]])
                           for start in range(0, len(indices), 256)])


def squared_error(model, data, indices):
    residual = predict(model, data, indices) - data.y[indices]
    return float(np.square(residual, dtype=np.float64).sum())


def rgb_sse(model, data, indices):
    residual = (predict(model, data, indices) - data.y[indices]) / 2
    return float(np.sum(np.square(residual, dtype=np.float64)))


def curve(model, x):
    return np.concatenate([model.predict_values(x[start:start + 256, None]).ravel()
                           for start in range(0, len(x), 256)]).astype(np.float64)


def layer_readouts(model, coordinates):
    chunks = []
    full = []
    for start in range(0, len(coordinates), 256):
        prediction, traces = model.forward(coordinates[start:start + 256])
        chunks.append([model.pool(activity) for _, activity, _ in traces])
        full.append(prediction)
    return np.concatenate(chunks, axis=1), np.concatenate(full)


def sine_target(ax, left, right):
    x_left = np.linspace(left, JUMP_X, 1001)
    x_right = np.linspace(JUMP_X, right, 1001)
    ax.plot(x_left, sine(x_left), ls=(0, (5, 2)), lw=1.35, color=INK, label="Target")
    ax.plot(x_right, sine(x_right)+JUMP_HEIGHT, ls=(0, (5, 2)), lw=1.35, color=INK)


def marble_layers(model, data, readouts, full):
    accumulated = [readouts[:k].mean(axis=0) for k in range(1, len(readouts) + 1)]
    np.testing.assert_array_equal(model.format_output(accumulated[-1]), full)
    fig = plt.figure(figsize=(7.5, 5.8), layout="constrained")
    groups = (("Layer alone", readouts), ("Accumulated contribution through layer", accumulated))
    for panel, (title, estimates) in zip(fig.subfigures(2, 1), groups):
        panel.suptitle(title, fontsize=11, fontweight="bold")
        for index, (ax, raw) in enumerate(zip(panel.subplots(2, 6).flat, estimates), start=1):
            rgb = (model.format_output(raw).reshape(*data.shape, 3) + 1) / 2
            ax.imshow(rgb, interpolation="none")
            ax.set_axis_off()
            ax.set_title(f"Layer {index}", fontsize=9, pad=2)
    fig.savefig(OUT / "image" / "earth-layers.pdf")
    plt.close(fig)
    return accumulated


def plot_curve(fits):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.05), width_ratios=(1.12, 1),
                             layout="constrained")
    for ax, (left, right), title in zip(axes, ((-1, 1), (.15, .35)), ("Curve fit", "Zoom of discontinuity")):
        x = np.linspace(left, right, 8001, dtype=np.float32)
        for model, label, color, style in fits:
            ax.plot(x, curve(model, x), lw=1.55, color=color, ls=style, label=label)
        sine_target(ax, left, right)
        ax.set(xlabel="Input  $x$", xlim=(left, right))
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.grid(axis="y", color="#dae1e3", lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Output")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend([handles[-1], *handles[:-1]], [labels[-1], *labels[:-1]],
               loc="outside lower center", frameon=False, ncol=5, fontsize=9)
    axes[1].set_xticks([.20, .25, .30])
    axes[1].plot([.25], [.5], "o", color=INK, ms=4)
    axes[1].plot([.25], [1.], "o", mec=INK, mfc="white", ms=4)
    left, right = axes[1].get_xlim()
    bottom, top = axes[1].get_ylim()
    axes[0].add_patch(Rectangle((left, bottom), right - left, top - bottom,
                                fill=False, edgecolor=INK, linewidth=0.9))
    fig.savefig(OUT / "sine" / "sine.pdf")
    fig.savefig(OUT / "sine" / "sine.png", dpi=180)
    plt.close(fig)


def plot_image(model, data):
    readouts, predicted = layer_readouts(model, data.x)
    accumulated = marble_layers(model, data, readouts, predicted)
    error = np.sum(np.square((predicted - data.y) / 2, dtype=np.float64))
    print(f"RGB squared error, summed over {len(data.x):,} pixels: {error:.6f}")
    for label, values in (("Individual", readouts), ("Accumulated", accumulated)):
        errors = [float(np.square((model.format_output(raw) - data.y) / 2, dtype=np.float64).sum())
                  for raw in values]
        print(label, "layer errors", ", ".join(f"{score:.6f}" for score in errors))
    images = [(arr.reshape(128, 128, 3) + 1) / 2 for arr in (data.y, predicted)]
    fig, axes = plt.subplots(1, 4, figsize=(7.5, 1.96), layout="constrained")
    titles = ("Photograph", "Network", "Photograph detail", "Network detail")
    for i, (ax, title) in enumerate(zip(axes, titles)):
        pixels = images[i % 2]
        ax.imshow(pixels if i < 2 else pixels[42:86, 43:87], interpolation="nearest")
        if i < 2:
            ax.add_patch(Rectangle((42.5, 41.5), 44, 44, ec="white", fc="none", lw=.9))
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
    fig.savefig(OUT / "image" / "earth.pdf")
    plt.close(fig)


def record(name):
    return json.loads((ROOT / "records" / f"{name}.json").read_text())


def fit(settings, seed, data, *, stop=None):
    (rule, rate, batch, epochs, decay), = settings["phases"]
    config = replace(ModelConfig(**settings["config"]), hidden_rule=rule, layer_rate_decay=decay)
    if settings["backend"] == "mojo":
        model = MojoModel(config, seed, capacity=max(256, batch))
    else:
        model = NumpyModel(config, seed)
    args = argparse.Namespace(seed=seed, rate=rate, batch=batch, epochs=epochs, schedule=settings["schedule"])
    score, indices = (squared_error, data.validation) if len(data.validation) else (rgb_sse, data.train)
    best_error, best_epoch, best_state = score(model, data, indices), 0, model.state()
    history = []
    for epoch in training_epochs(model, data, args, data.train, stop or epochs):
        if epoch % 5:
            continue
        error = score(model, data, indices)
        if not np.isfinite(error):
            raise ValueError(f"Nonfinite error at epoch {epoch}")
        history.append({"epoch": epoch, "sse": error})
        if error < best_error:
            best_error, best_epoch, best_state = error, epoch, model.state()
        if epoch % 50 == 0:
            print(f'{settings["label"]}, seed {seed}, epoch {epoch}: {error:.6f}', flush=True)
    selected = NumpyModel(config, seed)
    selected.load(best_state)
    return selected, dict(seed=seed, selected_epoch=best_epoch, selected_sse=best_error, history=history)


def write_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def run_sine():
    fits = []
    styles = (("#b76e3d", ":"), ("#77518c", "-."), ("#477299", "--"), (TEAL, "-"))
    table = []
    for (depth, width), (color, style) in zip(SINE_SIZES, styles, strict=True):
        size = f"{depth}x{width}"
        reference = record(f"sine-{size}")
        settings = reference["settings"]
        data = curve_data(settings["samples"])
        results = []
        for run in reference["runs"]:
            seed = run["seed"]
            model, row = fit(settings, seed, data)
            residual = curve(model, data.x[data.test, 0]) - data.y[data.test, 0]
            row["test_rmse"] = float(np.sqrt(np.mean(np.square(residual, dtype=np.float64))))
            write_result(OUT / "sine" / size / f"seed-{seed}.json", row)
            results.append((row["test_rmse"], model))
        results.sort(key=lambda result: result[0])
        median, model = results[len(results) // 2]
        table.append(dict(size=size, parameters=sum(w.size for w in model.weights), median=median,
                          minimum=results[0][0], maximum=results[-1][0]))
        print(f"{size}: median {median:.5f}, range {results[0][0]:.5f}–{results[-1][0]:.5f}", flush=True)
        fits.append((model, f"{depth} × {width}", color, style))
    write_result(OUT / "sine" / "table.json", table)
    plot_curve(fits)


def run_image():
    reference = record("image")
    data = rgb_data()
    model, row = fit(reference["settings"], reference["seed"], data)
    write_result(OUT / "image" / "results.json", row)
    plot_image(model, data)


def run_image_steps():
    data = rgb_data()
    for reference in record("image-steps")["runs"]:
        settings = reference["settings"]
        _, row = fit(settings, reference["seed"], data, stop=100)
        print(f'{settings["label"]}, epoch 100: {row["history"][-1]["sse"]:.2f}')
        write_result(OUT / "image-steps" / (settings["label"] + ".json"), row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce the coordinate regression runs.")
    parser.add_argument("task", choices=("sine", "image", "image-steps"))
    task = parser.parse_args().task
    {"sine": run_sine, "image": run_image, "image-steps": run_image_steps}[task]()
