import argparse
import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from hebbian_fit.autoencoder import (
    Autoencoder, Generator, SIZE, export_generator, rgb_bytes,
)

VALIDATION = 512
IMAGES_PER_BATCH = 32
SEED = 7


def manifest(archive, partitions=None):
    if partitions is None:
        name = next((name for name in archive.namelist()
                     if Path(name).name in ("list_eval_partition.txt", "list_eval_partition.csv")), None)
        if name is None:
            raise ValueError("Supply CelebA's partition list with --partitions")
        contents = archive.read(name).decode("utf-8-sig")
    else:
        name = partitions.name
        contents = partitions.read_text(encoding="utf-8-sig")
    rows = contents.splitlines()
    if name.endswith(".csv"):
        rows = list(csv.reader(rows))[1:]
    else:
        rows = [row.split() for row in rows if row.strip()]
    splits = [[], [], []]
    for name, split in rows:
        splits[int(split)].append(name)
    counts = tuple(map(len, splits))
    if counts != (162770, 19867, 19962):
        raise ValueError(f"Expected the official CelebA partition sizes, got {counts}")
    return [np.array(sorted(split)) for split in splits]


def subset(names, count, seed):
    return np.sort(np.random.default_rng(seed).choice(names, count, replace=False))


def load_images(archive, names, path):
    if path.exists():
        cached = np.load(path, mmap_mode="r")
        if cached.shape == (len(names), SIZE * SIZE, 3) and cached.dtype == np.uint8:
            return cached
        raise ValueError(f"Mismatched image cache at {path}")
    members = {Path(name).name: name for name in archive.namelist() if name.lower().endswith(".jpg")}
    temporary = path.with_suffix(".tmp.npy")
    images = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8,
                                      shape=(len(names), SIZE * SIZE, 3))
    for i, name in enumerate(names):
        with Image.open(io.BytesIO(archive.read(members[name]))) as source:
            image = source.convert("RGB")
            w, h = image.size
            side = min(w, h)
            left, top = (w - side) // 2, (h - side) // 2
            pixels = image.crop((left, top, left + side, top + side)).resize(
                (SIZE, SIZE), Image.Resampling.LANCZOS)
            images[i] = np.asarray(pixels).reshape(-1, 3)
    images.flush()
    del images
    temporary.replace(path)
    return np.load(path, mmap_mode="r")


def scale(images):
    return images.astype(np.float32) / np.float32(127.5) - 1


def encode(model, images):
    return np.concatenate([
        model.encode(scale(images[i:i + IMAGES_PER_BATCH]).reshape(-1, SIZE * SIZE * 3))
        for i in range(0, len(images), IMAGES_PER_BATCH)
    ])


def rgb_sse(left, right):
    return float(np.sum(np.square((left - right) * .5), dtype=np.float64))


def evaluate(model, images, mean_image, shuffle=True, codes=None):
    if codes is None:
        codes = encode(model, images)
    sums = dict(reconstruction_sse=0., shuffled_sse=0., mean_sse=0.)
    batch = model.images_per_batch if model.decoder_kind == "vector" else 8
    for i in range(0, len(images), batch):
        part = slice(i, i + batch)
        target = scale(images[part])
        predicted = model.decode(codes[part])
        sums["reconstruction_sse"] += rgb_sse(predicted, target)
        if shuffle:
            keys = (np.arange(i, i + len(target)) + len(images) // 2) % len(images)
            sums["shuffled_sse"] += rgb_sse(model.decode(codes[keys]), target)
        sums["mean_sse"] += rgb_sse(mean_image, target)
    if not shuffle:
        sums.pop("shuffled_sse")
    return sums


def save_checkpoint(path, model, metadata):
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, metadata=json.dumps(metadata), **model.state())
    temporary.replace(path)


def load_checkpoint(path, model):
    with np.load(path, allow_pickle=False) as state:
        model.load({key: state[key] for key in state.files if key != "metadata"})
        return json.loads(state["metadata"].item())


def build_model(config, input_center):
    args = argparse.Namespace(**config)
    vote_step_power = getattr(args, "vote_step_power", 0.)
    vote_step_normalization = getattr(args, "vote_step_normalization", 0.)
    complete_decoder_feedback = getattr(args, "complete_decoder_feedback", False)
    vector_hidden_widths = list(getattr(args, "vector_hidden_widths", ()))
    single_hidden_pool = getattr(args, "single_hidden_pool", False)
    decoder_hidden_gate_width = getattr(args, "decoder_hidden_gate_width", .5)
    decoder_hidden_top_k = list(getattr(args, "decoder_hidden_top_k", ()))
    fixed_encoder_feedback = getattr(args, "fixed_encoder_feedback", False)
    teaching_tolerance = getattr(args, "teaching_tolerance", 0.)
    teaching_tolerance_measure = getattr(args, "teaching_tolerance_measure", "range")
    model = Autoencoder(args.seed, backend="mojo", rule=args.rule, depth=args.depth,
                        gate_widths=(args.gate_width,) * args.depth if args.gate_width else None,
                        coordinate_scale=args.coordinate_scale, decoder_rate_decay=args.decoder_rate_decay,
                        encoder_gate_widths=args.encoder_gate_widths, decoder_class_width=args.decoder_class_width,
                        images_per_batch=args.images_per_batch,
                        queries_per_batch=max(1024, args.images_per_batch * args.pixels_per_image),
                        input_center=input_center, decoder_kind=args.decoder,
                        decoder_init_scale=args.decoder_init_scale,
                        projected_latent_votes=args.projected_latent_votes,
                        bottleneck_pool_size=args.bottleneck_pool_size,
                        projected_encoder_votes=args.projected_encoder_votes,
                        center_each_input=args.center_each_input, vector_hidden_width=args.vector_hidden_width,
                        vector_hidden_depth=args.vector_hidden_depth,
                        normalize_each_input=args.normalize_each_input, paired_decoder_init=args.paired_decoder_init,
                        encoder_votes_per_pair=args.encoder_votes_per_pair,
                        encoder_width=args.encoder_width, latent_width=args.latent_width,
                        vector_output_class_width=args.vector_output_class_width,
                        vector_decoder_skip=args.vector_decoder_skip, projected_decoder_votes=args.projected_decoder_votes,
                        vector_gate_width=args.vector_gate_width, zero_init_bias=args.zero_init_bias,
                        encoder_top_k=args.encoder_top_k, vector_top_k=args.vector_top_k,
                        encoder_hidden_widths=args.encoder_hidden_widths, single_output_neuron=args.single_output_neuron,
                        independent_hidden_votes=args.independent_hidden_votes, vote_step_power=vote_step_power,
                        vote_step_normalization=vote_step_normalization,
                        complete_decoder_feedback=complete_decoder_feedback, vector_hidden_widths=vector_hidden_widths,
                        single_hidden_pool=single_hidden_pool, decoder_hidden_gate_width=decoder_hidden_gate_width,
                        decoder_hidden_top_k=decoder_hidden_top_k, fixed_encoder_feedback=fixed_encoder_feedback,
                        teaching_tolerance=teaching_tolerance,
                        teaching_tolerance_measure=teaching_tolerance_measure)
    return model


def train(train_images, validation, path, config):
    path.mkdir(parents=True, exist_ok=True)
    mean_image = (train_images.mean(axis=0) / 127.5 - 1).astype(np.float32)
    model = build_model(config, mean_image.ravel())
    args = argparse.Namespace(**config)
    rng = np.random.default_rng(args.seed)
    latest, best = path / "latest.npz", path / "selected.npz"
    start_step, resume_order = 0, None
    if latest.exists():
        progress = load_checkpoint(latest, model)
        if progress["config"] != config:
            raise ValueError("Checkpoint settings differ. Use a new output directory.")
        rng.bit_generator.state = progress["rng"]
        curve = progress["curve"]
        selected = progress["best"]
        start = progress["epoch"]
        start_step = progress.get("step", 0)
        resume_order = progress.get("order")
    else:
        curve = [dict(epoch=0, **evaluate(model, validation, mean_image))]
        start, selected = 0, curve[0]
        save_checkpoint(best, model, selected)
        print(curve[0], flush=True)
    images_per_batch = args.images_per_batch
    steps_per_epoch = (len(train_images) + images_per_batch - 1) // images_per_batch
    total_steps = steps_per_epoch * args.epochs
    checks = min(args.checks_per_epoch, steps_per_epoch)
    check_steps = {(steps_per_epoch * check + checks - 1) // checks for check in range(1, checks + 1)}
    for epoch in range(start, args.epochs):
        first_step = start_step if epoch == start else 0
        order = np.asarray(resume_order, dtype=np.intp) if first_step else rng.permutation(len(train_images))
        for step in range(first_step, steps_per_epoch):
            first = step * images_per_batch
            images = scale(train_images[order[first:first + images_per_batch]])
            phase = (epoch * steps_per_epoch + step) / max(1, total_steps - 1)
            rate = args.lr * .5 * (1 + np.cos(np.pi * max(0, (phase - .2) / .8)))
            model.step(images.reshape(len(images), -1), None, images, rate, args.encoder_rate)
            completed = step + 1
            end_of_epoch = completed == steps_per_epoch
            if end_of_epoch:
                print(f"Epoch {epoch + 1}/{args.epochs} complete", flush=True)
            if completed not in check_steps:
                continue
            position = epoch + 1 if end_of_epoch else epoch + completed / steps_per_epoch
            row = dict(epoch=position, **evaluate(model, validation, mean_image))
            curve.append(row)
            print(row, flush=True)
            if row["reconstruction_sse"] < selected["reconstruction_sse"]:
                selected = row
                save_checkpoint(best, model, selected)
            progress = dict(config=config, rng=rng.bit_generator.state, curve=curve, best=selected,
                            epoch=epoch + 1 if end_of_epoch else epoch)
            if not end_of_epoch:
                progress.update(step=completed, order=order.tolist())
            save_checkpoint(latest, model, progress)
    load_checkpoint(best, model)
    return model, dict(config=config, curve=curve, selected=selected), mean_image


def figure(images, output):
    Image.fromarray(np.concatenate([np.concatenate(row, axis=1)
                                    for row in np.split(images, 6)], axis=0)).save(output)


def fit_components(codes, components, local_scale, local_rank=None):
    # Group codes in their eight leading standardized directions. Statistics
    # within each group retain all code dimensions for sampling.
    values, axes = np.linalg.eigh(np.cov(codes, rowvar=False))
    embedded = (codes - codes.mean(axis=0)) @ axes[:, -8:][:, ::-1]
    embedded /= np.sqrt(np.maximum(values[-8:][::-1], 1e-8))
    rng = np.random.default_rng(0)
    centers = embedded[rng.choice(len(codes), components, replace=False)]
    membership = None
    for _ in range(30):
        distances = (centers**2).sum(axis=1) - 2 * embedded @ centers.T
        assigned = distances.argmin(axis=1)
        if np.array_equal(membership, assigned):
            break
        membership = assigned
        for i in range(components):
            members = embedded[membership == i]
            if len(members):
                centers[i] = members.mean(axis=0)

    weights, means, roots = [], [], []
    for i in range(components):
        members = codes[membership == i]
        if len(members) < codes.shape[1]:
            continue
        values, axes = np.linalg.eigh(np.cov(members, rowvar=False))
        if local_rank is not None:
            values, axes = values[-local_rank:], axes[:, -local_rank:]
        weights.append(len(members))
        means.append(members.mean(axis=0, dtype=np.float64))
        roots.append(local_scale * axes * np.sqrt(np.maximum(values, 0)))
    if not weights:
        raise ValueError("Each retained group needs at least one observation per code dimension")
    counts = np.asarray(weights, dtype=np.float64)
    return dict(mixture_weights=counts / counts.sum(), mixture_means=np.stack(means),
                mixture_roots=np.stack(roots))


def generate_images(model, training, path):
    codes = encode(model, training).astype(np.float64)
    mixture = fit_components(codes, components=16, local_scale=.85, local_rank=64)
    sampler = path / "sampler.npz"
    export_generator(sampler, model.decoder, codes, model.coordinate_scale,
                     model.decoder_hidden, skip=model.decoder_skip, mixture=mixture)
    generator = Generator(sampler)
    figure(np.stack([generator.generate(seed) for seed in range(36)]), path / "generated.png")


def main():
    parser = argparse.ArgumentParser(description="Reproduce the CelebA autoencoder runs.")
    parser.add_argument("run", choices=("control", "tolerance", "narrow-votes", "narrow-fixed"))
    parser.add_argument("archive", type=Path, help="ZIP containing the aligned CelebA JPEG images")
    parser.add_argument("--partitions", type=Path, help="Official partition list if it is outside the ZIP")
    args = parser.parse_args()
    reference = Path(__file__).resolve().parent / "records" / f"celeba-{args.run}.json"
    config = json.loads(reference.read_text())["config"]
    root = Path("runs/celeba")
    cache = root / "data"
    cache.mkdir(parents=True, exist_ok=True)
    path = root / args.run
    with zipfile.ZipFile(args.archive) as archive:
        train_names, val_names, test_names = manifest(archive, args.partitions)
        validation = load_images(archive, subset(val_names, VALIDATION, SEED), cache / "validation.npy")
        training = load_images(archive, train_names, cache / "full-train.npy")
        test = load_images(archive, test_names, cache / "test.npy")
    model, stats, mean_image = train(training, validation, path, config)
    test_scores = evaluate(model, test, mean_image, shuffle=False)
    stats["test"] = dict(images=len(test), **test_scores)
    stats["validation_sse_per_image"] = stats["selected"]["reconstruction_sse"] / len(validation)
    stats["test_sse_per_image"] = test_scores["reconstruction_sse"] / len(test)
    stats["mean_image_test_sse_per_image"] = test_scores["mean_sse"] / len(test)
    (path / "results.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(f'Validation {stats["validation_sse_per_image"]:.2f}, test {stats["test_sse_per_image"]:.2f}, '
          f'mean training image on test {stats["mean_image_test_sse_per_image"]:.2f}', flush=True)
    if args.run == "tolerance":
        original = test[0].reshape(SIZE, SIZE, 3)
        prediction = rgb_bytes(model.decode(encode(model, test[:1]))).reshape(original.shape)
        Image.fromarray(np.concatenate((original, prediction), axis=1)).save(path / "reconstruction.png")
        generate_images(model, training, path)


if __name__ == "__main__":
    main()
