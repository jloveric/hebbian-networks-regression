"""Bindings for the Mojo GPU model. NumPy owns initialization and checkpoints."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from .model import GATES, NUMPY_ONLY_RULES, RUNNING_CANCELLATION, NumpyModel, validate_checkpoint


def load_extension():
    name = "_hebbian_gpu"
    if name in sys.modules:
        return sys.modules[name]
    source = Path(__file__).with_name(name + ".mojo")
    directory = Path(".cache") / "hebbian-fit"
    directory.mkdir(parents=True, exist_ok=True)
    target = os.environ.get("HEBBIAN_GPU_TARGET", "sm_120")
    if not target.replace("_", "").isalnum():
        raise ValueError("Invalid HEBBIAN_GPU_TARGET")
    binary = directory / f"{name}-{target}.so"
    if not binary.exists() or binary.stat().st_mtime < max(p.stat().st_mtime for p in source.parent.glob("*.mojo")):
        compiler = os.environ.get("MOJO_BIN") or shutil.which("mojo")
        if compiler is None:
            raise RuntimeError("Install the GPU extra or set MOJO_BIN to a Mojo compiler")
        temporary = binary.with_suffix(f".{os.getpid()}.so")
        try:
            subprocess.run([compiler, "build", "--emit", "shared-lib", "--target-accelerator",
                            target, "-I", str(source.parent), str(source), "-o", str(temporary)], check=True)
            temporary.replace(binary)
        finally:
            temporary.unlink(missing_ok=True)
    spec = importlib.util.spec_from_file_location(name, binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


class MojoModel:
    def __init__(self, config, seed, capacity=256, encoder=False):
        if config.normalize_hidden_inputs:
            raise ValueError("Interlayer normalization requires the NumPy backend")
        if config.skip_input_to_hidden:
            raise ValueError("Direct input connections to every layer require the NumPy backend")
        if config.hidden_rule in NUMPY_ONLY_RULES:
            raise ValueError(f"{config.hidden_rule} requires the NumPy backend")
        self.config = config
        self.capacity = capacity
        self.adaptive_agreement = config.hidden_rule == "lion-adaptive-agreement"
        cancellation_power, cancellation_scale, cancellation_threshold, smoothing = RUNNING_CANCELLATION.get(
            config.hidden_rule, (0., 1., 0., 0.)
        )
        if encoder and cancellation_power:
            raise ValueError("Running coactivity cancellation uses the standard training path")
        self.step_history = (
            ("absolute_coactivity",) * bool(cancellation_power)
            + ("agreement",) * bool(self.adaptive_agreement or smoothing)
        )
        self.network = load_extension().Network(
            config.inputs, config.outputs, config.width, config.depth, config.keep_per_pool,
            config.readout in ("sum", "signed-activity"), capacity, config.competition_groups,
            GATES.index(config.gate), config.gate_widths, config.readout_divisor, config.heads,
            config.unit_norm_updates, config.sine_omega or 0.0, config.basis_size,
            config.uses_history, config.hidden_rule == "activity-sign", config.output_bound or 0.0,
            (config.output_levels - 1) / 2 if config.output_levels else 0.0,
            config.edge_transitions or (0.,) * config.depth,
            config.clip_output, config.rate_multipliers, config.readout == "class-energy", encoder,
            config.hidden_rule == "lion-explicit", self.adaptive_agreement, config.classes_per_output,
            cancellation_power, cancellation_scale, cancellation_threshold, smoothing,
            config.teaching_tolerance, config.teaching_tolerance_measure == "target",
        )
        initial = NumpyModel(config, seed).state()
        self.shapes = [initial[f"weight_{i}"].shape for i in range(config.depth)]
        self.offsets = np.cumsum([0] + [int(np.prod(shape)) for shape in self.shapes])
        self.load(initial)

    def predict(self, x):
        x = batch_array(x, self.config.inputs)
        y = np.empty((len(x), self.config.outputs), np.float32)
        masks = [np.empty((len(x), self.config.units), np.float32)
                 for _ in range(self.config.depth)]
        self.network.infer(x, y, masks)
        return y, [mask.astype(bool) for mask in masks]

    def predict_values(self, x):
        x = batch_array(x, self.config.inputs)
        y = np.empty((len(x), self.config.outputs), np.float32)
        self.network.infer(x, y, [])
        return y

    def step(self, x, y, rate, *, return_signs=False):
        x = batch_array(x, self.config.inputs)
        y = batch_array(y, self.config.outputs, len(x))
        signs = np.empty_like(y) if return_signs else None
        self.network.train(x, y, float(rate), signs if return_signs else [])
        return signs

    def state(self):
        weights = np.empty(self.offsets[-1], np.float32)
        history = np.empty_like(weights) if self.config.uses_history else None
        gains = np.empty((len(self.step_history), self.config.depth, self.config.units),
                         np.float32) if self.step_history else None
        self.network.save(weights, history, gains)
        state = {}
        for i, shape in enumerate(self.shapes):
            part = slice(self.offsets[i], self.offsets[i + 1])
            state[f"weight_{i}"] = weights[part].reshape(shape)
            if history is not None:
                state[f"history_{i}"] = history[part].reshape(shape)
            for slot, name in enumerate(self.step_history):
                state[f"{name}_{i}"] = gains[slot, i]
        return state

    def load(self, state):
        validate_checkpoint(state, self.config)

        def pack(name):
            return np.concatenate([state_array(state[f"{name}_{i}"], shape).ravel()
                                   for i, shape in enumerate(self.shapes)], dtype=np.float32)

        weights = pack("weight")
        history = pack("history") if self.config.uses_history else None
        gains = (np.stack([state_array(state[f"{name}_{i}"], (self.config.units,))
                           for name in self.step_history for i in range(self.config.depth)])
                 if self.step_history else None)
        self.network.load(weights, history, gains)


def batch_array(array, columns, rows=None):
    result = np.ascontiguousarray(array, np.float32)
    if result.ndim != 2 or result.shape[1] != columns or (rows is not None and len(result) != rows):
        raise ValueError("Incorrect batch shape")
    return result


def state_array(array, shape):
    result = np.ascontiguousarray(array, np.float32)
    if result.shape != shape:
        raise ValueError(f"Checkpoint array must have shape {shape}")
    return result
