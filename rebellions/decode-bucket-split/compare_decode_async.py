"""RBLN AsyncRuntime helpers for the Qwen3 decode benchmark."""

import rebel
import torch


class RuntimeAdapter:
    """Keep Optimum preprocessing, returning a task only for deferred decode."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.deferred = False
        self.events = None
        self.name = ""

    def __call__(self, *args, out=None, **kwargs):
        # Independent input storage must survive until task completion. In
        # particular Optimum can mutate shared attention-mask buffers on submit.
        args = tuple(x.clone() for x in args)
        kwargs = {key: value.clone() for key, value in kwargs.items()}
        task = self.runtime.run(*args, **kwargs)
        if self.events is not None:
            self.events.append(f"submit:{self.name}")
        if self.deferred:
            if out is not None:
                raise ValueError("Deferred decode requires task-owned output buffers")
            return task
        result = task.wait()
        if self.events is not None:
            self.events.append(f"wait:{self.name}")
        # Prefill uses caller-owned slices and may ignore the return value.
        if out is not None:
            destinations = out if isinstance(out, (list, tuple)) else [out]
            sources = result if isinstance(result, (list, tuple)) else [result]
            for destination, source in zip(destinations, sources, strict=True):
                destination.copy_(source)
        return result


def create_async_runtimes(cls, compiled_models, rbln_config):
    adapters = []
    for compiled, name in zip(
        compiled_models, rbln_config.expected_compiled_model_names, strict=True
    ):
        adapter = RuntimeAdapter(
            rebel.AsyncRuntime(
                compiled,
                tensor_type="pt",
                device=rbln_config.device_map[name],
                parallel=1,
                timeout=60,
            )
        )
        adapter.name = name
        adapters.append(adapter)
    return adapters


def async_forward(wrapper, inputs, events=None, *, plan):
    pending = []
    offset = 0
    try:
        for size in plan:
            end = offset + size
            chunk = wrapper.preprocess_for_decoder(
                False,
                inputs.block_tables[offset:end],
                inputs.input_tokens[offset:end],
                inputs.input_positions[offset:end],
                dummy_block=0,
            )
            assert chunk.pop("padded_batch_size") == size
            decoder = wrapper.model.decoders[size]
            pending.append((size, decoder(**chunk).logits))
            offset = end
    finally:
        # Drain outstanding work even if the second submission fails.
        outputs = []
        for size, task in pending:
            outputs.append(task.wait().clone())
            if events is not None:
                events.append(f"wait:decoder_batch_{size}")
    return torch.cat(outputs, dim=0)
