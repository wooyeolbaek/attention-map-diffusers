"""Capture the tensors actually consumed by a Diffusers dispatch-based processor."""
from __future__ import annotations

from functools import wraps
from types import FunctionType

from ..capture.context import CaptureRuntimeContext, current_context, pushed_context
from ..capture.records import ModalityRange, infer_2d_grid, make_layout


def observe_processor(original_processor, collector, layer_id):
    # Bind the dispatch observer to a private copy of the function's namespace.
    # Other pipelines and threads continue calling the original dispatch function.
    call = type(original_processor).__call__
    dispatch = call.__globals__["dispatch_attention_fn"]
    kind = type(original_processor).__name__

    def observe(query, key, value, **kwargs):
        ctx = current_context()
        if collector.enabled_for(layer_id, timestep=ctx.timestep):
            _record(collector, layer_id, kind, ctx, query, key, kwargs.get("attn_mask"))
        return dispatch(query, key, value, **kwargs)

    local_call = FunctionType(call.__code__, dict(call.__globals__, dispatch_attention_fn=observe),
                              call.__name__, call.__defaults__, call.__closure__)
    local_call.__kwdefaults__ = call.__kwdefaults__

    class ObservedProcessor:
        @wraps(call)
        def __call__(self, attn, hidden_states, *args, **kwargs):
            if kind in {"FluxAttnProcessor", "QwenDoubleStreamAttnProcessor2_0"}:
                encoder = kwargs.get("encoder_hidden_states", args[0] if args else None)
                if encoder is not None:
                    with pushed_context(CaptureRuntimeContext(text_tokens=encoder.shape[1],
                                                              image_tokens=hidden_states.shape[1])):
                        return local_call(original_processor, attn, hidden_states, *args, **kwargs)
            return local_call(original_processor, attn, hidden_states, *args, **kwargs)

    return ObservedProcessor()


def _record(collector, layer, kind, ctx, query, key, mask):
    nq, nk = query.shape[1], key.shape[1]
    text = ModalityRange("text", 0, ctx.text_tokens or 0)
    image = ModalityRange("image", text.end, nk, ctx.image_grid or infer_2d_grid(nk - text.end))

    def capture(q, k, queries, keys, **extra):
        collector.capture_qk(layer_id=layer, query=q.transpose(1, 2), key=k.transpose(1, 2),
                             attention_type="joint", layout=make_layout(queries, keys),
                             attention_mask=mask, timestep=ctx.timestep,
                             metadata={**ctx.metadata, **extra})

    if ".txt_mode_blocks." in layer or ".token_refiner." in layer:
        text = ModalityRange("text", 0, nk)
        capture(query, key, [text], [text])
    elif ".mode_blocks.image." in layer:
        image = ModalityRange("image", 0, nk, ctx.image_grid)
        capture(query, key, [image], [image])
    elif kind == "MiniMaxH3ImageAttnProcessor":
        # Canonicalize the capture copy only. Normalize against every key,
        # including keys belonging to a different reference image.
        order, parts = ctx.packed_images
        if mask is not None:
            mask = mask.index_select(-1, order)
            if mask.shape[-2] != 1:
                mask = mask.index_select(-2, order)
        query = query.index_select(1, order)
        key = key.index_select(1, order)
        for qid, qr in parts:
            for kid, kr in parts:
                capture(query, key, [qr], [kr], query_asset=qid, key_asset=kid,
                        partial_image_keys=len(parts) > 2)
    elif kind == "QwenImage21AttnProcessor":
        # T2I prefill dispatches the causal text prefix, then target queries.
        # Decode dispatches only the latter, with the real cached prefix in K.
        if nk == text.end:
            capture(query, key, [text], [text])
        elif nq == nk - text.end:
            capture(query, key, [ModalityRange("image", 0, nq, image.grid)], [text, image])
        else:
            raise ValueError("Unexpected Qwen-Image 2.1 T2I segment or cache length")
    else:
        if ctx.image_tokens is None or text.end + ctx.image_tokens != nk:
            raise ValueError(f"Missing or inconsistent text/image boundary at {layer}")
        capture(query, key, [text, image], [text, image])
