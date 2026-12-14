from __future__ import annotations

import argparse
import gc
import json
import platform
from pathlib import Path

from common import MODEL_CONFIGS, generate, load_pipeline, model_keys


def _generator(torch, device: str, seed: int):
    return torch.Generator(device=device).manual_seed(seed)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare real Diffusers latent output with attention capture disabled and enabled."
    )
    parser.add_argument("--model", default="all", help="Model key, comma-list, or 'all'.")
    parser.add_argument("--model-cpu-offload", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--num-frames", type=int, default=9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("generation-parity.json"))
    args = parser.parse_args()

    import diffusers
    import torch

    from attention_map_diffusers import AttentionCapture

    from diffusers.models.attention_dispatch import _AttentionBackendRegistry
    backend, _ = _AttentionBackendRegistry.get_active_backend()
    report = {"status": "pass", "models": {}, "python": platform.python_version(),
              "torch": torch.__version__, "diffusers": diffusers.__version__, "backend": str(backend)}
    for key in model_keys(args.model):
        config = MODEL_CONFIGS[key]
        pipe = baseline = captured = capture = None
        try:
            pipe = load_pipeline(config, args.device, cpu_offload=args.model_cpu_offload)

            call_kwargs = dict(config.extra_call_kwargs)
            call_kwargs.update(
                num_inference_steps=args.steps or {"wan2.2-t2v-a14b": 4, "qwen-image-2.1": 2,
                                                   "minimax-h3-image": 6, "flux3-klein": 4}.get(key, 1),
                height=args.height,
                width=args.width,
                output_type="latent",
            )
            if config.guidance_scale is not None:
                call_kwargs["guidance_scale"] = config.guidance_scale

            prompt = config.prompt
            if config.modality == "video":
                call_kwargs["num_frames"] = args.num_frames

            baseline_output, baseline_caption = generate(
                pipe, config, prompt, generator=_generator(torch, args.device, args.seed), **call_kwargs
            )
            baseline = torch.as_tensor(
                baseline_output.frames if config.modality == "video" else baseline_output.images
            ).detach().float()

            with AttentionCapture(
                pipe,
                relations=config.relations,
                timesteps="all",
                mode="exact",
                heads="mean",
                offload="cpu",
                query_indices=[0],
                key_indices=[0],
            ) as capture:
                captured_output, caption = generate(
                    pipe, config, prompt, generator=_generator(torch, args.device, args.seed), **call_kwargs
                )
                captured = torch.as_tensor(
                    captured_output.frames if config.modality == "video" else captured_output.images
                ).detach().float()

            difference = (baseline - captured).abs()
            max_abs = float(difference.max())
            mean_abs = float(difference.mean())
            finite = bool(torch.isfinite(baseline).all() and torch.isfinite(captured).all())
            observed = {record.layer_id for record in capture.records}
            expected = {layer for layer in capture.coverage["captured_layers"] if ".mode_blocks.image_cond." not in layer}
            missing = sorted(expected - observed)
            passed = bool(observed) and not missing and baseline_caption == caption and finite and torch.equal(baseline, captured)
            report["models"][key] = {
                "status": "pass" if passed else "fail",
                "shape": list(baseline.shape),
                "dtype": str(baseline.dtype),
                "finite": finite,
                "max_abs_difference": max_abs,
                "mean_abs_difference": mean_abs,
                "missing_layers": missing,
                "observed": sorted({(r.layer_id, r.relation, r.timestep) for r in capture.records}),
                "captured_records": len(capture.records),
            }
            if not passed:
                report["status"] = "fail"
            print(f"[{report['models'][key]['status'].upper()}] {key}: max_abs={max_abs:.8g}")
        except Exception as exc:
            report["status"] = "fail"
            report["models"][key] = {
                "status": "fail",
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"[FAIL] {key}: {type(exc).__name__}: {exc}")
        finally:
            del pipe, baseline, captured, capture
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"report: {args.output}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
