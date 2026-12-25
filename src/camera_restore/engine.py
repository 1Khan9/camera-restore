"""Hardware-agnostic PiSA-SR restoration with the edge-coherent Clarity pass."""

from __future__ import annotations

import gc
import io
import os
import time
from collections.abc import Callable
from pathlib import Path

from PIL import Image, ImageOps

from . import hardware, paths

try:  # HEIC support on phones and Macs
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # optional at import time; installer always provides it
    pillow_heif = None  # type: ignore[assignment]

MAX_PIXELS = 50_000_000
MIN_SIDE = 16
MIN_WORK_SIDE = 512
LOCK_LEVELS = 5
CHROMA_DETAIL = 0.30
SMALL_FACE_PX = 140
MIN_FACE_PX = 16
SMALL_FACE_KEEP = 0.65
FACE_SCORE = 0.75
JPEG_QUALITY = 95
PNG_COMPRESS_LEVEL = 3
MAX_COPIES = 99
OOM_TILES = (768, 512, 384, 256, 192, 128)

ProgressFn = Callable[[int, str], None]


class RestoreError(RuntimeError):
    """A user-facing restore failure."""


def target_size(w: int, h: int) -> tuple[int, int]:
    """Small photos gain pixels; larger ones keep their size."""
    long_edge = max(w, h)
    if long_edge <= 640:
        scale = 4.0
    elif long_edge <= 1280:
        scale = min(4.0, max(2.0, 2048 / long_edge))
    elif long_edge <= 2048:
        scale = max(1.0, min(1.5, 2560 / long_edge))
    else:
        scale = 1.0
    return max(1, round(w * scale)), max(1, round(h * scale))


def starts(total: int, tile: int, stride: int) -> list[int]:
    """Tile start offsets covering total without gaps."""
    if total <= tile:
        return [0]
    out = list(range(0, total - tile, stride))
    return out + [total - tile]


def _is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or exc.__class__.__name__ in ("OutOfMemoryError", "MPSOutOfMemoryError")


def _blur(x, radius: int):
    import torch
    import torch.nn.functional as F

    k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]) / 16
    channels = x.shape[1]
    return F.conv2d(F.pad(x, (radius,) * 4, mode="replicate"),
                    k[None, None].repeat(channels, 1, 1, 1), groups=channels, dilation=radius)


def _low(x, levels: int):
    for index in range(levels):
        x = _blur(x, 2 ** index)
    return x


def lock_color(out, ref):
    """Keep exposure, contrast and color of ref; take only fine detail from out.

    Both inputs are 1x3xHxW float tensors on CPU in [0, 1]. Returns a CPU tensor.
    """
    import torch

    rgb = out - _low(out, LOCK_LEVELS) + _low(ref, LOCK_LEVELS)
    kr, kb = 0.2126, 0.0722
    kg = 1 - kr - kb

    def ycc(t):
        r, g, b = t[:, 0:1], t[:, 1:2], t[:, 2:3]
        y = kr * r + kg * g + kb * b
        return y, (b - y) / (2 * (1 - kb)), (r - y) / (2 * (1 - kr))

    y, cb, cr = ycc(rgb)
    _, cb0, cr0 = ycc(ref)
    dcb, dcr = cb - cb0, cr - cr0
    cb = cb0 + CHROMA_DETAIL * (dcb - _low(dcb, 3))
    cr = cr0 + CHROMA_DETAIL * (dcr - _low(dcr, 3))
    r = y + 2 * (1 - kr) * cr
    b = y + 2 * (1 - kb) * cb
    g = (y - kr * r - kb * b) / kg
    return torch.cat([r, g, b], 1).clamp(0, 1)


def small_face_mask(img: Image.Image, w: int, h: int, model_path: Path) -> tuple[object, int]:
    """Soft mask over faces too small for the model to redraw faithfully.

    Returns (HxW float32 numpy array, face count).
    """
    import cv2
    import numpy as np

    iw, ih = img.size
    detector = cv2.FaceDetectorYN.create(str(model_path), "", (iw, ih), FACE_SCORE)
    _, faces = detector.detect(np.asarray(img)[:, :, ::-1].copy())
    mask = np.zeros((h, w), np.float32)
    count = 0
    yy = xx = None
    for face in (faces if faces is not None else []):
        fx, fy, fw, fh = (float(v) for v in face[:4])
        if not MIN_FACE_PX <= fw < SMALL_FACE_PX:
            continue
        count += 1
        if yy is None:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        sx, sy = w / iw, h / ih
        cx, cy = (fx + fw / 2) * sx, (fy + fh / 2) * sy
        d = np.sqrt(((xx - cx) / (fw * sx * 0.75)) ** 2 + ((yy - cy) / (fh * sy * 0.75)) ** 2)
        mask = np.maximum(mask, np.clip((1.25 - d) / 0.5, 0, 1))
    return mask, count


def clarity_blend(src_pil: Image.Image, enh_pil: Image.Image) -> Image.Image:
    """Edge-coherent local clarity blend: sharper detail only where structure changed.

    Smooth areas are denoised with a bilateral filter. Both inputs are PIL RGB of the same size.
    """
    import cv2
    import numpy as np
    from PIL import Image as PillowImage

    src_u8 = np.asarray(src_pil.convert("RGB"), dtype=np.uint8)
    enh_u8 = np.asarray(enh_pil.convert("RGB"), dtype=np.uint8)
    src = src_u8.astype(np.float32) / 255.0
    enh = enh_u8.astype(np.float32) / 255.0
    hs = src - cv2.GaussianBlur(src, (0, 0), sigmaX=1.0, sigmaY=1.0)
    he = enh - cv2.GaussianBlur(enh, (0, 0), sigmaX=1.0, sigmaY=1.0)
    ms = cv2.boxFilter(hs, -1, (9, 9), normalize=True)
    me = cv2.boxFilter(he, -1, (9, 9), normalize=True)
    cov = cv2.boxFilter(hs * he, -1, (9, 9), normalize=True) - ms * me
    vs = np.maximum(cv2.boxFilter(hs * hs, -1, (9, 9), normalize=True) - ms * ms, 0.0)
    ve = np.maximum(cv2.boxFilter(he * he, -1, (9, 9), normalize=True) - me * me, 0.0)
    coh = np.clip(cov / (np.sqrt(vs * ve) + 1e-6), 0.0, 1.0).max(axis=2)
    strength = np.sqrt(vs.mean(axis=2))
    scale = float(np.percentile(strength, 95)) + 1e-4
    tex = np.clip(strength / scale, 0.0, 1.0) ** 2
    wd = np.clip(coh * tex * 0.85, 0.0, 0.85)[:, :, None]
    den = cv2.bilateralFilter(src_u8, 7, 30, 3).astype(np.float32) / 255.0
    out = den * (1.0 - wd) + enh * wd
    arr = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return PillowImage.fromarray(arr)


def _empty_cache(torch, device: hardware.DeviceInfo) -> None:
    try:
        if device.kind == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif device.kind == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
    except RuntimeError:
        pass


def _load_models(models_dir: Path, dev, dtype, torch):
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from safetensors.torch import load_file

    unet_path = models_dir / "unet_full"
    vae_path = models_dir / "vae"
    if not (unet_path / "diffusion_pytorch_model.safetensors").is_file():
        raise RestoreError("The restore model is not downloaded yet. Run Camera Restore Setup.")
    unet = UNet2DConditionModel.from_pretrained(
        str(unet_path), torch_dtype=dtype, local_files_only=True
    ).to(dev).eval()
    # Metal's fp16 VAE decode can overflow to NaNs on some photos; float32 VAE is
    # small (~330 MB) and reliable on MPS while the UNet stays fast in fp16.
    vae_dtype = torch.float32 if dtype == torch.float16 and str(dev).startswith("mps") else dtype
    vae = AutoencoderKL.from_pretrained(
        str(vae_path), variant="fp16", torch_dtype=vae_dtype, local_files_only=True
    ).to(dev).eval()
    embed_path = models_dir / "empty_prompt_embed.safetensors"
    if not embed_path.is_file():
        raise RestoreError("The prompt embedding is missing. Run Camera Restore Setup.")
    emb = load_file(str(embed_path))["empty_prompt_embed"].to(dev, dtype)
    return unet, vae, emb


def _run_tile_pass(work, ref, img: Image.Image, models_dir: Path, device: hardware.DeviceInfo,
                   models, torch, tile: int, progress: ProgressFn) -> tuple[Image.Image, dict]:
    import torch.nn.functional as F

    unet, vae, emb = models
    _, _, wh, ww = work.shape
    th, tw = ref.shape[2], ref.shape[3]
    tile_h, tile_w = min(tile, wh), min(tile, ww)
    dev = torch.device(device.torch_device())
    dtype = hardware.torch_dtype(torch, device.dtype_name)
    sf = vae.config.scaling_factor
    vae_dtype = vae.dtype
    t = torch.tensor([1], device=dev)
    stride_y = tile_h * 2 // 3 // 8 * 8
    stride_x = tile_w * 2 // 3 // 8 * 8
    ys = starts(wh, tile_h, stride_y)
    xs = starts(ww, tile_w, stride_x)

    def ramp(n: int):
        p = (torch.arange(n) + 0.5) / n
        return torch.exp(-((p - 0.5) ** 2) / (2 * 0.18 ** 2)) + 1e-3

    weight = ramp(tile_h)[:, None] * ramp(tile_w)[None, :]
    acc, norm = torch.zeros_like(work), torch.zeros(1, 1, wh, ww)
    total, done = len(ys) * len(xs), 0
    with torch.inference_mode():
        for y in ys:
            for x in xs:
                z = vae.encode((work[:, :, y:y + tile_h, x:x + tile_w] * 2 - 1).to(dev, vae_dtype))
                z = (z.latent_dist.mode() * sf).to(dev, dtype)
                z = z - unet(z, t, encoder_hidden_states=emb).sample
                rgb = (vae.decode((z / sf).to(dev, vae_dtype)).sample.clamp(-1, 1).float().cpu() + 1) / 2
                if not torch.isfinite(rgb).all():
                    raise RestoreError("The model returned invalid pixels on this device.")
                acc[:, :, y:y + tile_h, x:x + tile_w] += rgb * weight
                norm[:, :, y:y + tile_h, x:x + tile_w] += weight
                done += 1
                progress(12 + int(73 * done / total), "Restoring detail")
        peak = None
        if device.kind == "cuda":
            peak = round(torch.cuda.max_memory_reserved(dev) / 2**30, 2)
        progress(88, "Matching original color and light")
        out = lock_color((acc / norm)[:, :, :th, :tw], ref)
        from . import engine as _self  # keep the face helper patchable in tests
        mask, faces = _self.small_face_mask(
            img, tw, th, models_dir / "face_detection_yunet_2023mar.onnx")
        if faces:
            m = torch.from_numpy(mask)[None, None] * SMALL_FACE_KEEP
            out = out * (1 - m) + ref * m
    arr = (out[0].permute(1, 2, 0).numpy() * 255 + 0.5).clip(0, 255).astype("uint8")
    info = {
        "width": tw, "height": th, "orig_width": img.size[0], "orig_height": img.size[1],
        "faces_restored": faces, "gpu_used": device.name, "model_used": "PiSA-SR",
        "peak_vram_gb": peak, "tiles": total, "tile": tile, "dtype": device.dtype_name,
        "device_kind": device.kind,
    }
    return Image.fromarray(arr), info


def _restore(img: Image.Image, models_dir: Path, device: hardware.DeviceInfo,
             progress: ProgressFn, tile_override: int | None) -> tuple[Image.Image, dict]:
    import numpy as np
    import torch

    w, h = img.size
    tw, th = target_size(w, h)
    ref_img = img.resize((tw, th), Image.LANCZOS) if (tw, th) != (w, h) else img
    ref = torch.from_numpy(np.asarray(ref_img).copy()).permute(2, 0, 1)[None].float() / 255
    ww, wh = max(MIN_WORK_SIDE, -(-tw // 8) * 8), max(MIN_WORK_SIDE, -(-th // 8) * 8)
    work = torch.nn.functional.pad(ref, (0, ww - tw, 0, wh - th), mode="replicate")
    dev = torch.device(device.torch_device())
    dtype = hardware.torch_dtype(torch, device.dtype_name)
    primary = tile_override or device.tile
    candidates = [primary] + [x for x in OOM_TILES if x < primary]
    progress(8, "Loading AI models")
    if device.kind == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    last_error: Exception | None = None
    models = None
    try:
        with torch.inference_mode():
            models = _load_models(models_dir, dev, dtype, torch)
        for tile in candidates:
            try:
                return _run_tile_pass(work, ref, img, models_dir, device, models, torch, tile, progress)
            except RuntimeError as exc:
                last_error = exc
                if not _is_oom(exc):
                    raise
                progress(12, "Retrying with a smaller tile")
                gc.collect()
                _empty_cache(torch, device)
        raise RestoreError("Not enough GPU memory to restore this photo. Close other apps and try again.")
    except RuntimeError as exc:
        if isinstance(exc, RestoreError):
            raise
        if _is_oom(exc):
            raise RestoreError("Not enough memory to load the restore model. Try closing other apps.") from exc
        raise
    finally:
        if models is not None:
            del models
        gc.collect()
        _empty_cache(torch, device)


def process_image(img: Image.Image, mode: str, models_dir: Path | None = None,
                  device: hardware.DeviceInfo | None = None,
                  progress: ProgressFn | None = None,
                  tile_override: int | None = None) -> tuple[Image.Image, dict]:
    """Restore or clarify an upright RGB PIL image.

    mode is 'restore' (Camera Restore) or 'clarity' (Camera Restore + edge-coherent blend).
    Returns (result_image, info_dict).
    """
    if mode not in ("restore", "clarity"):
        raise RestoreError(f"Unknown mode: {mode}")
    if img.mode != "RGB":
        img = img.convert("RGB")
    models_dir = Path(models_dir) if models_dir is not None else paths.models_dir()
    if device is None:
        device = hardware.select_device(preference="auto")
    say = progress or (lambda _p, _s: None)
    if mode == "clarity":
        enh, info = _restore(img, models_dir, device,
                             lambda p, s: say(p, f"Clarity: {s}"), tile_override)
        say(90, "Clarity: Blending detail and smoothing noise")
        src = img.resize(enh.size, Image.LANCZOS) if img.size != enh.size else img
        out = clarity_blend(src, enh)
        info["model_used"] = "PiSA-SR + edge-coherent clarity"
        say(94, "Clarity: Finished")
    else:
        out, info = _restore(img, models_dir, device, say, tile_override)
    info["mode"] = mode
    return out, info


def choose_output_path(source: Path, mode: str, output_path: Path | str | None = None,
                       output_dir: Path | str | None = None) -> Path:
    """Pick a non-overwriting copy name in output_dir (or beside the source)."""
    if output_path is not None:
        return Path(output_path)
    folder = Path(output_dir) if output_dir is not None else Path(source).parent
    stem = Path(source).stem or "photo"
    ext = ".png" if Path(source).suffix.lower() == ".png" else ".jpg"
    tag = "Clear" if mode == "clarity" else "Enhanced"
    for candidate in [folder / f"{stem}_{tag}{ext}"] + [
        folder / f"{stem}_{tag}_{index}{ext}" for index in range(2, MAX_COPIES + 1)
    ]:
        if not candidate.exists():
            return candidate
    raise RestoreError("Could not find a free output name in the output folder.")


def prepare_image(data_or_image) -> tuple[Image.Image, Image.Image | None, bytes | None]:
    """Decode/rotate/convert a photo for restore.

    Returns (rgb_image, optional_alpha_mask, optional_icc_profile).
    Raises RestoreError with a user-readable message on bad input.
    """
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS * 2
    try:
        img = data_or_image if isinstance(data_or_image, Image.Image) else Image.open(data_or_image)
        img.load()
    except Exception as exc:
        raise RestoreError("Could not read this photo.") from exc
    if getattr(img, "n_frames", 1) > 1:
        raise RestoreError("This is an animated image. Camera Restore works on still photos.")
    if img.size[0] * img.size[1] > MAX_PIXELS:
        raise RestoreError(f"This photo is too large for Camera Restore ({img.size[0]}x{img.size[1]}).")
    if min(img.size) < MIN_SIDE:
        raise RestoreError(f"This image is too small to restore ({img.size[0]}x{img.size[1]}).")
    icc = img.info.get("icc_profile")
    try:
        img = ImageOps.exif_transpose(img)
    except Exception as exc:
        raise RestoreError("Could not read the photo orientation.") from exc
    if img.mode.startswith("I") or img.mode == "F":
        import numpy as np

        arr = np.asarray(img).astype("float32")
        img = Image.fromarray((arr / (257.0 if arr.max() > 255 else 1.0)).clip(0, 255).astype("uint8"))
    alpha = None
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        candidate = img.convert("RGBA").getchannel("A")
        if candidate.getextrema() != (255, 255):
            alpha = candidate
    return img.convert("RGB"), alpha, icc


def save_photo(out_img: Image.Image, path: Path, format_ext: str,
               alpha: Image.Image | None = None, icc: bytes | None = None) -> None:
    """Atomically save a restored photo as JPEG or PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    extra = {"icc_profile": icc} if icc else {}
    if format_ext == ".png":
        if alpha is not None:
            out_img = out_img.copy()
            out_img.putalpha(alpha.resize(out_img.size, Image.LANCZOS))
        out_img.save(buf, "PNG", compress_level=PNG_COMPRESS_LEVEL, **extra)
    else:
        out_img.save(buf, "JPEG", quality=JPEG_QUALITY, subsampling=0, **extra)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, path)


def process_file(input_path: Path | str, mode: str = "restore",
                 models_dir: Path | None = None, output_path: Path | str | None = None,
                 output_dir: Path | str | None = None,
                 device_preference: str = "auto",
                 progress: ProgressFn | None = None,
                 tile_override: int | None = None,
                 device: hardware.DeviceInfo | None = None) -> dict:
    """Restore one photo file and save a copy (or output_path). Returns result metadata."""
    source = Path(input_path)
    t_start = time.monotonic()
    say = progress or (lambda _p, _s: None)
    say(1, "Reading photo")
    rgb, alpha, icc = prepare_image(source)
    models_dir = Path(models_dir) if models_dir is not None else paths.models_dir()
    if device is None:
        device = hardware.select_device(preference=device_preference)
    if mode not in ("restore", "clarity"):
        raise RestoreError(f"Unknown mode: {mode}")
    out_path = choose_output_path(source, mode, output_path, output_dir)
    out_img, info = process_image(rgb, mode, models_dir, device, progress=say,
                                  tile_override=tile_override)
    say(95, "Saving")
    fmt = ".png" if out_path.suffix.lower() == ".png" else ".jpg"
    save_photo(out_img, out_path, fmt, alpha=alpha if fmt == ".png" else None, icc=icc)
    info.update({
        "output_path": str(out_path),
        "input_path": str(source),
        "mode": mode,
        "seconds": round(time.monotonic() - t_start, 1),
        "device": device.describe(),
    })
    say(100, "Done")
    return info
