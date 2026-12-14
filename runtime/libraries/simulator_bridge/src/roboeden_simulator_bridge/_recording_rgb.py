"""Optional CUDA readback for already-rendered recording frames only."""


def cuda_rgb_reader():
    # Keep Torch optional and out of ordinary RGB-D and CPU-only deployments.
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable")

    def read(camera):
        # Borrow the camera buffer on its own device. The blocking CPU copy
        # finishes before the renderer can reuse it; never mutate the source.
        image = camera.get_picture_cuda("Color")
        rgba = torch.as_tensor(image)
        if not rgba.is_cuda or rgba.dtype != torch.float32 or rgba.ndim != 3 or rgba.shape[2] != 4:
            raise ValueError("Expected a CUDA float32 RGBA image")
        return rgba[..., :3].mul(255).clamp_(0, 255).to(torch.uint8).contiguous().cpu().numpy()

    return read
