"""Check BF16 attention equivalence for a mixed Full and compressed batch."""
import torch

from vlm_shelf.engine.backbone_adapter import sdpa_or_flash_attention


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    kwargs = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(6, 32, 1, 128, **kwargs)
    k = torch.randn(6, 8, 513, 128, **kwargs)
    v = torch.randn_like(k)
    mask = torch.ones(6, 8, 512, device="cuda", dtype=torch.bool)
    # Preserve prefix, anchors and all text. Use a different page set per head.
    pages = torch.rand(5, 8, 96, device="cuda").topk(10).indices
    idx = (pages.unsqueeze(-1) * 4 + torch.arange(4, device="cuda") + 32).flatten(2)
    mask[1:, :, 32:416] = False
    mask[1:].scatter_(2, idx, True)
    mixed = sdpa_or_flash_attention(q, k, v, 128**-0.5, 512, past_valid_mask=mask)
    for lanes in (slice(0, 1), slice(1, 6)):
        keep = torch.nn.functional.pad(mask[lanes], (0, 1), value=True)
        shape = (len(q[lanes]), 8, -1, 128)
        packed_k = k[lanes][keep].view(shape)
        packed_v = v[lanes][keep].view(shape)
        ref = sdpa_or_flash_attention(q[lanes], packed_k, packed_v, 128**-0.5,
                                      packed_k.size(2) - 1, use_flash_if_cuda=False)
        print("KV length", packed_k.size(2), "max abs", (mixed[lanes] - ref).abs().max().item())
        torch.testing.assert_close(mixed[lanes], ref, atol=0.005, rtol=0.01)


if __name__ == "__main__":
    main()
