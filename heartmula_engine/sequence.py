"""HeartMuLa 입력 순서를 생성 때와 똑같이 만든다: 태그, 참고음 자리 1칸, 가사, 소리."""
import torch

AUDIO_EOS = 8193


def text_ids(tokenizer, tags, lyrics, bos=128000, eos=128001):
    def wrap(ids):
        ids = ids if ids and ids[0] == bos else [bos] + ids
        return ids if ids[-1] == eos else ids + [eos]

    tag = wrap(tokenizer.encode(f"<tag>{tags.lower()}</tag>").ids)
    return tag, wrap(tokenizer.encode(lyrics.lower()).ids)


def prefix_embed(m, tag, lyrics, uncond=False):
    """[1, P, D]. uncond=True면 가이드용 빈 조건."""
    device = m.text_embeddings.weight.device
    dtype = m.text_embeddings.weight.dtype
    empty = m.unconditional_text_embedding.weight[0]
    if uncond:
        return empty.expand(len(tag) + 1 + len(lyrics), -1)[None].to(dtype)
    slot = m.muq_linear(torch.zeros(1, m.config.muq_dim, device=device, dtype=dtype))
    parts = [m.text_embeddings(torch.tensor(tag, device=device)), slot,
             m.text_embeddings(torch.tensor(lyrics, device=device))]
    return torch.cat(parts)[None].to(dtype)


def losses(m, tag, lyrics, frames, uncond=False, decoder_frames=512, ended=True, checkpoint=False):
    """frames: [T, 8]. 첫 소리와 끝 표시까지 포함한 (첫 층 손실, 나머지 층 손실)."""
    F = torch.nn.functional
    K, V = m.config.audio_num_codebooks, m.config.audio_vocab_size
    off = V * torch.arange(K, device=frames.device)
    prefix = prefix_embed(m, tag, lyrics, uncond)
    audio = m.audio_embeddings(frames + off).sum(1)[None].to(prefix.dtype)
    x = torch.cat([prefix, audio], 1)
    if checkpoint:
        x.requires_grad_(True)
    h = m.backbone(x)[0, prefix.shape[1] - 1:]
    target = torch.cat([frames[:, 0], frames.new_tensor([AUDIO_EOS])]) if ended else frames[:, 0]
    first = F.cross_entropy(m.codebook0_head(h[:len(target)]).float(), target)
    pick = torch.randperm(len(frames), device=frames.device)[:decoder_frames]
    emb = m.audio_embeddings(frames[pick][:, :K - 1] + off[:K - 1]).to(h.dtype)
    out = m.decoder(m.projection(torch.cat([h[pick][:, None], emb], 1)))[:, 1:]
    logits = torch.einsum("nkd,kdv->nkv", out, m.audio_head).float()
    rest = F.cross_entropy(logits.reshape(-1, V), frames[pick][:, 1:].reshape(-1))
    return first, rest
