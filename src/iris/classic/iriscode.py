"""IrisCode (log-Gabor 1D theo θ, 2 bit pha) + Hamming distance có mask, dịch vòng — baseline và nhánh thứ hai của fusion.

Đầu vào: dải normalized + noise mask trong .npz (scripts/normalize_all.py). Bit bị che: noise mask · đốm sáng
(> specular) · biên độ lọc quá nhỏ (pha không tin được). Tham số: khối `iriscode` trong base.yaml.
"""
import numpy as np


def log_gabor(n, wavelength, sigma_on_f):
    f = np.fft.fftfreq(n)
    G = np.zeros(n)
    pos = f > 0
    G[pos] = np.exp(-(np.log(f[pos] * wavelength) ** 2) / (2 * np.log(sigma_on_f) ** 2))
    return G


def encode(norm, noise, wavelength, sigma_on_f):
    """→ code (H×W×2 bool), mask (H×W×2 bool, True = bit dùng được)."""
    v = norm.astype(np.float64)
    v = v - v.mean(axis=1, keepdims=True)
    resp = np.fft.ifft(np.fft.fft(v, axis=1) * log_gabor(v.shape[1], wavelength, sigma_on_f)[None], axis=1)
    code = np.stack([resp.real > 0, resp.imag > 0], -1)
    amp = np.abs(resp)
    weak = amp < 0.1 * np.median(amp[~noise]) if (~noise).any() else np.ones_like(noise)
    good = ~(noise | weak)
    return code, np.stack([good, good], -1)


def pack_shifts(code, mask, shifts):
    """Mọi phiên bản dịch vòng theo cột, đóng gói bit → (2·shifts+1, n_words) uint64 cho code và mask."""
    cs, ms = [], []
    for s in range(-shifts, shifts + 1):
        cs.append(np.packbits(np.roll(code, s, axis=1).ravel()))
        ms.append(np.packbits(np.roll(mask, s, axis=1).ravel()))
    pad = lambda a: np.pad(np.stack(a), ((0, 0), (0, (-a[0].size) % 8))).view(np.uint64)
    return pad(cs), pad(ms)


def encode_strip(img, noise, wavelength, specular, sigma_on_f):
    """Dải normalized + noise → (code, mask); thêm đốm sáng > specular vào noise. Dùng chung cho batch và 1 ảnh."""
    return encode(img, noise | (img > specular), wavelength=wavelength, sigma_on_f=sigma_on_f)


def templates_from_npz(files, wavelength, specular, sigma_on_f, width):
    """.npz của normalize_all → (code, mask) mỗi ảnh, hoặc None nếu ảnh trượt QC."""
    out = []
    for f in files:
        d = np.load(f)
        if not d["ok"]:
            out.append(None)
            continue
        out.append(encode_strip(d[f"img{width}"], d[f"noise{width}"], wavelength, specular, sigma_on_f))
    return out


def hamming_row(sc_i, sm_i, gc, gm, return_shift=False):
    """1 ảnh (mọi phép dịch: (S, words)) so với gallery chưa dịch (G, words) → (HD, số bit so được) mỗi ảnh gallery, lấy phép dịch HD nhỏ nhất
    (return_shift: trả thêm chỉ số phép dịch tốt nhất mỗi ảnh gallery, 0 … 2·shifts)."""
    valid = sm_i[:, None, :] & gm[None]
    n = np.bitwise_count(valid).sum(-1).astype(np.float64)
    diff = np.bitwise_count((sc_i[:, None, :] ^ gc[None]) & valid).sum(-1)
    hd = np.where(n > 0, diff / np.maximum(n, 1), 1.0)
    k = hd.argmin(0)
    out = hd[k, np.arange(gc.shape[0])], n[k, np.arange(gc.shape[0])]
    return (*out, k) if return_shift else out


def daugman_score(hd, nb, n_ref):
    """HD → điểm tương đồng, chuẩn hoá Daugman theo số bit so được (cùng thang với n_ref)."""
    return 1 - (0.5 - (0.5 - hd) * np.sqrt(nb / n_ref))


def gallery_similarity(tpls, gal, shifts, n_ref=None):
    """S (N×N, chỉ điền cột gallery — đủ cho harness) = 1 − HD chuẩn hoá Daugman, min qua phép dịch của ảnh hàng.

    n_ref: số bit tham chiếu — tính trên val rồi giữ nguyên cho test (cùng thang điểm). → (S, ok, n_ref)
    """
    ok = np.array([t is not None for t in tpls])
    h, w = next(t for t in tpls if t is not None)[0].shape[:2]
    blank = (np.zeros((h, w, 2), bool),) * 2
    sh = [pack_shifts(*(t if t is not None else blank), shifts=shifts) for t in tpls]
    sc, sm = np.stack([s[0] for s in sh]), np.stack([s[1] for s in sh])
    gc, gm = sc[gal, shifts], sm[gal, shifts]
    N = len(tpls)
    HD, NB = np.ones((N, len(gal))), np.zeros((N, len(gal)))
    for i in range(N):
        HD[i], NB[i] = hamming_row(sc[i], sm[i], gc, gm)
    n_ref = float(np.median(NB)) if n_ref is None else n_ref
    S = np.full((N, N), np.nan)
    S[:, gal] = daugman_score(HD, NB, n_ref)
    return S, ok, n_ref


def encode_strips(imgs, noises, wavelength, specular, sigma_on_f):
    """Như encode_strip nhưng cho cả lô: imgs, noises (B, H, W) → code, mask (B, H, W, 2). FFT chạy một lần cho cả lô, kết quả giống từng ảnh."""
    imgs, noises = np.asarray(imgs), np.asarray(noises) | (np.asarray(imgs) > specular)
    v = imgs.astype(np.float64)
    v = v - v.mean(axis=2, keepdims=True)
    resp = np.fft.ifft(np.fft.fft(v, axis=2) * log_gabor(v.shape[2], wavelength, sigma_on_f)[None, None], axis=2)
    amp = np.abs(resp)
    good = np.empty(noises.shape, bool)
    for b in range(len(imgs)):
        n = noises[b]
        weak = amp[b] < 0.1 * np.median(amp[b][~n]) if (~n).any() else np.ones_like(n)
        good[b] = ~(n | weak)
    return np.stack([resp.real > 0, resp.imag > 0], -1), np.stack([good, good], -1)


def pack_gallery(code, mask):
    """(G, H, W, 2) bool → (G, words) uint64, không dịch — cùng bố cục bit với pack_shifts(..., 0)."""
    pk = lambda a: np.packbits(a.reshape(len(a), -1), axis=1).view(np.uint64)
    return pk(code), pk(mask)


def hamming_matrix(code_a, mask_a, code_b, mask_b, shifts, device=None, chunk=128, progress=None):
    """HD có mask của MỌI cặp (a dịch vòng −shifts…+shifts cột, b không dịch) → (HD, NB, k) mỗi (Na, Nb); lấy phép dịch HD nhỏ nhất
    (hoà thì phép dịch đầu, như hamming_row), NB = số bit so được tại phép dịch đó, k = chỉ số phép dịch (0 … 2·shifts).

    Công thức ma trận trên GPU (kết quả nguyên, chính xác): với m = mask, mc = m·code, bit khác nhau trong vùng chung
    Σ m_a m_b (c_a ⊕ c_b) = mc_a·m_b + m_a·mc_b − 2 mc_a·mc_b, số bit so được = m_a·m_b → một matmul [m; mc]_a × [m; mc]_bᵀ mỗi phép dịch.
    TF32 vẫn chính xác vì đầu vào chỉ 0/1, cộng dồn fp32 (< 2^24). Chia lô theo hàng a để giới hạn bộ nhớ."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ta = lambda x: torch.from_numpy(np.ascontiguousarray(x))
    ca, ma, cb, mb = ta(code_a), ta(mask_a), ta(code_b), ta(mask_b)
    Na, Nb = len(ca), len(cb)
    Mb = mb.to(device).reshape(Nb, -1).float()
    B = torch.cat([Mb, (mb & cb).to(device).reshape(Nb, -1).float()]).T.contiguous()          # (D, 2·Nb)
    HD = np.ones((Na, Nb))
    NB, K = np.zeros((Na, Nb)), np.zeros((Na, Nb), np.int64)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = device != "cpu"
    try:
        for i0 in range(0, Na, chunk):
            a_c, a_m = ca[i0:i0 + chunk].to(device), ma[i0:i0 + chunk].to(device)
            n = len(a_c)
            best, best_n, best_k = (torch.full((n, Nb), float("inf"), dtype=torch.float64, device=device),
                                    torch.zeros((n, Nb), dtype=torch.float64, device=device), torch.zeros((n, Nb), dtype=torch.int64, device=device))
            for k, s in enumerate(range(-shifts, shifts + 1)):
                m = torch.roll(a_m, s, dims=2)
                A = torch.cat([m.reshape(n, -1), (m & torch.roll(a_c, s, dims=2)).reshape(n, -1)]).float()   # (2n, D)
                P = (A @ B).double()
                nn_, t1, t2, t3 = P[:n, :Nb], P[n:, :Nb], P[:n, Nb:], P[n:, Nb:]
                hd = torch.where(nn_ > 0, (t1 + t2 - 2 * t3) / nn_.clamp(min=1), torch.ones_like(nn_))
                better = hd < best
                best, best_n, best_k = torch.where(better, hd, best), torch.where(better, nn_, best_n), torch.where(better, k, best_k)
            HD[i0:i0 + n], NB[i0:i0 + n], K[i0:i0 + n] = best.cpu().numpy(), best_n.cpu().numpy(), best_k.cpu().numpy()
            if progress:
                progress(min(i0 + chunk, Na) / Na)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return HD, NB, K
