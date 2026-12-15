"""
Demo Gradio một trang theo đúng luồng: 1) tạo gallery → 2) chọn ảnh thử (có nhãn thật) → 3) chạy pipeline, xem từng bước
(CLAHE, segmentation, fit, QC, normalize, đặc trưng, so khớp) và quyết định so với nhãn thật.

Chạy: cd v2 && python scripts/demo.py [--port 7860] [--share]        (cần: pip install -e ".[demo]" hoặc pip install gradio)
Gallery demo = Thousand TEST (30 người × 2 mắt × 5 ảnh); người còn lại là người lạ để thử. Chỉ cần ảnh CASIA-Iris-Thousand.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # v2/ — chạy được cả khi chưa pip install -e

import argparse

import gradio as gr

from iris import viz
from iris.config import resolve
from iris.pipeline import (DEMO_GALLERY, IrisSystem, build_demo_gallery, describe_truth, ground_truth, judge,
                           random_probe, eval_pool)

SYS = None          # nạp 1 lần trong main()
SCOPES = {"Người đã đăng ký": "enrolled", "Người lạ": "strangers"}
SETS = {"Thousand": "thousand"}


def summary():
    """Tóm tắt gallery: số danh tính / ảnh / người, K, ngưỡng, FPIR, FAR*."""
    if not SYS.ids:
        return "**Chưa có gallery.** Bấm *Dựng gallery demo* để bắt đầu."
    cal = SYS.calibrate()
    K, fp = cal["n_ids"], SYS.fpir
    persons = len({i.split("_")[0] for i in SYS.ids})
    thr = f"**{cal['threshold']:.3f}**" if cal["threshold"] is not None else "chưa tính được (cần ≥ 2 người)"
    from iris.pipeline import far_star
    return (f"**Gallery:** {K} danh tính (mắt) của {persons} người · {len(SYS.ids)} ảnh  \n"
            f"**K** = {K} · mục tiêu **FPIR** = {fp:.0%} → **FAR\\*** = {far_star(fp, K):.2e} · **ngưỡng {SCORE}** = {thr}  \n"
            f"Nguồn: {SYS.source or 'đăng ký tay (chạy pipeline từng ảnh)'}  \n"
            f"Embedder `{SYS.run_name}` · thiết bị `{SYS.device}`")


def table():
    return [[i, SYS.ids.count(i)] for i in SYS.identities()]


def md_ms(**kw):
    return " · ".join(f"{k} **{v:.1f} ms**" for k, v in kw.items())


COLORS = {"correct_accept": "#1e8449", "correct_reject": "#1e8449", "false_reject": "#c0392b", "false_accept": "#c0392b",
          "misid": "#c0392b", "qc_fail": "#d68910", "unknown": "#566573"}


def final(r, truth, code, text):
    """Bước 8: quyết định so với nhãn thật → (accordion, HTML)."""
    dec = (f"ACCEPT — {r.identity}" if r.accepted else "REJECT" + (f" ({r.reason})" if r.reason else " — người lạ (điểm dưới ngưỡng)"))
    score = f" · điểm {SCORE} <b>{r.score:.3f}</b> / ngưỡng <b>{r.threshold:.3f}</b>" if r.candidates else ""
    html = (f"<h2 style='color:{COLORS[code]};margin:0'>{dec}</h2><p>Tổng {r.ms.get('total', sum(r.ms.values())):.0f} ms{score}</p>"
            f"<p>{describe_truth(truth).replace('**', '')}</p>"
            + ("" if code == "unknown" else f"<h3 style='color:{COLORS[code]}'>{text}</h3>"))
    return gr.Accordion(label=f"8. Quyết định — {dec.split(' (')[0]}" + ("" if code == "unknown" else f" · {text.split(':')[0]}")), html


def md_ms(**kw):
    return " · ".join(f"{k} **{v:.1f} ms**" for k, v in kw.items())


def run_pipeline(img, k, path):
    """Chạy pipeline 1 ảnh và trả về hình + bảng của từng bước. Đầu ra: 27 thành phần của 7 bước + (accordion, HTML) của bước 8."""
    skip = lambda t: gr.Accordion(label=t)
    if img is None:
        raise gr.Error("Chưa có ảnh — tải lên, bấm ảnh mẫu, hoặc chọn ngẫu nhiên ở bước 2.")
    r = SYS.identify(img, int(k))
    truth = ground_truth(SYS, path)
    code, text = judge(truth, r)
    p, ms = r.processed, r.ms
    ok = p.ok
    # --- 1, 2: ảnh vào + CLAHE, segmentation ---
    a1 = skip(f"1. Ảnh vào và CLAHE — {ms['clahe']:.1f} ms")
    a2 = skip(f"2. Segmentation (UNet++ MobileNetV2) — {ms['segment']:.1f} ms")
    # --- 3: fit ---
    f = p.fit
    npts = [f"pupil {f['n_pupil']}" if "n_pupil" in f else "pupil —"]
    if "n_left" in f:
        npts.append(f"cung iris trái {f['n_left']} / phải {f['n_right']}")
    a3 = skip(f"3. Fit 2 đường tròn — {ms['fit']:.1f} ms")
    fit_md = ("Xanh lá / cyan: điểm biên giữ lại (pupil / 2 cung iris ±10°), cam: ngoại lai bị loại (MAD). Vòng xanh = pupil, đỏ = iris, "
              f"dấu + = tâm.  \nĐiểm dùng: {', '.join(npts)}.")
    # --- 4: QC ---
    qc_rows = [[q["check"], q["value"], q["limit"], {"pass": "PASS", "fail": "FAIL", "skipped": "—"}[q["status"]]] for q in p.qc]
    a4 = skip(f"4. Kiểm tra chất lượng (QC) — {'đạt' if ok else 'TRƯỢT: ' + p.fail}")
    qc_md = ("<b style='color:#1e8449'>QC đạt — ảnh đủ tốt để normalize.</b>" if ok else
             f"<b style='color:#c0392b'>QC trượt ({p.fail}) → không trích được template (FTE). Pipeline dừng ở bước này.</b>")
    vis = (viz.fit_view(p),)
    out = [a1, viz.canvas(p.gray), viz.canvas(p.enh), a2, viz.seg_overlay(p), viz.class_map(p), a3, vis[0], fit_md, a4, qc_rows, qc_md]
    if not ok:
        stop = "Bỏ qua — pipeline đã dừng ở bước QC."
        out += [skip("5. Normalization — bỏ qua"), None, None, None, None, None, skip("6. Đặc trưng — bỏ qua"), None, None, None, stop,
                skip("7. So khớp và quyết định — bỏ qua"), [], None, stop]
        return (*out, *final(r, truth, code, text))
    # --- 5: normalize ---
    t = r.template
    a5 = skip(f"5. Normalization (rubber sheet) — {ms['normalize']:.1f} ms")
    out += [a5, viz.grid_view(p), viz.strip(p.img512), viz.noise_view(p.noise512), viz.strip(p.img256, 2), viz.noise_view(p.noise256, 2)]
    # --- 6: đặc trưng ---
    cell = SYS.cfg["embedder"]["output_stride"]
    a6 = skip(f"6. Đặc trưng — embedder {ms.get('encode_embedder', 0):.1f} ms"
              + (f" · IrisCode {ms.get('encode_iriscode', 0):.1f} ms" if SYS.fusion else ""))
    arc = SYS.cfg["embedder"]["backbone"].startswith("arciris")
    feat_md = ((f"**IrisCode**: log-Gabor λ = {SYS.cfg['iriscode']['wavelength']}, 2 bit pha (phần thực / phần ảo xếp dọc), bit xám = bị che.  \n"
                if SYS.fusion else "")
               + f"**Embedding**: {t.emb.shape[0]} chiều, chuẩn hoá L2, xếp 16×32. "
               + ("Embedder: ArcIris (iResNet-100) fine-tune, đầu vào dải 64×512 chuẩn hoá (x/255 − 0.5)/0.5, không che noise."
                  if arc else f"Ảnh dưới: dải 64×512 chia ô {cell}×{cell} của feature map "
                  "(2×16 ô, mỗi ô → 16 kênh bằng Conv 1×1 → nối → Linear + BN)."))
    out += [a6, viz.code_view(t.code, t.mask) if SYS.fusion else None, viz.emb_view(t.emb),
            None if arc else viz.cells_view(p.img512, p.noise512, cell), feat_md]
    # --- 7: so khớp ---
    c = r.calibration
    a7 = skip(f"7. So khớp 1:N và quyết định — {ms['match']:.1f} ms")
    if not r.details:
        msg = f"Không so khớp được: {r.reason}."
        out += [a7, [], None, msg]
        return (*out, *final(r, truth, code, text))
    cmp = lambda d: "≥ ngưỡng" if d["fused"] >= c["threshold"] else "< ngưỡng"
    if SYS.fusion:
        rows = [[d["rank"], d["identity"], round(d["cos"], 3), round(d["hd"], 3), int(d["shift"]), round(d["z_emb"], 2), round(d["z_ic"], 2),
                 round(d["fused"], 2), cmp(d)] for d in r.details]
    else:
        rows = [[d["rank"], d["identity"], round(d["cos"], 3), round(d["z_emb"], 2), cmp(d)] for d in r.details]
    w = c["weight"]
    how = (f"z chuẩn hoá theo điểm impostor của gallery (embedder μ {c['stats']['embedder'][0]:.3f}, σ {c['stats']['embedder'][1]:.3f}; "
           f"IrisCode μ {c['stats']['iriscode'][0]:.3f}, σ {c['stats']['iriscode'][1]:.3f}); fusion = {w:g}·z(embedder) + {1 - w:g}·z(IrisCode).  \n"
           if SYS.fusion else
           f"Điểm = cosine giữa hai embedding (cột z chỉ để tham khảo: số độ lệch chuẩn so với điểm người lạ trong gallery, "
           f"μ {c['stats']['embedder'][0]:.3f}, σ {c['stats']['embedder'][1]:.3f}).  \n")
    expl = (f"Ngưỡng **{c['threshold']:.3f}** tính từ gallery hiện có: K = {c['K']} danh tính ({c['n_images']} ảnh), mục tiêu FPIR = {c['fpir']:.0%} "
            f"→ FAR* = 1 − (1 − {c['fpir']:g})^(1/{c['K']}) = **{c['far_star']:.2e}** mỗi cặp (ảnh, danh tính); ngưỡng = phân vị 1 − FAR* của điểm giữa ảnh gallery "
            f"và danh tính của người khác.  \n" + how
            + f"Ứng viên đầu **{r.candidates[0][0]}**: {r.score:.3f} {'≥' if r.accepted else '<'} {c['threshold']:.3f} → "
            + (f"**ACCEPT** là {r.identity}." if r.accepted else "**REJECT** (điểm không vượt ngưỡng nên coi là người lạ).")
            + "  \n" + md_ms(**{"so khớp": ms["match"], "tổng": ms["total"]}))
    out += [a7, rows, viz.match_plot(r.details, c["threshold"], name=SCORE), expl]
    return (*out, *final(r, truth, code, text))


def enroll(name, files):
    if not name or not name.strip():
        return "Nhập tên.", table(), summary()
    if not files:
        return "Chọn ít nhất 1 ảnh.", table(), summary()
    try:
        r = SYS.enroll(name, [f if isinstance(f, str) else f.name for f in files])
    except ValueError as e:
        return f"Lỗi: {e}", table(), summary()
    msg = f"Đăng ký **{r.identity}**: {r.n_ok}/{r.n_total} ảnh đạt QC."
    if r.failures:
        msg += " Ảnh bị loại: " + ", ".join(f"#{i + 1} ({why})" for i, why in r.failures)
    if r.n_ok == 0:
        msg += " Không thêm gì vào gallery."
    return msg, table(), summary()


def gate():
    return gr.Column(visible=bool(SYS.ids))


def build(n, n_iv, live, progress=gr.Progress()):
    build_demo_gallery(SYS, int(n), n_interval=int(n_iv), progress=lambda f, m="": progress(f, desc=m), use_cache=not live)
    return "Đã dựng gallery.", table(), summary(), gate()


def clear():
    SYS.clear()
    return "Đã xoá gallery.", table(), summary(), gate()


def set_probe(path):
    """Chọn ảnh thử từ đường dẫn (ngẫu nhiên / dropdown / ảnh mẫu) → (ảnh, đường dẫn, nhãn thật)."""
    if not path:
        return None, "", ""
    return str(resolve(path)), path, describe_truth(ground_truth(SYS, path))


def pick_random(scope, dataset):
    p = random_probe(SYS, SCOPES[scope], SETS[dataset])
    if p is None:
        raise gr.Error("Không có ảnh phù hợp với lựa chọn này.")
    return (*set_probe(p), gr.Dropdown(value=Path(p).stem))


def pick_stem(stem):
    if not stem:
        return None, "", "", gr.skip()
    p = eval_pool(SYS).set_index("stem").path[stem]
    return (*set_probe(p), gr.skip())


def uploaded(img):
    return "", "Ảnh tự tải lên — không có nhãn thật.", None


def ui():
    with gr.Blocks(title="Iris Recognition v2 — demo") as app:
        gr.Markdown("# Nhận dạng mống mắt NIR (1:N, tập mở)\n"
                    "CLAHE → segmentation → fit 2 đường tròn + QC → rubber sheet → "
                    + ("embedder + IrisCode → fusion" if SYS.fusion else "embedder ArcIris (cosine)") + " → ngưỡng hiệu chỉnh từ gallery")
        # ---------------- Bước 1: gallery ----------------
        gr.Markdown("## Bước 1 — Gallery")
        info = gr.Markdown(summary())
        with gr.Row():
            n = gr.Slider(5, 100, 30, step=1, label="Số người Thousand test đăng ký (2 mắt × 5 ảnh)")
            n_iv = gr.Slider(0, 50, 0, step=1, label="Số người Interval đăng ký (2 ảnh / mắt)", visible=False)   # repo DL không dùng Interval
        live = gr.Checkbox(label="Chạy lại toàn bộ pipeline cho ảnh gallery (chậm)", value=False,
                           info="Mặc định lấy dải normalized đã có trong processed/ (khớp từng bit với chạy lại); ảnh tải lên và ảnh thử luôn chạy trực tiếp")
        with gr.Row():
            bb = gr.Button("Dựng gallery demo", variant="primary")
            cb = gr.Button("Xoá gallery")
        bmsg = gr.Markdown()
        with gr.Accordion("Danh tính trong gallery / đăng ký thêm người", open=False):
            ids = gr.Dataframe(table(), headers=["Danh tính", "Số ảnh"], interactive=False)
            name = gr.Textbox(label="Tên / mã danh tính mới")
            files = gr.File(label="Ảnh (nên 3–5 ảnh / mắt)", file_count="multiple", type="filepath")
            eb = gr.Button("Đăng ký")
        with gr.Column(visible=bool(SYS.ids)) as main:
            # ---------------- Bước 2: chọn ảnh ----------------
            gr.Markdown("## Bước 2 — Chọn ảnh cần nhận dạng")
            with gr.Row():
                with gr.Column():
                    img = gr.Image(label="Ảnh mắt NIR (tải lên, hoặc chọn bên dưới)", type="numpy", image_mode="L", height=360)
                    probe_path = gr.Textbox(label="Ảnh đang chọn", interactive=False)
                    truth_md = gr.Markdown()
                with gr.Column():
                    gr.Markdown("**Ảnh ngẫu nhiên** từ split test, không bao giờ là ảnh trong gallery")
                    scope = gr.Radio(list(SCOPES), value="Người đã đăng ký", label="Lấy từ")
                    ds = gr.Radio(list(SETS), value="Thousand", label="Bộ dữ liệu", visible=False)
                    rb = gr.Button("Ảnh test ngẫu nhiên")
                    gr.Markdown("**Hoặc chọn ảnh test cụ thể** theo tên file")
                    stem_dd = gr.Dropdown(eval_pool(SYS).stem.tolist(), label="Tên ảnh (gõ để tìm)", value=None, filterable=True)
            # ---------------- Bước 3: chạy ----------------
            gr.Markdown("## Bước 3 — Chạy pipeline")
            with gr.Row():
                k = gr.Slider(1, 10, 5, step=1, label="Top-k", scale=1)
                go = gr.Button("Nhận dạng", variant="primary", scale=2)
            acc = lambda t: gr.Accordion(t, open=True)
            with gr.Accordion("1. Ảnh vào và CLAHE", open=True) as a1:
                with gr.Row():
                    o_in = gr.Image(label="Ảnh gốc (xám)", interactive=False)
                    o_clahe = gr.Image(label="Sau CLAHE (clip 2, tile 8)", interactive=False)
            with gr.Accordion("2. Segmentation", open=True) as a2:
                with gr.Row():
                    o_seg = gr.Image(label="Mask 3 lớp (iris xanh lá, pupil đỏ)", interactive=False)
                    o_map = gr.Image(label="Class map thô (nền / iris / pupil)", interactive=False)
            with gr.Accordion("3. Fit 2 đường tròn", open=True) as a3:
                o_fit = gr.Image(label="Điểm biên + vòng pupil / iris", interactive=False)
                o_fit_md = gr.Markdown()
            with gr.Accordion("4. Kiểm tra chất lượng (QC)", open=True) as a4:
                o_qc = gr.Dataframe(headers=["Kiểm tra", "Giá trị", "Giới hạn", "Kết quả"], interactive=False, wrap=True)
                o_qc_md = gr.HTML()
            with gr.Accordion("5. Normalization (rubber sheet)", open=True) as a5:
                o_grid = gr.Image(label="Lưới lấy mẫu trên mắt (pupil → iris, θ 0 → 2π)", interactive=False)
                o_s512 = gr.Image(label="Dải 64×512 (embedder)", interactive=False)
                o_n512 = gr.Image(label="Noise mask 64×512 (đen = bị che)", interactive=False)
                o_s256 = gr.Image(label="Dải 64×256 (IrisCode)", interactive=False, visible=SYS.fusion)
                o_n256 = gr.Image(label="Noise mask 64×256", interactive=False, visible=SYS.fusion)
            with gr.Accordion("6. Đặc trưng", open=True) as a6:
                o_code = gr.Image(label="IrisCode (bit thực / ảo, xám = bị che)", interactive=False, visible=SYS.fusion)
                with gr.Row():
                    o_emb = gr.Image(label="Embedding 512 chiều (16×32)", interactive=False)
                    o_cells = gr.Image(label="Ô feature map của embedder trên dải", interactive=False,
                                       visible=not SYS.cfg["embedder"]["backbone"].startswith("arciris"))
                o_feat = gr.Markdown()
            with gr.Accordion("7. So khớp 1:N", open=True) as a7:
                o_match = gr.Dataframe(headers=(["#", "Danh tính", "Cosine (embedder)", "HD (IrisCode)", "Dịch", "z embedder", "z IrisCode",
                                                 "Fusion", "So ngưỡng"] if SYS.fusion else ["#", "Danh tính", "Cosine", "z", "So ngưỡng"]),
                                       interactive=False, wrap=True)
                o_plot = gr.Image(label=f"Điểm {SCORE} vs ngưỡng", interactive=False)
                o_expl = gr.Markdown()
            with gr.Accordion("8. Quyết định", open=True) as a8:
                o_dec = gr.HTML()
        outs = [a1, o_in, o_clahe, a2, o_seg, o_map, a3, o_fit, o_fit_md, a4, o_qc, o_qc_md, a5, o_grid, o_s512, o_n512, o_s256, o_n256,
                a6, o_code, o_emb, o_cells, o_feat, a7, o_match, o_plot, o_expl, a8, o_dec]
        bb.click(build, [n, n_iv, live], [bmsg, ids, info, main])
        cb.click(clear, None, [bmsg, ids, info, main])
        eb.click(enroll, [name, files], [bmsg, ids, info])
        rb.click(pick_random, [scope, ds], [img, probe_path, truth_md, stem_dd])
        stem_dd.input(pick_stem, stem_dd, [img, probe_path, truth_md, stem_dd])
        img.upload(uploaded, img, [probe_path, truth_md, stem_dd])
        go.click(run_pipeline, [img, k, probe_path], outs)
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Demo Gradio nhận dạng mống mắt")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--no-gallery", action="store_true", help="không nạp gallery demo đã lưu (bắt đầu với gallery trống)")
    args = ap.parse_args()

    SYS = IrisSystem()
    SCORE = "fusion" if SYS.fusion else "cosine"
    if not args.no_gallery and resolve(DEMO_GALLERY).exists():
        try:
            SYS.load(resolve(DEMO_GALLERY))
            SYS.calibrate()
        except ValueError as e:                     # gallery cũ dựng bằng embedder khác → bắt đầu trống, bấm Dựng gallery demo
            print(f"Bỏ qua {DEMO_GALLERY}: {e}")
            SYS.clear()
    ui().queue().launch(server_name=args.host, server_port=args.port, share=args.share, allowed_paths=[str(resolve("../data"))], show_error=True)
