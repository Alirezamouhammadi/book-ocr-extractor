"""استخراج آفلاین صفحات از ویدئوی ورق‌زدن + متن OCR.
نصب:  pip install opencv-python numpy python-docx
دقت:  فایل fas.traineddata را از مخزن tessdata_best بگیرید.
متن:  Tesseract را نصب کنید و fas.traineddata را در پوشه‌ی tessdata کنار اسکریپت بگذارید
     (یا با --tessdata-dir مسیر بدهید)؛ بدون آن فقط عکس ذخیره می‌شود.
اجرا: python extract_pages.py video.mp4 -o case01
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np


def save(path, img):
    if img is None or img.size == 0:
        raise ValueError(f"تصویر خالی است: {path}")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok or buf is None:
        raise ValueError(f"کدگذاری JPEG ناموفق بود: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))  # tofile مسیر فارسی را در ویندوز خراب نمی‌کند


def small_gray(frame):
    if frame is None or frame.size == 0:
        raise ValueError("فریم خالی")
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0:
        raise ValueError("ابعاد فریم نامعتبر")
    resized_h = max(1, round(480 * h / w))
    g = cv2.cvtColor(cv2.resize(frame, (480, resized_h)), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0)


def sharpness(img):
    if img is None or img.size == 0:
        raise ValueError("تصویر خالی")
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized_h = max(1, round(1000 * g.shape[0] / g.shape[1]))
    g = cv2.resize(g, (1000, resized_h))
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def find_quad(frame):
    if frame is None or frame.size == 0:
        return None
    scale = 800 / max(frame.shape[:2])
    s = cv2.resize(frame, None, fx=scale, fy=scale)
    g = cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    min_area = 0.2 * g.size
    for mask in (otsu, cv2.dilate(cv2.Canny(g, 40, 120), None)):
        cs = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                              cv2.CHAIN_APPROX_SIMPLE)[0]
        ranked = [c for c in sorted(cs, key=cv2.contourArea, reverse=True)[:10]
                  if cv2.contourArea(c) > min_area]
        for eps_factor in (0.02, 0.03, 0.04, 0.05):
            for c in ranked:
                for cand in (c, cv2.convexHull(c)):
                    q = cv2.approxPolyDP(
                        cand, eps_factor * cv2.arcLength(cand, True), True)
                    if len(q) == 4 and cv2.isContourConvex(q) and cv2.contourArea(q) > min_area:
                        return q.reshape(4, 2).astype(np.float32) / scale
    return None


def order_quad(q):
    pts = np.asarray(q, dtype=np.float32).reshape(4, 2)
    if not np.all(np.isfinite(pts)):
        raise ValueError("مختصات چهارگوشه نامعتبر")
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]  # ترتیب چرخه‌ای دور مرکز
    start = int(np.argmin(pts.sum(axis=1)))  # گوشهٔ بالا-چپ در تصویر
    return np.roll(pts, -start, axis=0).astype(np.float32)


def warp(frame, q):
    src = order_quad(q)
    for a, b in zip(src, np.roll(src, -1, axis=0)):
        if np.linalg.norm(a - b) < 1e-3:
            raise ValueError("چهارگوشهٔ تبهگن (گوشهٔ تکراری)")
    tl, tr, br, bl = src
    w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    if w < 20 or h < 20:
        raise ValueError(f"چهارگوشهٔ خیلی کوچک: {w}x{h}")
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    return cv2.warpPerspective(frame, cv2.getPerspectiveTransform(src, dst), (w, h))


def _rotated_size(w, h, angle_deg):
    a = math.radians(abs(angle_deg))
    c, s = abs(math.cos(a)), abs(math.sin(a))
    return int(math.ceil(w * c + h * s)), int(math.ceil(w * s + h * c))


def _rotate_centered(img, angle, out_w, out_h, replicate=False):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    m[0, 2] += (out_w - w) / 2
    m[1, 2] += (out_h - h) / 2
    if replicate:
        return cv2.warpAffine(img, m, (out_w, out_h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    return cv2.warpAffine(img, m, (out_w, out_h), borderValue=0)


def _deskew_angle(img, max_angle):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape[:2]
    if w > 400:
        g = cv2.resize(g, (400, max(1, round(400 * h / w))))
    if min(g.shape) < 28:
        ink = cv2.threshold(
            g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    else:
        ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY_INV, 25, 12)
    if not np.count_nonzero(ink):
        return 0.0
    cw, ch = _rotated_size(ink.shape[1], ink.shape[0], max_angle)

    def score(angle):  # سطرهای متن افقی => واریانس مجموع سطرها بیشینه است
        rotated = _rotate_centered(ink, angle, cw, ch)
        return float(np.var(rotated.sum(axis=1).astype(np.float64)))

    zero = score(0.0)
    if zero <= 0:
        return 0.0
    best_angle, best_score = 0.0, zero
    for angle in np.arange(-max_angle, max_angle + 1e-9, 1.0):
        s = score(float(angle))
        if s > best_score:
            best_angle, best_score = float(angle), s
    for angle in np.arange(best_angle - 1.0, best_angle + 1.0001, 0.25):
        if abs(angle) <= max_angle:
            s = score(float(angle))
            if s > best_score:
                best_angle, best_score = float(angle), s
    return best_angle if best_score >= zero * 1.03 else 0.0


def deskew(img, max_angle=15.0):
    if img is None or img.size == 0:
        raise ValueError("تصویر خالی")
    angle = _deskew_angle(img, max_angle)
    if angle == 0:
        return img
    h, w = img.shape[:2]
    out_w, out_h = _rotated_size(w, h, angle)
    return _rotate_centered(img, angle, out_w, out_h, replicate=True)


def _spine_x(img):
    """موقعیت خط عطف (کسر عرض تصویر) یا None؛ شیار عمودی + اختلاف روشنایی دو صفحه در حاشیه‌ها."""
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    work = cv2.resize(img, (800, max(1, round(800 * h / w))))
    if work.ndim == 3 and cv2.cvtColor(work, cv2.COLOR_BGR2HSV)[:, :, 1].mean() > 50:
        return None  # جلد رنگی: عطف معنای صفحهٔ داخلی ندارد
    H, W = work.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
                         if work.ndim == 3 else work, (5, 5), 0)
    inv = (255 - g).astype(np.float32)
    soft = cv2.GaussianBlur(inv, (0, 0), sigmaX=10, sigmaY=0)
    klen = min(81, max(5, (H // 10) | 1))
    ridge = cv2.morphologyEx(soft, cv2.MORPH_OPEN,
                             np.ones((klen, 1), np.uint8))

    def smooth(v): return np.convolve(v, np.ones(11) / 11, mode="same")
    col = smooth(ridge.mean(axis=0))
    gf = g.astype(np.float64)
    bands = np.concatenate(
        [gf[:max(1, int(0.10 * H))], gf[int(0.90 * H):]], axis=0)
    cs = np.concatenate([[0], np.cumsum(bands.mean(axis=0))])
    idx = np.arange(W)

    def wm(lo, hi):
        lo_c, hi_c = np.clip(lo, 0, W), np.clip(hi, 0, W)
        return (cs[hi_c] - cs[lo_c]) / np.maximum(hi_c - lo_c, 1)

    step = smooth(np.abs(wm(idx + 8, idx + 45) - wm(idx - 44, idx - 7)))
    lo, hi = int(0.10 * W), int(0.90 * W)
    score = col * step
    x = lo + int(np.argmax(score[lo:hi]))
    if score[x] < 250 or col[x] < 18 or step[x] < 6:
        return None
    return x / W


def _fallback_split(page, page_aspect):
    """وقتی خط عطف دیده نمی‌شود: برش با میانگین عرض صفحه (از صفحه‌های تکی همین ویدیو یا پیش‌فرض)."""
    h, w = page.shape[:2]
    have_est = page_aspect is not None and 0.5 <= page_aspect <= 1.0
    a = page_aspect if have_est else 0.72
    expected = a * h
    count = w / expected if expected > 0 else 1.0
    mid = w / 2
    both = [("left", [(0, 0), (mid, 0), (mid, h), (0, h)]),
            ("right", [(mid, 0), (w, 0), (w, h), (mid, h)])]
    if have_est:
        if count < 1.65 and count < 1.12:
            return [("single", page)]
        if count >= 1.65:
            sides = both
        else:  # صفحهٔ اصلی + تیکه‌ای از صفحهٔ دیگر: پهن‌ترین بلوک متن، بلوک صفحهٔ اصلی است
            g = cv2.cvtColor(
                page, cv2.COLOR_BGR2GRAY) if page.ndim == 3 else page
            prof = np.convolve((g < 200).mean(axis=0),
                               np.ones(15) / 15, mode="same")
            ink_cols = prof > 0.01
            spans, start = [], None
            for x in range(w + 1):
                on = x < w and ink_cols[x]
                if on and start is None:
                    start = x
                elif not on and start is not None:
                    spans.append((start, x - 1))
                    start = None
            merged = []
            for a_, b_ in spans:
                if merged and a_ - merged[-1][1] < 0.02 * w:
                    merged[-1] = (merged[-1][0], b_)
                else:
                    merged.append((a_, b_))
            main_left = True
            if merged:
                a_, b_ = max(merged, key=lambda s: s[1] - s[0])
                main_left = (a_ + b_) / 2 < w / 2
            cw = expected * 1.01  # کمی داخل صفحهٔ دیگر: متن صفحهٔ اصلی هرگز بریده نشود
            if main_left:
                sides = [("left", [(0, 0), (cw, 0), (cw, h), (0, h)])]
            else:
                sides = [("right", [(w - cw, 0), (w, 0), (w, h), (w - cw, h)])]
    elif w / h >= 1.25:  # بدون تخمین از ویدیو، فقط نمای کاملاً افقی را دو صفحه بگیر
        sides = both
    else:
        return [("single", page)]
    out = []
    for side, quad in sides:
        try:
            out.append((side, warp(page, np.array(quad, dtype=np.float32))))
        except Exception:
            continue
    return out or [("single", page)]


def split_pages(page, page_aspect=None):
    """نمای باز/گسترده را به صفحه‌های منفرد برمی‌گرداند: [(سمت، تصویر)]؛ تیکهٔ صفحهٔ دیگر برش می‌خورد."""
    h, w = page.shape[:2]
    frac = _spine_x(page)
    if frac is None:
        return _fallback_split(page, page_aspect)
    xs = frac * w

    def is_page(f):
        return f >= 0.34 and 0.42 <= (f * w) / h <= 1.08

    left_ok, right_ok = is_page(frac), is_page(1 - frac)
    if left_ok and right_ok:
        b = xs + 0.003 * w  # مرز مشترک کمی داخل صفحهٔ راست: متن صفحهٔ چپ بریده نشود
        sides = [("left", [(0, 0), (b, 0), (b, h), (0, h)]),
                 ("right", [(b, 0), (w, 0), (w, h), (b, h)])]
    elif frac >= 0.70 and left_ok:
        b = xs + 0.010 * w
        sides = [("left", [(0, 0), (b, 0), (b, h), (0, h)])]
    elif frac <= 0.30 and right_ok:
        b = xs - 0.010 * w
        sides = [("right", [(b, 0), (w, 0), (w, h), (b, h)])]
    else:
        return [("single", page)]
    out = []
    for side, quad in sides:
        try:
            out.append((side, warp(page, np.array(quad, dtype=np.float32))))
        except Exception:
            continue
    return out or [("single", page)]


def find_page_quads(frame, combined_q):
    """چهارگوشهٔ صفحه‌های منفرد داخل چهارگوشهٔ ترکیبی؛ فقط صفحه‌هایی که یک سمتشان با نمای ترکیبی یکی است."""
    if combined_q is None or frame is None or frame.size == 0:
        return []
    h0, w0 = frame.shape[:2]
    diag = float(np.hypot(w0, h0))
    cq = order_quad(combined_q)
    s = 800 / w0
    small = cv2.resize(frame, (800, max(1, round(h0 * s)))
                       ) if w0 != 800 else frame.copy()
    H, W = small.shape[:2]
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    blur = cv2.GaussianBlur(g, (0, 0), 8)
    otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    cands = []
    for delta in (15, 35, 55, 75):
        mask = cv2.threshold(blur, min(245, otsu + delta),
                             255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((7, 7), np.uint8))
        cs = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                              cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in sorted(cs, key=cv2.contourArea, reverse=True)[:5]:
            if not (0.15 <= cv2.contourArea(c) / (W * H) <= 0.90):
                continue
            quad = None
            for cand in (c, cv2.convexHull(c)):
                for eps in (0.015, 0.02, 0.03, 0.04):
                    q = cv2.approxPolyDP(
                        cand, eps * cv2.arcLength(cand, True), True)
                    if len(q) == 4 and cv2.isContourConvex(q):
                        quad = q.reshape(4, 2).astype(np.float32) / s
                        break
                if quad is not None:
                    break
            if quad is None:
                continue
            oq = order_quad(quad)
            tl, tr, br, bl = oq
            qw = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
            qh = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
            if qh <= 0 or not (0.40 <= qw / qh <= 1.10):
                continue
            shares_left = (np.linalg.norm(oq[0] - cq[0]) < 0.035 * diag
                           and np.linalg.norm(oq[3] - cq[3]) < 0.035 * diag)
            shares_right = (np.linalg.norm(oq[1] - cq[1]) < 0.035 * diag
                            and np.linalg.norm(oq[2] - cq[2]) < 0.035 * diag)
            if shares_left == shares_right:
                continue
            side = "left" if shares_left else "right"
            center = oq.mean(axis=0)
            if any(sd == side and np.linalg.norm(center - ce) < 0.08 * w0 for sd, ce, _, _ in cands):
                continue
            cands.append((side, center, oq, float(cv2.contourArea(oq))))
    out = []
    for side in ("left", "right"):
        same = [c for c in cands if c[0] == side]
        if same:
            best = max(same, key=lambda c: c[3])
            out.append((side, best[2]))
    out.sort(key=lambda c: c[1].mean(axis=0)[0])
    return out


_easy_reader = None
_tess_langs_cache = {}


def _find_tesseract(cmd_arg):
    if cmd_arg:
        return cmd_arg
    if os.environ.get("TESSERACT_CMD"):
        return os.environ["TESSERACT_CMD"]
    found = shutil.which("tesseract")
    if found:
        return found
    for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
              r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
        if Path(p).exists():
            return p
    return None


def _resolve_tessdata_dir(arg):
    if arg:
        return arg
    if os.environ.get("TESSDATA_DIR"):
        return os.environ["TESSDATA_DIR"]
    local = Path(__file__).resolve().parent / "tessdata"
    if (local / "fas.traineddata").exists() or (local / "eng.traineddata").exists():
        return str(local)
    return None


def _tesseract_langs(exe, td):
    key = (exe, td or "")
    if key not in _tess_langs_cache:
        cmd = [exe, "--list-langs"] + (["--tessdata-dir", td] if td else [])
        r = subprocess.run(cmd, capture_output=True, timeout=60)
        langs = set()
        for line in r.stdout.decode("utf-8", errors="replace").splitlines()[1:]:
            word = line.strip().split("/")[-1]
            if word:
                langs.add(word)
        _tess_langs_cache[key] = langs
    return _tess_langs_cache[key]


def _join_line(words, rtl, bullet_set):
    ordered = sorted(words, key=lambda z: z["left"], reverse=rtl)
    if rtl:  # عبارت‌های لاتین در خط راست‌به‌چپ برعکس می‌شوند؛ ترتيبشان را برگردان
        res, run = [], []

        def flush_run():
            if run:
                res.extend(reversed(run))
                run.clear()

        for w in ordered:
            if all(ord(c) < 128 for c in w["text"]) and any(c.isalnum() for c in w["text"]):
                run.append(w)
            else:
                flush_run()
                res.append(w)
        flush_run()
        ordered = res
    toks = []
    for j, w in enumerate(ordered):
        if j == 0 and len(w["text"]) <= 2 and not any(c.isalnum() for c in w["text"]) \
                and w["text"] in bullet_set:
            toks.append("◆")
        else:
            toks.append(w["text"])
    return " ".join(toks)


def _reconstruct(words, rtl):
    """سطرها مثل منبع می‌مانند؛ خط خالی فقط سر جای پاراگراف/عنوان/آیتم جدید می‌آید."""
    bullet_set = {"@", "©", "®", "%", "*", ">", "•", "●", "■", "◆"}
    kept = [w for w in words
            if not (w["conf"] < 20 and len(w["text"]) <= 2 and not any(c.isalnum() for c in w["text"]))]
    groups = {}
    for w in kept:
        groups.setdefault((w["block"], w["par"], w["line"]), []).append(w)
    lines = []
    for ws in groups.values():
        lines.append({
            "text": _join_line(ws, rtl, bullet_set),
            "center": float(np.mean([w["top"] + w["height"] / 2 for w in ws])),
            "width": max(w["left"] + w["width"] for w in ws) - min(w["left"] for w in ws),
        })
    lines = [ln for ln in sorted(
        lines, key=lambda z: z["center"]) if ln["text"]]
    if not lines:
        return ""
    pitches = [lines[i + 1]["center"] - lines[i]["center"]
               for i in range(len(lines) - 1)]
    med_pitch = float(np.median(pitches)) if pitches else 0.0
    med_width = float(np.median([ln["width"]
                      for ln in lines])) if lines else 0.0

    def starts_unit(text):
        toks = text.split()
        return any(tok.startswith(("فصل", "ضمیمه", "بخش", "مقدمه", "پیوست")) for tok in toks[:2])

    out = []
    for i, ln in enumerate(lines):
        if i > 0 and out and out[-1] != "":
            pitch = ln["center"] - lines[i - 1]["center"]
            prev_short = med_width > 0 and lines[i -
                                                 1]["width"] < 0.62 * med_width
            if starts_unit(ln["text"]) or (med_pitch > 0 and (
                    pitch > 1.45 * med_pitch or (pitch > 1.22 * med_pitch and prev_short))):
                out.append("")
        out.append(ln["text"])
    return "\n".join(out)


def _page_layout(words, rtl, width, height):
    """جای هر سطر روی صفحه (پیکسل): لبه‌ها، مرکز عمودی و اندازهٔ فونت."""
    bullets = {"@", "©", "®", "%", "*", ">", "•", "●", "■", "◆"}
    groups = {}
    for w in words:
        if w["conf"] < 20 and len(w["text"]) <= 2 and not any(c.isalnum() for c in w["text"]):
            continue
        groups.setdefault((w["block"], w["par"], w["line"]), []).append(w)
    lines = []
    for ws in groups.values():
        top = float(np.percentile([w["top"] for w in ws], 20))
        bottom = float(np.percentile([w["top"] + w["height"] for w in ws], 80))
        lines.append({"text": _join_line(ws, rtl, bullets),
                      "left": min(w["left"] for w in ws),
                      "right": max(w["left"] + w["width"] for w in ws),
                      "center": (top + bottom) / 2,
                      # ضریب تقریبی ارتفاع جوهر به اندازهٔ فونت
                      "size": (bottom - top) * 1.25})
    if lines:  # سطرهای متن عادی یک اندازه داشته باشند؛ فقط عنوان/پانویس متفاوت بماند
        body = float(np.median([ln["size"] for ln in lines]))
        for ln in lines:
            if 0.78 * body <= ln["size"] <= 1.22 * body:
                ln["size"] = body
    return {"width": width, "height": height, "rtl": rtl, "lines": lines}


def _write_docx(path, layouts, font, page_mm):
    """هر صفحهٔ منبع یک صفحهٔ Word؛ شکست سطرها همان شکست سطرهای منبع است."""
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt

    doc = Document()
    for n, p in enumerate(layouts):
        sec = doc.sections[0] if n == 0 else doc.add_section(
            WD_SECTION.NEW_PAGE)
        k = Mm(page_mm).pt / p["width"]  # پیکسل -> پوینت
        lines = sorted(p["lines"], key=lambda z: z["center"])
        sec.page_width, sec.page_height = Mm(page_mm), Mm(
            page_mm * p["height"] / p["width"])
        if not lines:
            continue
        L = float(np.percentile([x["left"] for x in lines], 8))
        R = float(np.percentile([x["right"] for x in lines], 92))
        body = float(np.median([x["size"] for x in lines]))
        gaps = [b["center"] - a["center"] for a, b in zip(lines, lines[1:])]
        pitch = float(np.median(gaps)) if gaps else body * 1.6
        top = max(10.0, (lines[0]["center"] - pitch / 2) * k)
        sec.top_margin, sec.bottom_margin = Pt(top), Pt(10)
        sec.left_margin = Pt(max(10.0, L * k - 8))  # کمی جا تا سطر نشکند
        sec.right_margin = Pt(max(10.0, (p["width"] - R) * k))
        sec.header_distance = sec.footer_distance = Pt(0)

        rtl, tol = p["rtl"], 0.04 * (R - L)
        def start_gap(x): return (R - x["right"]) if rtl else (x["left"] - L)
        def end_gap(x): return (x["left"] - L) if rtl else (R - x["right"])
        paras = []
        for x in lines:
            prev = paras[-1][-1] if paras else None
            new = (prev is None or x["center"] - prev["center"] > 1.35 * pitch
                   or end_gap(prev) > 3 * tol or start_gap(x) > tol
                   or (x["size"] > 1.3 * body) != (prev["size"] > 1.3 * body))
            if new:
                paras.append([x])
            else:
                paras[-1].append(x)

        # اندازهٔ متن عادی: از فاصلهٔ سطرها، ولی نه آن‌قدر بزرگ که سطرها بشکنند
        fits = [(x["right"] - x["left"]) * k / (0.52 * len(x["text"])) for x in lines
                if len(x["text"]) > 25 and x["size"] <= 1.3 * body]
        base_pt = min([pitch * k * 0.68] +
                      ([float(np.percentile(fits, 15))] if fits else []))

        def heading(x): return x["size"] / \
            body if x["size"] > 1.3 * body else 1.0
        sec.left_margin = Pt(max(5.0, L * k - 30))

        last_center = None
        for group in paras:
            first = group[0]
            para = doc.add_paragraph()
            fmt = para.paragraph_format
            fmt.space_after = Pt(0)
            extra = 0 if last_center is None else first["center"] - \
                last_center - pitch
            fmt.space_before = Pt(max(0.0, extra * k))
            fmt.line_spacing = Pt(pitch * k * heading(first))
            if rtl:
                para._p.get_or_add_pPr().append(para._p.makeelement(qn("w:bidi"), {}))
            sg, eg = start_gap(first), end_gap(first)
            if len(group) == 1 and sg > tol and abs(sg - eg) < 2 * tol:
                fmt.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                if len(group) > 1:
                    fmt.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                rest = start_gap(group[1]) if len(group) > 1 else 0.0
                base = max(0.0, rest if len(group) > 1 else sg)
                if base > tol:  # در پاراگراف bidi، left_indent یعنی ابتدای سطر
                    fmt.left_indent = Pt(base * k)
                if len(group) > 1 and abs(sg - base) > tol:
                    fmt.first_line_indent = Pt((sg - base) * k)
            size = Pt(int(2 * base_pt * heading(first)) / 2)
            for i, x in enumerate(group):
                run = para.add_run(x["text"])
                run.font.size, run.font.name = size, font
                rpr = run._r.get_or_add_rPr()
                rpr.rFonts.set(qn("w:cs"), font)
                cs = rpr.makeelement(
                    qn("w:szCs"), {qn("w:val"): str(int(size.pt * 2))})
                rpr.append(cs)
                if rtl:
                    rpr.append(rpr.makeelement(qn("w:rtl"), {}))
                if i < len(group) - 1:
                    run.add_break(WD_BREAK.LINE)
            last_center = group[-1]["center"]
    doc.save(str(path))


def _prepare_for_ocr(img):
    """حذف سایه، بزرگ‌نمایی و تیز کردن؛ خروجی: (تصویر، ضریب بزرگ‌نمایی)."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.divide(g, cv2.GaussianBlur(g, (0, 0), 25), scale=255)
    scale = min(3.0, max(1.0, 2400 / g.shape[1]))
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.addWeighted(g, 1.5, cv2.GaussianBlur(g, (0, 0), 2), -0.5, 0), scale


def _apply_rotation(img, angle):
    """چرخش تصویر به زاویهٔ ۰/۹۰/۱۸۰/۲۷۰ درجه."""
    if angle == 0:
        return img
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _osd_rotation(img, exe, td):
    """با Tesseract OSD، زاویهٔ دورانی برای островаDext را برمی‌گرداند (۰، ۹۰، ۱۸۰، ۲۷۰)."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape[:2]
    sc = min(1.0, 1600 / max(h, w))
    if sc < 1.0:
        g = cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", g)
    if not ok:
        return 0
    cmd = [exe, "stdin", "stdout", "--psm", "0"]
    if td:
        cmd += ["--tessdata-dir", td]
    try:
        r = subprocess.run(cmd, input=buf.tobytes(), capture_output=True, timeout=60)
        out = r.stdout.decode("utf-8", errors="replace")
        for line in out.splitlines():
            if line.startswith("Rotate:"):
                return int(line.split(":", 1)[1].strip()) % 360
    except Exception:
        pass
    return 0


def _ocr_tesseract(img, lang, td, exe, layout=None):
    langs = _tesseract_langs(exe, td)
    missing = [x for x in lang.split("+") if x and langs and x not in langs]
    if missing:
        raise RuntimeError(
            f"دادهٔ زبان OCR موجود نیست {missing}؛ fas.traineddata را در tessdata کنار اسکریپت بگذارید")

    def _run(trial_img):
        g = trial_img if trial_img.ndim == 2 else cv2.cvtColor(trial_img, cv2.COLOR_BGR2GRAY)
        big, scale = _prepare_for_ocr(g)
        ok, buf = cv2.imencode(".png", big)
        if not ok:
            raise RuntimeError("کدگذاری تصویر برای OCR ناموفق بود")
        cmd = [exe, "stdin", "stdout", "-l", lang,
               "--psm", "3", "-c", "tessedit_create_tsv=1"]
        if td:
            cmd += ["--tessdata-dir", td]
        r = subprocess.run(cmd, input=buf.tobytes(),
                           capture_output=True, timeout=180)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.decode(
                "utf-8", errors="replace").strip()[:300] or "tesseract ناموفق بود")
        import csv
        import io
        words = []
        for row in csv.DictReader(io.StringIO(r.stdout.decode("utf-8", errors="replace")), delimiter="\t"):
            if row.get("level") != "5":
                continue
            text = (row.get("text") or "").strip()
            if not text:
                continue
            left, top = round(int(row["left"]) /
                              scale), round(int(row["top"]) / scale)
            width, height = round(
                int(row["width"]) / scale), round(int(row["height"]) / scale)
            at_edge = left <= 3 or left + width >= g.shape[1] - 3
            if float(row["conf"]) < 15 or (at_edge and float(row["conf"]) < 70):
                continue  # نویز و تکه‌های صفحهٔ مجاور
            words.append({"text": text, "left": left, "top": top,
                          "width": width, "height": height,
                          "conf": float(row["conf"]), "block": row["block_num"],
                          "par": row["par_num"], "line": row["line_num"]})
        rtl = any(c in lang.split("+") for c in ("fas", "ara", "fa", "ar"))
        text = _reconstruct(words, rtl)
        if layout is not None:
            layout.update(_page_layout(words, rtl, g.shape[1], g.shape[0]))
        conf = float(np.mean([w["conf"] for w in words])) / \
            100.0 if words else None
        return text, conf

    # ۱) تشخیص جهت با OSD و تلاش بر اساس آن
    osd_ang = _osd_rotation(img, exe, td)
    trial = _apply_rotation(img, osd_ang)
    try:
        text, conf = _run(trial)
    except Exception:
        text, conf = "", None

    # ۲) اگر نتیجه ضعیف بود، چهار جهت ۰/۹۰/۱۸۰/۲۷۰ را امتحان کرده بهترین را بگیریم
    need_fallback = (not text or len(text.strip()) < 8
                     or (conf is not None and conf < 0.30))
    if need_fallback:
        best_text, best_conf, best_score = text, conf, \
            len(text or "") + ((conf or 0) * 50)
        for ang in (0, 90, 180, 270):
            if ang == osd_ang:
                continue
            ti = _apply_rotation(img, ang)
            try:
                t, c = _run(ti)
            except Exception:
                continue
            score = len(t or "") + ((c or 0) * 50)
            if score > best_score:
                best_text, best_conf, best_score = t, c, score
        text, conf = best_text, best_conf

    return text, "tesseract", conf


def _ocr_easy(img, lang):
    global _easy_reader
    import easyocr
    langs = [("fa" if c == "fas" else "ar" if c == "ara" else c)
             for c in lang.split("+") if c]
    if _easy_reader is None:
        _easy_reader = easyocr.Reader(langs, gpu=False, verbose=False)
    results = _easy_reader.readtext(img)
    if not results:
        return "", "easyocr", None
    items, heights = [], []
    for bbox, text, prob in results:
        xs = [float(p[0]) for p in bbox]
        ys = [float(p[1]) for p in bbox]
        items.append((sum(ys) / len(ys), sum(xs) / len(xs), text, float(prob)))
        heights.append(max(ys) - min(ys))
    tol = max(10.0, float(np.median(heights)) * 0.6) if heights else 10.0
    rtl = any(c in langs for c in ("fa", "ar"))
    lines = []
    for it in sorted(items, key=lambda z: z[0]):
        for line in lines:
            if abs(it[0] - line[0][0]) <= tol:
                line.append(it)
                break
        else:
            lines.append([it])
    parts = []
    for line in sorted(lines, key=lambda ln: ln[0][0]):
        ordered = sorted(line, key=lambda z: z[1], reverse=rtl)
        parts.append(" ".join(z[2] for z in ordered))
    conf = float(np.mean([z[3] for z in items])) if items else None
    return "\n".join(parts), "easyocr", conf


def ocr_page(img, lang="fas", tessdata_dir=None, tesseract_cmd=None, layout=None):
    """(متن، نام موتور، اطمینان یا None)؛ در نبود موتور RuntimeError می‌دهد."""
    exe = _find_tesseract(tesseract_cmd)
    if exe:
        try:
            return _ocr_tesseract(img, lang, _resolve_tessdata_dir(tessdata_dir), exe, layout)
        except FileNotFoundError as exc:
            raise RuntimeError(f"tesseract پیدا نشد: {exe}") from exc
    try:
        return _ocr_easy(img, lang)
    except Exception as exc:
        raise RuntimeError(
            "هیچ موتور OCR در دسترس نیست؛ Tesseract نصب و fas.traineddata را کنار اسکریپت بگذارید") from exc


def signature(page):
    if page is None or page.size == 0:
        raise ValueError("صفحهٔ خالی")
    g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    h, w = g.shape[:2]
    scale = min(300 / w, 420 / h)  # حفظ نسبت تصویر، بدون کشیدگی
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(g, (nw, nh))
    if nw < 25 or nh < 25:  # adaptiveThreshold به حداقل اندازه نیاز دارد
        resized = cv2.resize(resized, (max(nw, 25), max(nh, 25)))
        nh, nw = resized.shape[:2]
    b = cv2.adaptiveThreshold(resized, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                              cv2.THRESH_BINARY_INV, 25, 12)
    canvas = np.zeros((420, 300), dtype=np.uint8)
    y, x = (420 - nh) // 2, (300 - nw) // 2
    canvas[y:y + nh, x:x + nw] = b
    return cv2.GaussianBlur(canvas, (7, 7), 0)


def similarity(a, b):
    if a is None or b is None or a.size == 0 or b.size == 0:
        return 0.0
    if b.shape != a.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    if np.std(a) < 1e-6 or np.std(b) < 1e-6:  # ثابت (مثل صفحهٔ سفید): همبستگی بی‌معناست
        return 1.0 if np.array_equal(a, b) else 0.0
    h, w = a.shape[:2]
    margin = 10 if min(h, w) > 40 else 0
    templ = b[margin:h - margin, margin:w - margin] if margin else b
    result = cv2.matchTemplate(a, templ, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    corr = float(max_val) if math.isfinite(float(max_val)) else 0.0
    patch = a[max_loc[1]:max_loc[1] + templ.shape[0],
              max_loc[0]:max_loc[0] + templ.shape[1]]
    ink_a, ink_b = patch > 60, templ > 60
    na, nb = int(np.count_nonzero(ink_a)), int(np.count_nonzero(ink_b))
    if na == 0 and nb == 0:
        dice = 1.0
    elif na == 0 or nb == 0:
        dice = 0.0
    else:
        dice = 2.0 * int(np.count_nonzero(ink_a & ink_b)) / (na + nb)
    # هر دو معیار باید بالا باشند: همبستگیِ صرف روی صفحات کم‌متن گمراه‌کننده است
    return float(max(0.0, min(corr, dice)))


def main():
    try:  # چاپ فارسی روی pipe ویندوز (cp1252) کرش می‌کند
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("-o", "--out", default="output")
    ap.add_argument("--motion", type=float, default=2.0,
                    help="آستانه حرکت (درصد پیکسل تغییرکرده)")
    ap.add_argument("--stable", type=float, default=0.6,
                    help="حداقل ثانیه‌ی ثبات")
    ap.add_argument("--blur", type=float, default=60, help="آستانه تاری")
    ap.add_argument("--dup", type=float, default=0.90, help="آستانه تکرار")
    ap.add_argument("--debounce", type=int, default=2,
                    help="تعداد نمونهٔ متحرکِ پیاپی برای پایان سکمنت (نمونه ≈ ۰٫۱ ثانیه)")
    ap.add_argument("--rtl", action="store_true",
                    help="ترتیب راست‌به‌چپ صفحاتِ نمای باز (کتاب‌های فارسی/عربی)")
    ap.add_argument("--ocr", action=argparse.BooleanOptionalAction, default=True,
                    help="استخراج متن صفحات با OCR (پیش‌فرض روشن؛ --no-ocr برای خاموش‌کردن)")
    ap.add_argument("--ocr-lang", default="fas+eng",
                    help="زبان OCR برای Tesseract؛ fas+eng اگر کتاب اصطلاح لاتini دارد")
    ap.add_argument("--tessdata-dir", default=None,
                    help="پوشه داده‌های Tesseract (پیش‌فرض: tessdata کنار اسکریپت اگر موجود باشد)")
    ap.add_argument("--tesseract-cmd", default=None,
                    help="مسیر دستی tesseract.exe")
    ap.add_argument("--font", default="B Nazanin",
                    help="نام فونت book.docx (نزدیک‌ترین فونت به کتاب)")
    ap.add_argument("--page-width", type=float, default=165,
                    help="عرض صفحهٔ کتاب به میلی‌متر")
    a = ap.parse_args()
    if a.debounce < 1:
        ap.error("--debounce باید حداقل ۱ باشد")

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit("ویدئو باز نشد")
    try:
        fps_raw = cap.get(cv2.CAP_PROP_FPS)
        fps = float(fps_raw) if fps_raw and math.isfinite(
            float(fps_raw)) and float(fps_raw) > 0 else 30.0
        step = max(1, round(fps / 10))
        out = Path(a.out)
        try:
            for d in ("pages", "duplicates"):
                (out / d).mkdir(parents=True, exist_ok=True)
            nonempty = [d for d in ("pages", "duplicates")
                        if any((out / d).iterdir())]
            if (out / "report.json").exists():
                nonempty.append("report.json")
            if (out / "book.txt").exists():
                nonempty.append("book.txt")
            if (out / "book.docx").exists():
                nonempty.append("book.docx")
        except OSError as exc:
            sys.exit(f"ساخت/بررسی پوشهٔ خروجی نشد: {exc}")
        if nonempty:
            sys.exit(
                f"پوشهٔ خروجی خالی نیست ({', '.join(nonempty)})؛ برای هر پرونده پوشه‌ی جدید بدهید")

        pages, dups, errors = [], [], []
        # (شماره صفحه، امضا، نسبت جوهر) فقط صفحات واقعیِ غیرسفید و warp‌شده
        refs = []
        # نسبت عرض/ارتفاع صفحه‌های تکیِ همین ویدیو (برای fallback برش)
        aspect_samples = []
        # شماره صفحه -> متن OCR (فقط صفحه‌های قبول‌شده، برای book.txt)
        texts = {}
        ocr_state = {"engine": None}
        layouts = {}  # فایل متن -> چیدمان صفحه (برای book.docx)

        def build_report():
            events = sorted([*pages, *dups], key=lambda r: r["stable"][0])
            gaps = []
            if len(events) >= 2:
                ds = [float(q["stable"][0] - p["stable"][1])
                      for p, q in zip(events, events[1:])]
                limit = max(3.0, 2.5 * float(np.median(ds))
                            ) if len(ds) >= 3 else 3.0
                for p, x in zip(events, ds):
                    if x > limit:
                        gaps.append({"after_page": p.get("page", p.get("duplicate_of")),
                                     "after_file": p["file"], "seconds": round(x, 1)})
            return {"video": a.video, "pages": pages, "duplicates": dups,
                    "possible_missed": gaps, "errors": errors,
                    "ocr": {"enabled": bool(a.ocr), "lang": a.ocr_lang, "engine": ocr_state["engine"]},
                    "needs_review": [p["page"] for p in pages if p["flags"]],
                    "needs_review_duplicates": [d["file"] for d in dups if d["flags"]]}

        def flush_report():
            (out / "report.json").write_text(
                json.dumps(build_report(), ensure_ascii=False, indent=2), encoding="utf-8")
            if a.ocr:
                parts = [texts.get(p["page"], "") for p in pages]
                found = [layouts.get(p.get("text_file")) for p in pages]
                found = [x for x in found if x]
                (out / "book.txt").write_text(
                    ("\n".join(parts) + "\n") if parts else "", encoding="utf-8")

        def run_ocr(img, rel_file):
            layout = {}
            text, engine, conf = ocr_page(
                img, a.ocr_lang, a.tessdata_dir, a.tesseract_cmd, layout)
            txt_rel = Path(rel_file).with_suffix(".txt").as_posix()
            txt_path = out / txt_rel
            txt_path.parent.mkdir(parents=True, exist_ok=True)
            txt_path.write_text((text + "\n") if text.strip()
                                else "", encoding="utf-8")
            ocr_state["engine"] = engine
            if layout:
                layouts[txt_rel] = layout
            return txt_rel, conf, text

        def finish(end):
            if best is None or seg_start is None or seg_last is None:
                return
            if seg_last - seg_start < a.stable:
                return
            score, frame, t = best
            try:
                quad = find_quad(frame)
                base_flags = []
                warped = quad is not None
                if quad is None:
                    base_flags.append("no_boundary")
                    warped = False
                    subpages = [("single", deskew(frame, max_angle=25.0))]
                else:
                    subpages = []
                    for side, pq in find_page_quads(frame, quad):
                        try:
                            subpages.append((side, warp(frame, pq)))
                        except Exception:
                            continue
                    if not subpages:
                        try:
                            spread = deskew(warp(frame, quad), max_angle=15.0)
                        except Exception:
                            base_flags.append("warp_failed")
                            warped = False
                            subpages = [
                                ("single", deskew(frame, max_angle=25.0))]
                        else:
                            est = float(np.median(aspect_samples)
                                        ) if aspect_samples else None
                            subpages = split_pages(spread, est)
                            if len(subpages) == 1 and subpages[0][0] == "single":
                                r = spread.shape[1] / spread.shape[0]
                                if 0.5 <= r <= 1.0:
                                    aspect_samples.append(float(r))
                    if a.rtl and len(subpages) > 1:
                        subpages.reverse()
                for side, raw_page in subpages:
                    try:
                        page = deskew(
                            raw_page, max_angle=10.0) if warped else raw_page
                        flags = list(base_flags)
                        page_score = sharpness(page)
                        if page_score < a.blur:
                            flags.append("blurry")
                        g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
                        if g.mean() < 80:
                            flags.append("dark")
                        if (g >= 250).mean() > 0.50:
                            flags.append("glare_or_overexposed")
                        sig = signature(page)
                        ink = float((sig > 60).mean())
                        if ink < 0.005:
                            flags.append("blank")
                        matched_page, matched_score = None, -1.0
                        if "blank" not in flags:
                            for ref_page, ref_sig, ref_ink in refs:
                                if abs(ref_ink - ink) > 0.05:
                                    continue
                                s = similarity(ref_sig, sig)
                                if s > matched_score:
                                    matched_page, matched_score = ref_page, s
                        rec = {"time_sec": round(t, 2), "stable": [round(seg_start, 2), round(end, 2)],
                               "sharpness": round(page_score, 1), "flags": flags, "part": side}
                        if matched_page is not None and matched_score > a.dup:
                            rec["duplicate_of"] = matched_page
                            rec["similarity"] = round(matched_score, 3)
                            rec["file"] = f"duplicates/{len(dups)+1:04}_of_page_{matched_page:04}.jpg"
                            save(out / rec["file"], page)
                            if a.ocr:
                                try:
                                    txt_rel, conf, _txt = run_ocr(
                                        page, rec["file"])
                                    rec["text_file"] = txt_rel
                                    if conf is not None:
                                        rec["ocr_confidence"] = round(conf, 3)
                                except Exception as exc:
                                    flags.append("ocr_failed")
                                    rec["ocr_error"] = str(exc)[:200]
                                    print(
                                        f"هشدار: OCR در t={t:.2f} ناموفق بود: {exc}", file=sys.stderr)
                            dups.append(rec)
                        else:
                            if matched_page is not None:
                                rec["best_match_similarity"] = round(
                                    matched_score, 3)
                            rec = {"page": len(
                                pages) + 1, "file": f"pages/{len(pages)+1:04}.jpg", **rec}
                            save(out / rec["file"], page)
                            if a.ocr:
                                try:
                                    txt_rel, conf, txt = run_ocr(
                                        page, rec["file"])
                                    rec["text_file"] = txt_rel
                                    if conf is not None:
                                        rec["ocr_confidence"] = round(conf, 3)
                                    texts[rec["page"]] = txt
                                except Exception as exc:
                                    flags.append("ocr_failed")
                                    rec["ocr_error"] = str(exc)[:200]
                                    print(
                                        f"هشدار: OCR در t={t:.2f} ناموفق بود: {exc}", file=sys.stderr)
                            pages.append(rec)
                            if warped and "blank" not in flags:
                                refs.append((rec["page"], sig, ink))
                    except Exception as exc:
                        errors.append({"time_sec": round(t, 2), "part": side,
                                       "error": f"{type(exc).__name__}: {exc}"})
                        print(
                            f"هشدار: صفحه ({side}) در t={t:.2f} رد شد: {exc}", file=sys.stderr)
                    try:
                        flush_report()
                    except OSError as exc:
                        print(
                            f"هشدار: نوشتن موقت report.json ناموفق بود: {exc}", file=sys.stderr)
            except Exception as exc:
                errors.append({"time_sec": round(t, 2),
                              "error": f"{type(exc).__name__}: {exc}"})
                print(
                    f"هشدار: صفحه در t={t:.2f} رد شد: {exc}", file=sys.stderr)

        ref_g = None
        best = None
        seg_start = seg_last = None
        seg_count = moving_streak = 0
        use_msec, t_origin, last_t = None, None, 0.0
        i = 0
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                if use_msec is None:
                    use_msec = bool(pos_ms and math.isfinite(
                        float(pos_ms)) and float(pos_ms) > 0)
                t_raw = float(
                    pos_ms) / 1000.0 if (use_msec and pos_ms and math.isfinite(float(pos_ms))) else i / fps
                if t_origin is None:
                    t_origin = t_raw
                t = max(t_raw - t_origin, last_t)
                last_t = t
                try:
                    g = small_gray(frame)
                except (cv2.error, ValueError) as exc:
                    print(
                        f"هشدار: نمونه در t={t:.2f} رد شد: {exc}", file=sys.stderr)
                    g = None
                if g is not None:
                    if ref_g is not None and g.shape != ref_g.shape:
                        finish(seg_last)
                        ref_g, best = None, None
                        seg_start = seg_last = None
                        seg_count = moving_streak = 0
                    if ref_g is None:
                        ref_g, seg_start, seg_last = g, t, t
                        seg_count, moving_streak = 1, 0
                        try:
                            best = (sharpness(frame), frame.copy(), t)
                        except (cv2.error, ValueError):
                            best = ((0.0), frame.copy(), t)
                    else:
                        diff_ref = (cv2.absdiff(g, ref_g) > 25).mean() * 100
                        # فقط اختلاف با لنگر: حرکت آهسته/رانش تجمعی را هم می‌گیرد
                        # و فریمِ برگشته به صحنهٔ لنگر را (پس از یک لرزش) متحرک حساب نمی‌کند
                        if diff_ref > a.motion:
                            moving_streak += 1
                            if moving_streak >= a.debounce:
                                finish(seg_last)
                                ref_g, best = None, None
                                seg_start = seg_last = None
                                seg_count = moving_streak = 0
                        else:
                            moving_streak = 0
                            seg_count += 1
                            seg_last = t
                            try:
                                s = sharpness(frame)
                            except (cv2.error, ValueError):
                                s = 0.0
                            if best is None or s > best[0]:
                                best = (s, frame.copy(), t)
            i += 1
        finish(seg_last)
        try:
            flush_report()
        except OSError as exc:
            print(f"نوشتن report.json نشد: {exc}", file=sys.stderr)
            sys.exit(1)
    finally:
        cap.release()

    report = build_report()
    found = [layouts.get(p.get("text_file")) for p in pages]
    found = [x for x in found if x]
    if found:
        try:
            _write_docx(Path(a.out) / "book.docx", found, a.font, a.page_width)
            print(f"فایل Word: {Path(a.out) / 'book.docx'}")
        except ImportError:
            print("برای خروجی Word اجرا کنید: pip install python-docx",
                  file=sys.stderr)
    print(
        f"صفحات: {len(pages)} | تکراری: {len(dups)} | نیازمند بررسی: {len(report['needs_review'])}")
    if a.ocr:
        print(f"متن استخراج‌شده: {out / 'book.txt'}")
    if errors:
        print(
            f"خطاهای هنگام پردازش صفحات: {len(errors)} (جزئیات در report.json)")


if __name__ == "__main__":
    main()
