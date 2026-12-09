"""Snippet mode: lyrics recognition (and later rendering) for short song clips.

Recognition: Demucs separates the vocals, faster-whisper finds every word
with its start/end time. Results are cached per track, together with the
user's text edits.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time

import engine as E

SNIP_DIR = os.path.join(E.CACHE_DIR, "snippets")
WHISPER_MODEL = "large-v3"
RECOG_VERSION = 7   # bump when recognition changes: older results are redone

_model = None
_model_lock = threading.Lock()

# CTC models that place every letter in time (forced alignment), per language
ALIGN_MODELS = {"ru": "jonatasgrosman/wav2vec2-large-xlsr-53-russian"}
_aligner = None
_aligner_lock = threading.Lock()


def track_dir(path):
    p = E.resolve(path)
    st = os.stat(p)
    key = "%s|%d|%f" % (os.path.abspath(p).lower(), st.st_size, st.st_mtime)
    d = os.path.join(SNIP_DIR, hashlib.md5(key.encode("utf8")).hexdigest())
    os.makedirs(d, exist_ok=True)
    return d


def load_lyrics(path):
    """Saved lyrics for a track (user edits win over the recognition), or None.
    Results of an older recognition version count as missing."""
    d = track_dir(path)
    for name in ("lyrics_edited.json", "lyrics.json"):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            with open(p, encoding="utf8") as fh:
                data = json.load(fh)
            if data.get("version") == RECOG_VERSION:
                return data
    return None


def save_lyrics(path, lyrics):
    lyrics = dict(lyrics, version=RECOG_VERSION)
    p = os.path.join(track_dir(path), "lyrics_edited.json")
    with open(p + ".tmp", "w", encoding="utf8") as fh:
        json.dump(lyrics, fh, ensure_ascii=False)
    os.replace(p + ".tmp", p)


def forget_lyrics(path):
    """Drop the recognition and the edits so the track is recognized again."""
    d = track_dir(path)
    for name in ("lyrics_edited.json", "lyrics.json"):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            os.replace(p, p + ".old")


def reset_lyrics(path):
    p = os.path.join(track_dir(path), "lyrics_edited.json")
    if os.path.isfile(p):
        os.remove(p)
    return load_lyrics(path)


def check_tools():
    missing = []
    for mod in ("torch", "demucs", "faster_whisper"):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    return missing


def separate_vocals(path, out_dir, progress=None, cancel=None):
    """Demucs (two stems) on the GPU if there is one. Returns the vocals wav path."""
    vocals = os.path.join(out_dir, "vocals.wav")
    if os.path.isfile(vocals):
        return vocals
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    work = os.path.join(out_dir, "demucs")
    cmd = [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-d", dev,
           "--filename", "{stem}.{ext}", "-o", work, E.resolve(path)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env,
                            creationflags=E.NO_WINDOW)
    buf = b""
    tail = []
    while True:
        ch = proc.stderr.read(64)
        if not ch:
            break
        if cancel is not None and cancel.is_set():
            proc.kill()
            raise RuntimeError("Отменено")
        buf += ch
        parts = re.split(rb"[\r\n]", buf)
        buf = parts[-1]
        for line in parts[:-1]:
            s = line.decode("utf8", "replace")
            tail = (tail + [s])[-20:]
            m = re.search(r"(\d+)%\|", s)
            if m and progress:
                progress(int(m.group(1)) / 100.0)
    proc.wait()
    found = os.path.join(work, "htdemucs", "vocals.wav")
    if proc.returncode != 0 or not os.path.isfile(found):
        raise RuntimeError("Не удалось отделить голос:\n" + "\n".join(tail[-6:]))
    os.replace(found, vocals)
    return vocals


def get_model(progress=None):
    global _model
    with _model_lock:
        if _model is None:
            from faster_whisper import WhisperModel
            import torch
            if torch.cuda.is_available():
                _model = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
            else:
                _model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        return _model


# Phrases Whisper tends to invent on music without voice (it learned them from subtitles)
HALLUCINATIONS = re.compile(
    r"субтитр|продолжение следует|подпис(ыв|ч|ь)|спасибо за просмотр|редактор|корректор|"
    r"dimatorzok|amara\.org|thanks for watching|subtitles by|ставьте лайк|до новых встреч",
    re.IGNORECASE)
# ...and short phrases it puts on a pause when they are all there is in the piece
LONE_HALLUCINATIONS = re.compile(r"^\W*(спасибо|спасибо за внимание|пока|ну что ж|музыка|аплодисменты)\W*$", re.IGNORECASE)


def vocal_energy(vocals):
    """dB envelope of the vocal stem, 20 ms steps, and the level counted as 'no voice'."""
    import numpy as np
    from faster_whisper import decode_audio
    a = decode_audio(vocals, sampling_rate=16000)
    hop = 320
    n = len(a) // hop
    rms = np.sqrt(np.mean(a[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    return db, float(np.percentile(db, 95) - 38)


def transcribe(vocals, duration, language=None, progress=None, cancel=None):
    """No voice-activity filter: it throws away singing mixed with backing vocals or a crowd.
    Invented phrases on silent parts are removed afterwards instead."""
    import numpy as np
    model = get_model()
    db, quiet = vocal_energy(vocals)
    segs, info = model.transcribe(vocals, language=language or None, word_timestamps=True,
                                  vad_filter=False, beam_size=5, condition_on_previous_text=False)
    lines = []
    for s in segs:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Отменено")
        if progress and duration:
            progress(min(0.999, s.end / duration))
        if HALLUCINATIONS.search(s.text or ""):
            continue
        if s.no_speech_prob > 0.6 and s.avg_logprob < -0.8:
            continue
        words = []
        for w in s.words or []:
            if not w.word.strip():
                continue
            a, b = int(w.start / 0.02), max(int(w.start / 0.02) + 1, int(w.end / 0.02))
            seg_db = db[a:b]
            if seg_db.size and np.max(seg_db) < quiet:      # nothing on the vocal track here
                continue
            words.append({"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3), "p": round(w.probability, 2)})
        if words:
            lines.append({"words": words})
    return {"language": info.language, "lines": lines}


def _norm(w):
    return re.sub(r"[^\wё]", "", w.lower().replace("ё", "е"))


def _too_long(w):
    """A word held far longer than its letters need: usually Whisper glued a
    backing vocal or a pause onto it."""
    return (w["e"] - w["s"]) > max(0.8, 0.13 * len(w["w"]) + 0.35)


def second_pass(model, lines, mix_path, lang, cancel=None):
    """Re-listen to suspicious places (stretched words) on the full mix, phrase by
    phrase. Whisper then hears backing vocals as their own lines and puts the
    lead words where they really are."""
    import difflib
    from faster_whisper import decode_audio
    sus = [i for i, ln in enumerate(lines) if any(_too_long(w) for w in ln["words"])]
    if not sus:
        return lines
    audio = decode_audio(mix_path, sampling_rate=16000)
    # windows of whole lines: the suspicious line and the next one, merged when they touch
    groups = []
    for i in sus:
        g = [i] + ([i + 1] if i + 1 < len(lines) else [])
        if groups and g[0] <= groups[-1][-1] + 1 and lines[g[-1]]["words"][-1]["e"] - lines[groups[-1][0]]["words"][0]["s"] < 16:
            groups[-1] = sorted(set(groups[-1] + g))
        else:
            groups.append(g)
    replace = {}
    for g in groups:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Отменено")
        old = [w for i in g for w in lines[i]["words"]]
        s0 = max(0.0, old[0]["s"] - 0.4)
        s1 = old[-1]["e"] + 0.4
        if g[-1] + 1 < len(lines):
            s1 = min(s1, lines[g[-1] + 1]["words"][0]["s"] - 0.05)
        chunk = audio[int(s0 * 16000):int(s1 * 16000)]
        segs, _ = model.transcribe(chunk, language=lang, word_timestamps=True, vad_filter=False,
                                   beam_size=5, condition_on_previous_text=False)
        new_lines = []
        for sg in segs:
            if HALLUCINATIONS.search(sg.text or ""):
                continue
            ws = [{"w": w.word.strip(), "s": round(w.start + s0, 3), "e": round(w.end + s0, 3), "p": round(w.probability, 2)}
                  for w in (sg.words or []) if w.word.strip() and w.probability > 0.2]
            if ws:
                new_lines.append({"words": ws})
        a = [_norm(w["w"]) for w in old]
        b = [_norm(w["w"]) for ln in new_lines for w in ln["words"]]
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        matched_b = set()
        for blk in sm.get_matching_blocks():
            matched_b.update(range(blk.b, blk.b + blk.size))
        if not new_lines or len(matched_b) < 0.7 * len(a):
            continue        # the second listen is worse: keep the first one
        k = 0
        for ln in new_lines:
            n = len(ln["words"])
            if not any(j in matched_b for j in range(k, k + n)):
                ln["backing"] = True
            k += n
        replace[g[0]] = (g, new_lines)
    out, skip = [], set()
    for i, ln in enumerate(lines):
        if i in skip:
            continue
        if i in replace:
            g, nl = replace[i]
            out.extend(nl)
            skip.update(g)
        else:
            out.append(ln)
    out.sort(key=lambda ln: ln["words"][0]["s"])
    return out


def get_aligner(lang):
    global _aligner
    name = ALIGN_MODELS.get(lang)
    if not name:
        return None
    with _aligner_lock:
        if _aligner is None or _aligner[0] != name:
            import torch
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
            proc = Wav2Vec2Processor.from_pretrained(name)
            model = Wav2Vec2ForCTC.from_pretrained(name).eval()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            model = model.to(dev)
            if dev == "cuda":
                model = model.half()
            _aligner = (name, proc, model, dev)
        return _aligner


def _ctc_align(al, chunk, words):
    """Place the letters of `words` in `chunk` (16 kHz) with the CTC model.
    Returns ({word index: (start, end) in s from chunk start}, confidence 0..1) or None."""
    import numpy as np
    import torch
    import torchaudio.functional as AF
    _, proc, model, dev = al
    vocab = proc.tokenizer.get_vocab()
    blank = vocab[proc.tokenizer.pad_token]
    sep = vocab.get("|")
    targets, owner = [], []
    for k, w in enumerate(words):
        chars = [c for c in w.lower() if c in vocab and c != "|"]
        if not chars:
            continue
        if targets and sep is not None:
            targets.append(sep); owner.append(-1)
        for c in chars:
            targets.append(vocab[c]); owner.append(k)
    if not targets or len(chunk) < 1600:
        return None
    with torch.inference_mode():
        x = proc(chunk, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
        if dev == "cuda":
            x = x.half()
        em = torch.log_softmax(model(x).logits.float(), dim=-1)
    frames = em.shape[1]
    if frames < len(targets) * 1.05:
        return None
    try:
        ali, scores = AF.forced_align(em, torch.tensor([targets], dtype=torch.int32, device=em.device), blank=blank)
    except Exception:
        return None
    spans = AF.merge_tokens(ali[0].cpu(), scores[0].exp().cpu(), blank=blank)
    if len(spans) != len(targets):
        return None
    step = (len(chunk) / 16000.0) / frames
    times = {}
    for sp, k in zip(spans, owner):
        if k < 0:
            continue
        st, en = sp.start * step, sp.end * step
        times[k] = (min(times[k][0], st), max(times[k][1], en)) if k in times else (st, en)
    return times, float(np.mean([sp.score for sp in spans]))


def align_lines(vocals, lines, lang, progress=None, cancel=None, only=None):
    """Forced alignment: for every line the CTC model finds where each letter of
    the (already known) text sounds, so a word lights up when it is sung.
    Whisper only knows word times roughly. Returns False if there is no model
    for the language."""
    try:
        al = get_aligner(lang)
    except Exception:
        return False
    if not al or not lines:
        return False
    from faster_whisper import decode_audio
    audio = decode_audio(vocals, sampling_rate=16000)
    total = len(audio) / 16000.0
    for i, ln in enumerate(lines):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Отменено")
        if progress:
            progress(i / len(lines))
        if only is not None and id(ln) not in only:
            continue
        ws = ln["words"]
        prev_e = lines[i - 1]["words"][-1]["e"] if i else 0.0
        next_s = lines[i + 1]["words"][0]["s"] if i + 1 < len(lines) else total
        # Whisper tends to start lines early, rarely late: look a little before its start,
        # never into the previous line (a short first word would latch onto that sound)
        a0 = max(0.0, prev_e + 0.02, ws[0]["s"] - 0.35)
        if a0 >= ws[0]["e"]:
            a0 = max(0.0, ws[0]["s"] - 0.1)
        a1 = min(total, max(ws[-1]["e"] + 0.2, min(next_s + 0.1, ws[-1]["e"] + 1.2)))
        r = _ctc_align(al, audio[int(a0 * 16000):int(a1 * 16000)], [w["w"] for w in ws])
        if r is None:
            continue
        times, conf = r
        if conf < 0.05:          # the aligner is lost (heavy effects / crowd): keep Whisper's times
            continue
        for k, (st, en) in times.items():
            ws[k]["s"], ws[k]["e"] = round(a0 + st, 3), round(a0 + max(en, st + 0.08), 3)
        snap_detached_start(ws)
    return True


def snap_detached_start(ws):
    """The first word(s) left far ahead of the rest latched onto a breath, a shout or
    a humming before the line: put them right before the word that follows."""
    k = -1
    for j in range(min(2, len(ws) - 1)):     # one or two words; a longer piece is a real pause
        if (j + 1) * 2 > len(ws):
            break
        if ws[j + 1]["s"] - ws[j]["e"] > (0.5 if j == 0 else 1.0):
            k = j
    if k < 0:
        return
    t = ws[k + 1]["s"] - 0.02
    for j in range(k, -1, -1):
        ws[j]["e"] = round(t, 3)
        ws[j]["s"] = round(t - (0.12 + 0.06 * len(ws[j]["w"])), 3)
        t = ws[j]["s"] - 0.02


# a sung vowel with no words: "о-о-о", "Ааааа", "у-у"
_VOCALISE = re.compile(r"^(?:[оауэиыеяюё]+[-\s]*)+$|^(.)\1{2,}$", re.IGNORECASE)


def _is_vocalise(text):
    toks = [t for t in re.split(r"[\s,.!?…]+", text.lower()) if t]
    return not toks or all(_VOCALISE.match(t) and (len(t) > 1 or len(toks) > 2) for t in toks)


def voiced_gaps(lines, db, min_voiced=0.5):
    """Stretches where the vocal track sounds but no word was found: (start, end) in s."""
    import numpy as np
    act = db > np.percentile(db, 95) - 26
    cov = np.zeros_like(act)
    for ln in lines:
        for w in ln["words"]:
            cov[max(0, int((w["s"] - 0.25) / 0.02)):int((w["e"] + 0.25) / 0.02)] = True
    idx = np.where(act & ~cov)[0]
    gaps = []
    for i in idx:
        if gaps and i - gaps[-1][1] <= 20:
            gaps[-1][1] = i
            gaps[-1][2] += 1
        else:
            gaps.append([i, i, 1])
    return [(a * 0.02, (b + 1) * 0.02) for a, b, n in gaps if n * 0.02 >= min_voiced]


def fill_gaps(model, lines, vocals, mix_path, lang, cancel=None, progress=None):
    """Whisper drops repeats of a line (a chorus line sung twice in a row) and lines
    under backing vocals. Every place where the voice sounds but there are no words
    is listened to again, together with the line before it for context, on the
    vocal track and on the full mix. A found line is kept only if the letter model
    confirms it is really sung there (Whisper invents subtitles credits on humming)."""
    from faster_whisper import decode_audio
    try:
        al = get_aligner(lang)
    except Exception:
        al = None
    db, _ = vocal_energy(vocals)
    voc = decode_audio(vocals, sampling_rate=16000)
    mix = decode_audio(mix_path, sampling_rate=16000)
    total = len(voc) / 16000.0
    gaps = voiced_gaps(lines, db)
    added, moved = [], []
    for gi, (g0, g1) in enumerate(gaps):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Отменено")
        if progress:
            progress(gi / max(1, len(gaps)))
        prev = [ln for ln in lines if ln["words"][-1]["e"] <= g0 + 0.3]
        nxt = [ln for ln in lines if ln["words"][0]["s"] >= g1 - 0.3]
        lo = prev[-1]["words"][-1]["e"] - 0.05 if prev else 0.0
        hi = nxt[0]["words"][0]["s"] + 0.1 if nxt else total
        s0 = max(0.0, g0 - 0.5)
        if prev and g0 - prev[-1]["words"][-1]["e"] < 2.0 and g1 - prev[-1]["words"][0]["s"] < 26:
            s0 = max(0.0, prev[-1]["words"][0]["s"] - 0.3)      # the line before: context
        s1 = min(total, g1 + 0.6, s0 + 29)
        best = None
        for au in (voc, mix):
            segs, _ = model.transcribe(au[int(s0 * 16000):int(s1 * 16000)], language=lang, word_timestamps=True,
                                       vad_filter=False, beam_size=5, condition_on_previous_text=False)
            cand = []
            for sg in segs:
                if HALLUCINATIONS.search(sg.text or ""):
                    continue
                ws = [{"w": w.word.strip(), "s": round(w.start + s0, 3), "e": round(w.end + s0, 3), "p": round(w.probability, 2)}
                      for w in (sg.words or []) if w.word.strip()]
                ws = [w for w in ws if w["s"] >= lo and w["e"] <= hi and w["e"] > g0 - 0.3 and w["s"] < g1 + 0.3]
                txt = " ".join(w["w"] for w in ws)
                if not ws or _is_vocalise(txt) or LONE_HALLUCINATIONS.match(txt):
                    continue
                if al is not None:
                    a0, a1 = max(lo, ws[0]["s"] - 0.3), min(hi, ws[-1]["e"] + 0.3)
                    r = _ctc_align(al, voc[int(a0 * 16000):int(a1 * 16000)], [w["w"] for w in ws])
                    score = r[1] if r else 0.0
                    ok = score >= 0.2
                else:
                    score = sg.avg_logprob
                    ok = sg.avg_logprob > -0.5 and sg.no_speech_prob < 0.5 and \
                        sum(w["p"] for w in ws) / len(ws) > 0.5
                if ok:
                    cand.append((score, ws))
            if cand and (best is None or sum(c[0] for c in cand) / len(cand) > best[0]):
                best = (sum(c[0] for c in cand) / len(cand), [ws for _, ws in cand])
        if best:
            for ws in best[1]:
                m = _merge_into_neighbour(ws, prev[-1] if prev else None, nxt[0] if nxt else None)
                if m is None:
                    added.append({"words": ws})
                elif m is not True:
                    moved.append(m)
    if added or moved:
        lines = sorted(lines + added, key=lambda ln: ln["words"][0]["s"])
        if al is not None:
            align_lines(vocals, lines, lang, cancel=cancel, only={id(ln) for ln in added + moved})
    return lines


def _merge_into_neighbour(ws, prev, nxt):
    """A found piece that is really the start of the next line (or the end of the
    previous one) placed wrong by Whisper: move those words there instead of
    adding a duplicate. A whole line sung again is a repeat and stays.
    Returns None (a new line), the line that got the words, or True (dropped)."""
    new = [_norm(w["w"]) for w in ws]
    k = len(new)
    if nxt is not None:
        nw = nxt["words"]
        if k < len(nw) and [_norm(w["w"]) for w in nw[:k]] == new and nw[0]["s"] - ws[-1]["e"] < 1.5:
            for w, f in zip(nw[:k], ws):
                w["s"], w["e"] = f["s"], f["e"]
            return nxt          # to be aligned again from its real start
    if prev is not None:
        pw = prev["words"]
        if k < len(pw) and [_norm(w["w"]) for w in pw[-k:]] == new and ws[0]["s"] - pw[-1]["e"] < 0.6:
            return True
    return None


def drop_duplicate_lines(lines):
    """Whisper sometimes gives the start of a line twice: once alone and once with
    the rest ("А ведь тогда" + "А ведь тогда нам даже..."). Keep the full one."""
    def covered_by(ln, other):
        k = len(ln["words"])
        return other is not ln and len(other["words"]) > k and             abs(other["words"][0]["s"] - ln["words"][0]["s"]) < 1.5 and             [_norm(w["w"]) for w in other["words"][:k]] == [_norm(w["w"]) for w in ln["words"]]
    return [ln for i, ln in enumerate(lines)
            if not any(covered_by(ln, o) for o in lines[max(0, i - 2):i + 3])]


def refine_onsets(lines, vocals):
    """The letter model marks a word a little before the voice really starts it when
    there is a breath or a tiny pause in front. If the voice dips right after the
    marked start and then rises, the word starts at the rise."""
    import numpy as np
    from faster_whisper import decode_audio
    a = decode_audio(vocals, sampling_rate=16000)
    hop = 160                                       # 10 ms
    n = len(a) // hop
    db = 20 * np.log10(np.sqrt(np.mean(a[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12))
    db = np.convolve(db, np.ones(3) / 3, mode="same")
    moved = 0
    for ln in lines:
        ws = ln["words"]
        for k, w in enumerate(ws):
            i0 = int(w["s"] / 0.01)
            i1 = min(n - 1, int(min(w["s"] + 0.2, w["e"] - 0.06) / 0.01))
            if i1 - i0 < 4:
                continue
            seg = db[i0:i1 + 1]
            j = int(np.argmin(seg))
            peak_after = float(seg[j:].max())
            # a real dip: clearly quieter than where the word was marked and than what follows
            if 2 <= j <= 12 and seg[0] - seg[j] >= 5 and peak_after - seg[j] >= 8:
                rise = j
                while rise < len(seg) - 1 and seg[rise] < seg[j] + 4:
                    rise += 1
                ns = round((i0 + rise) * 0.01, 3)
                if ns - w["s"] >= 0.04:
                    w["s"] = ns
                    if k and ws[k - 1]["e"] > ns:
                        ws[k - 1]["e"] = ns
                    moved += 1
    return moved


def split_long_lines(lines, max_words=9):
    """Whisper glues two sung lines into one (the same chorus line is two lines
    elsewhere). Split long lines at a long pause, else at a comma near the middle."""
    out = []
    todo = list(lines)
    while todo:
        ln = todo.pop(0)
        ws = ln["words"]
        best, cut = 0.0, None
        for k in range(1, len(ws)):
            pause = ws[k]["s"] - ws[k - 1]["e"]
            left, right = k, len(ws) - k
            if pause >= 0.8 and min(left, right) >= 2:
                score = 10 + pause
            elif len(ws) > max_words and min(left, right) >= 4 and ws[k - 1]["w"].endswith((",", ";", ":")):
                score = 1 + pause - abs(left - right) / len(ws)
            else:
                continue
            if score > best:
                best, cut = score, k
        if cut is None:
            out.append(ln)
            continue
        a = dict(ln, words=ws[:cut])
        b = dict(ln, words=[dict(w) for w in ws[cut:]])
        b["words"][0]["w"] = b["words"][0]["w"][:1].upper() + b["words"][0]["w"][1:]
        todo[0:0] = [a, b]
    return out


def fix_line_starts(lines):
    """Whisper tends to start the first word of a line too early (it takes the
    pause or a backing vocal before it), so the word lit up before it was sung."""
    for ln in lines:
        w = ln["words"][0]
        need = 0.25 + 0.075 * len(w["w"])
        if w["e"] - w["s"] > need * 1.6:
            w["s"] = round(w["e"] - need, 3)


def recognize(path, progress=None, cancel=None, language=None):
    """Full pipeline with a cache. progress(stage, fraction)."""
    report = progress or (lambda *a: None)
    d = track_dir(path)
    cached = os.path.join(d, "lyrics.json")
    if load_lyrics(path) is not None:
        return load_lyrics(path)
    missing = check_tools()
    if missing:
        raise RuntimeError("Не установлены модули: %s. Выполните: python -m pip install demucs faster-whisper" % ", ".join(missing))
    duration = E.probe_audio(path)["duration"]
    t0 = time.time()
    report("separate", 0.0)
    vocals = separate_vocals(path, d, lambda f: report("separate", f), cancel)
    report("model", 0.0)
    get_model()
    report("transcribe", 0.0)
    res = transcribe(vocals, duration, language, lambda f: report("transcribe", f), cancel)
    report("align", 0.0)
    lines = drop_duplicate_lines(second_pass(get_model(), res["lines"], E.resolve(path), res["language"], cancel))
    report("align", 0.0)
    if not align_lines(vocals, lines, res["language"], lambda f: report("align", f), cancel):
        fix_line_starts(lines)
    report("gaps", 0.0)
    lines = fill_gaps(get_model(), lines, vocals, E.resolve(path), res["language"], cancel,
                      lambda f: report("gaps", f))
    lines = split_long_lines(drop_duplicate_lines(lines))   # duplicates again: aligned times show more
    refine_onsets(lines, vocals)
    res["lines"] = lines
    res.update({"duration": duration, "seconds": round(time.time() - t0, 1), "track": E.resolve(path),
                "version": RECOG_VERSION})
    edited = os.path.join(d, "lyrics_edited.json")
    carried = None
    if os.path.isfile(edited) and os.path.isfile(cached):   # carry the user's fixes over to the new result
        try:
            with open(cached, encoding="utf8") as fh:
                old_rec = json.load(fh)
            with open(edited, encoding="utf8") as fh:
                old_edit = json.load(fh)
            carried = carry_edits(old_rec, old_edit, res)
        except Exception:
            carried = None
    if os.path.isfile(edited):
        os.replace(edited, edited + ".old")
    with open(cached, "w", encoding="utf8") as fh:
        json.dump(res, fh, ensure_ascii=False)
    if carried:
        save_lyrics(path, carried)
    return load_lyrics(path)


def _text(line):
    return " ".join(w["w"] for w in line["words"])


def retime_line(line, text):
    """Python twin of retimeLine() in the UI: same word count keeps the timings,
    otherwise the line's time is spread by word length."""
    toks = text.split()
    ws = line["words"]
    if not toks:
        return None
    if len(toks) == len(ws):
        return dict(line, words=[dict(w, w=t, p=w.get("p", 1) if t == w["w"] else 1) for w, t in zip(ws, toks)])
    t0, t1 = ws[0]["s"], ws[-1]["e"]
    weights = [len(t) + 1 for t in toks]
    total = float(sum(weights))
    out, t = [], t0
    for tok, wt in zip(toks, weights):
        dd = (t1 - t0) * wt / total
        out.append({"w": tok, "s": round(t, 3), "e": round(t + dd * 0.92, 3), "p": 1})
        t += dd
    return dict(line, words=out)


def carry_edits(old_rec, old_edit, new):
    """Lines the user changed: find the same line (same start, same original text)
    in the new recognition and put the user's text there. None if nothing changed."""
    import copy
    import difflib
    rec = {round(l["words"][0]["s"], 1): _text(l) for l in old_rec.get("lines", [])}
    edit_keys = {(round(l["words"][0]["s"], 1), _text(l)) for l in old_edit.get("lines", [])}
    edit_starts = {round(l["words"][0]["s"], 1) for l in old_edit.get("lines", [])}
    changes, added = [], []
    for l in old_edit.get("lines", []):
        st = round(l["words"][0]["s"], 1)
        orig = rec.get(st)
        if orig is not None and orig != _text(l):
            changes.append((l["words"][0]["s"], orig, _text(l)))
        elif orig is None and l.get("added"):
            added.append(l)
    # recognized lines the user deleted
    deleted = [(st, t) for st, t in rec.items() if st not in edit_starts and (st, t) not in edit_keys]
    if not changes and not added and not deleted:
        return None
    out = copy.deepcopy(new)
    applied = 0
    for st, t in deleted:
        for i, nl in enumerate(out["lines"]):
            if abs(nl["words"][0]["s"] - st) < 1.0 and                     difflib.SequenceMatcher(None, _norm(t), _norm(_text(nl))).ratio() > 0.8:
                del out["lines"][i]
                applied += 1
                break
    for l in added:
        st = l["words"][0]["s"]
        if not any(abs(nl["words"][0]["s"] - st) < 0.7 and
                   difflib.SequenceMatcher(None, _norm(_text(l)), _norm(_text(nl))).ratio() > 0.6
                   for nl in out["lines"]):
            out["lines"].append(copy.deepcopy(l))
            applied += 1
    out["lines"].sort(key=lambda ln: ln["words"][0]["s"])
    for st, orig, fixed in changes:
        best, score = None, 0.0
        for i, nl in enumerate(out["lines"]):
            if abs(nl["words"][0]["s"] - st) > 2.5:
                continue
            r = difflib.SequenceMatcher(None, _norm(orig), _norm(_text(nl))).ratio()
            if r > score:
                best, score = i, r
        if best is not None and score > 0.6:
            nl = retime_line(out["lines"][best], fixed)
            if nl:
                out["lines"][best] = nl
                applied += 1
    return out if applied else None
