"""Small, deterministic sound gestures on the output timeline of Daybreak."""

import numpy as np

RATE = 48_000


def _gesture(kind, variant):
    """Return a stereo sample and its offset from the visual cue, in samples."""
    lead, tail, peak = {
        "trail": (0.200, 0.300, 0.105 if not variant else 0.031),
        "enter": (0.420, 0.215, 0.165),
        "reel": (0.125, 0.120, 0.153),
        "snap": (0.084, 0.110, 0.122),
        "deal": (0.142, 0.145, (0.138, 0.116, 0.134, 0.108)[variant % 4]),
        "stroke": (0.000, 0.245, 0.034 if not variant else 0.023),
    }[kind]
    rng = np.random.default_rng(142 + variant)
    start = -round(lead * RATE)
    samples = np.arange(start, round(tail * RATE))
    t = samples / RATE

    def texture(step):
        # Interpolate a noise source, then remove the slow drift.
        grid = np.arange(start, samples[-1] + step + 1, step)
        grain = np.interp(samples, grid, rng.standard_normal(len(grid)))
        return grain - np.roll(grain, step)

    def click(at, hz, decay):
        u = np.maximum(t - at, 0)
        env = (1 - np.exp(-u / 0.0007)) * np.exp(-u / decay)
        return env * (0.62 * texture(6) + np.sin(2 * np.pi * hz * u))

    pan = 0.0
    if kind == "trail":
        # The opening glint returns more quietly as the stars appear.
        air = np.exp(-(((t + 0.035) / 0.091) ** 2))
        y = air * (0.36 * texture(28) + 0.15 * texture(8))
        for at, hz in [(-0.100, 987.77), (0.0, 1318.51 if not variant else 783.99)]:
            u = np.maximum(t - at, 0)
            y += (1 - np.exp(-u / 0.006)) * np.exp(-u / 0.072) * np.sin(2 * np.pi * hz * u)
        pan = 0.32 * np.tanh((t + 0.024) * 10)
    elif kind == "enter":
        air = np.exp(-(((t + 0.067) / 0.136) ** 2))
        y = air * (0.57 * texture(41) + 0.13 * texture(12))
        u = np.maximum(t, 0)
        y += 1.45 * np.sin(2 * np.pi * (166 * u - 270 * u**2)) * np.exp(-u / 0.048)
        pan = 0.18 * np.tanh((t + 0.08) * 10)
    elif kind == "reel":
        y = 0.42 * click(-0.109, 1620, 0.007) + 0.65 * click(-0.061, 1280, 0.008)
        y += click(-0.024, 1510, 0.006) + 1.4 * click(0, 485, 0.015)
        y += 0.36 * click(0.036, 990, 0.009)
    elif kind == "snap":
        y = click(-0.065, 1090, 0.011) + 0.32 * click(-0.045, 2310, 0.006)
        y += 1.5 * click(0, 620, 0.013) + 0.38 * click(0.009, 1460, 0.007)
    elif kind == "deal":
        flick = rng.uniform(0.036, 0.071)
        y = np.exp(-(((t + flick) / 0.036) ** 2)) * texture(rng.integers(7, 15))
        # The print decelerates after the cut and touches down two frames later.
        y += 0.72 * np.exp(-(((t - 0.010) / 0.025) ** 2)) * texture(5)
        y += 1.5 * click(2 / 30, rng.uniform(310, 460), 0.014)
        pan = 0.15 * np.clip(-t / 0.052, 0, 1)
    else:
        # A brush with a faint pitched resonance over the B in the final chord.
        hz = (987.77, 1174.66, 783.99, 987.77, 783.99, 1174.66, 987.77, 783.99)[variant % 8]
        y = np.sin(2 * np.pi * hz * t) * np.exp(-t / 0.050)
        y += 0.52 * texture(9) * np.exp(-(((t - 0.021) / 0.018) ** 2))
    y *= np.clip(np.minimum(t + lead, tail - t) / 0.005, 0, 1)
    stereo = np.column_stack((y * (1 - pan), y * (1 + pan)))
    stereo *= peak * 32767 / np.max(np.abs(stereo))
    return start, stereo.astype(np.float32)


def _strings(score, peak):
    """Plucked strings and their room, timed to Daybreak's 0.4 s pulse."""
    out = np.zeros((2 * RATE, 2))
    rng = np.random.default_rng(2026)
    for at, hz, level, pan in score:
        note = out[round(at * RATE) :]
        t = np.arange(len(note)) / RATE
        y = np.zeros_like(t)
        # A soft bend as the string settles, and two slightly detuned courses.
        bend = t - 0.00016 * np.exp(-t / 0.038)
        for k, amp in enumerate((1, 0.52, 0.29, 0.10, 0.084, 0.051, 0.045), 1):
            phase = 2 * np.pi * hz * k * (1 + 0.00007 * k**2) * bend
            phase += rng.uniform(-1, 1)
            pair = 0.72 * np.sin(phase) + 0.28 * np.sin(phase * 1.0023)
            y += amp * pair * np.exp(-(1.34 + k**2 * 0.58) * t)
        pick = rng.standard_normal(len(t))
        pick = np.convolve(pick, np.hanning(16) / 8, "same")
        y += 0.52 * (pick - np.roll(pick, 12)) * np.exp(-t / 0.012)
        y *= level * (1 - np.exp(-t / 0.002)) * (1 + 0.28 * np.exp(-t / 0.021))
        note[:, 0] += y * (1 - pan)
        note[:, 1] += y * (1 + pan)

    # A short, diffuse reflection on each side. Keep the dry notes centred.
    dry = out.mean(axis=1)
    t = np.arange(RATE) / RATE
    for channel in out.T:
        room = rng.standard_normal(RATE) * np.exp(-6 * t) * np.clip((t - 0.015) / 0.03, 0, 1)
        room *= 0.28 / np.linalg.norm(room)
        echo = np.fft.irfft(np.fft.rfft(dry, 3 * RATE) * np.fft.rfft(room, 3 * RATE))
        channel += echo[: len(channel)]
    out[-RATE // 4 :] *= np.linspace(1, 0, RATE // 4)[:, None]
    return (out * (peak * 32767 / np.max(np.abs(out)))).astype(np.float32)


def _coda():
    # Roll G3/D4 under the receding photo. B4 catches the flip, G4 settles
    # under the handwritten line, leaving the last 1.2 s to ring out.
    return _strings(
        [
            (0, 196.00, 0.82, -0.15),
            (0.036, 293.66, 0.57, 0.14),
            (0.400, 493.88, 1.00, 0.11),
            (0.800, 392.00, 0.98, -0.08),
            (0.789, 196.00, 0.36, 0.06),
        ],
        0.2,
    )


def _events(seq, samples_per_frame):
    # Cache only a small bank of variations, even for multi-hour albums.
    bank = {}
    deal = 0

    def at(frame, kind, variant=0):
        key = kind, variant
        if key not in bank:
            bank[key] = _gesture(*key)
        delta, pcm = bank[key]
        return round(frame * samples_per_frame) + delta, pcm

    beat = 0.4 * RATE / samples_per_frame
    # One bar of Em(add9). The meteor crosses the title on Daybreak's
    # downbeat. Render both in one cue so early single-photo accents stay ordered.
    opening = _strings(
        [
            (0, 164.81, 0.87, -0.10),
            (0.036, 246.94, 0.58, 0.12),
            (0.400, 392.00, 0.78, -0.08),
            (0.800, 493.88, 0.87, 0.08),
            (1.200, 369.99, 0.99, 0.12),
            (1.400, 246.94, 0.44, -0.10),
        ],
        0.275,
    )
    start, glint = at(4 * beat, "trail")
    opening[start : start + len(glint)] += 0.68 * glint
    # Release the pickup quickly under the first chord of the original track.
    downbeat = round(4 * beat * samples_per_frame)
    opening[downbeat:] *= np.linspace(1, 0, len(opening) - downbeat)[:, None] ** 2
    yield 0, opening
    for i, shot in enumerate(seq):
        start, kind = shot["start"], shot["transition"]
        if kind == "deal":
            begin, pcm = at(start, kind, deal % 8)
            yield begin, pcm if i % 2 else pcm[:, ::-1]
            deal += 1
        elif kind in ("enter", "reel", "snap"):
            yield at(start, kind)
        if shot["section"] == "end":
            photo_end = shot["photo_end"]
            for j, _ in enumerate(shot.get("accent", [])):
                yield at(start + (0.05 + 0.103 * j) * (photo_end - start), "stroke", j)
            yield at(photo_end, "trail", 1)
            yield photo_end * samples_per_frame, _coda()
            begin, shutter = at(photo_end + beat, "snap")
            yield begin, shutter * 0.57


def mixer(seq, fps):
    """Mix into consecutive float PCM blocks, retaining cues across music edits."""
    cues = _events(seq, RATE // fps)
    pending = next(cues, None)
    cursor = 0
    tails = []

    def mix(block):
        nonlocal pending, cursor
        end = cursor + len(block)
        while pending and pending[0] < end:
            tails.append(pending)
            pending = next(cues, None)
        for begin, pcm in tails:
            left, right = max(cursor, begin), min(end, begin + len(pcm))
            if left < right:
                block[left - cursor : right - cursor] += pcm[left - begin : right - begin]
        tails[:] = [(begin, pcm) for begin, pcm in tails if begin + len(pcm) > end]
        cursor = end

    return mix
