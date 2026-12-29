#!/usr/bin/env python3
"""Render a local photo album. No networking, no remote model and no overwrites."""

import argparse
import csv
import json
import subprocess as sp
import sys
import tempfile
import wave
from pathlib import Path

import cv2 as cv
import numpy as np
from encoder import ffmpeg
from foley import RATE, mixer
from look import Style, windows
from plan import FPS, MEDIA, arrange, notes, scan
from titles import CODA, INTRO, RELEASE, SETTLED, titles


def soundtrack(groups, out, seq):
    pcm = sp.check_output(
        [
            ffmpeg(),
            "-loglevel",
            "error",
            "-i",
            str(MEDIA / "Daybreak.flac"),
            "-f",
            "s16le",
            "-ac",
            "2",
            "-ar",
            str(RATE),
            "-",
        ]
    )
    a = np.frombuffer(pcm, dtype="<i2").reshape(-1, 2)
    step = RATE // FPS
    mix = mixer(seq, FPS)
    with wave.open(str(out), "wb") as f:
        f.setparams((2, 2, RATE, 0, "NONE", ""))
        x = np.zeros((INTRO * step, 2), np.float32)
        mix(x)
        f.writeframes(np.clip(x, -32767, 32767).astype("<i2").tobytes())
        for i, (left, r) in enumerate(groups):
            x = a[left * step : r * step].astype(np.float32)
            if left and (not i or left != groups[i - 1][1]):
                x[:240] *= np.linspace(0, 1, 240)[:, None]
            if i + 1 < len(groups) and r != groups[i + 1][0]:
                x[-1440:] *= np.linspace(1, 0, 1440)[:, None]
            if i + 1 == len(groups):
                x[-12000:] *= np.linspace(1, 0, 12000)[:, None]
            mix(x)
            np.clip(x, -32767, 32767, out=x)
            f.writeframes(x.astype("<i2").tobytes())
        x = np.zeros((CODA * step, 2), np.float32)
        mix(x)
        fade = round(RATE * 0.18)
        x[-fade:] *= np.linspace(1, 0, fade)[:, None]
        f.writeframes(np.clip(x, -32767, 32767).astype("<i2").tobytes())


def parse():
    p = argparse.ArgumentParser(
        description="Every photo gets a shot. Render your folder into a year film."
    )
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path, help="new output directory outside the input")
    p.add_argument("--year", type=str, help="four digits, optional")
    p.add_argument("--order", choices=["auto", "date", "name"], default="auto")
    p.add_argument(
        "--aspect", choices=["auto", "2:3", "3:4", "9:16", "4:3", "16:9", "1:1"], default="auto"
    )
    p.add_argument(
        "--size", type=int, choices=[360, 540, 720, 1080, 1440], default=1080, help="short side"
    )
    p.add_argument("--notes", type=Path, help="Optional visual cues, stored separately from the album")
    p.add_argument("--plan-only", action="store_true", help="write audit and timing only")
    args = p.parse_args()
    args.folder = args.folder.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    if not args.folder.is_dir():
        p.error("Cannot read album folder")
    if args.out.exists() or args.folder in args.out.parents:
        p.error("Choose a new output outside your folder")
    if args.year is not None and not (
        args.year.isascii() and len(args.year) == 4 and args.year.isdigit()
    ):
        p.error("Expected a 4-digit year")
    return args


def interval(s, i, n):
    return s["start"] + s["head"], s["end"] - s["tail"]


def render(args, seq, groups, W, H, year):
    out = args.out
    sty = Style(W, H, year, args.folder, seq)
    frames = seq[-1]["end"]
    reference = {}
    for s in seq:
        a, b = s["clear"]
        if b - a < 15:
            raise ValueError("Insufficient clear frames")
        for k in (a, (a + b) // 2, b - 1):
            reference[k] = None
    # Titles have their own checkpoints. These never replace photo checks.
    clean = set(reference)
    added = {
        SETTLED,
        (SETTLED + RELEASE) // 2,
        RELEASE - 1,
        frames - CODA + 5,
        frames - CODA + 14,
        frames - 18,
    }
    reference.update({k: None for k in added})
    with tempfile.TemporaryDirectory(dir=out) as temp:
        audio = Path(temp) / "audio.wav"
        soundtrack(groups, audio, seq)
        tmp = Path(temp) / "film.mp4"
        cmd = [
            ffmpeg(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-s",
            f"{W}x{H}",
            "-pix_fmt",
            "bgr24",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-i",
            str(audio),
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-threads",
            "6",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-af",
            "volume=-1.0dB",
            "-c:a",
            "aac",
            "-b:a",
            "224k",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
        proc = sp.Popen(cmd, stdin=sp.PIPE)
        try:
            for f in range(frames):
                curr = sty.frame(f)
                if f in reference:
                    reference[f] = cv.resize(curr, (72, 96), interpolation=cv.INTER_AREA)
                proc.stdin.write(memoryview(np.ascontiguousarray(curr)))
        finally:
            proc.stdin.close()
            status = proc.wait()
        if status:
            raise RuntimeError("Encoding failed, see FFmpeg error")
        # Sequentially decode the actual MP4 and check count and sampled image error.
        cap = cv.VideoCapture(str(tmp))
        count = 0
        err = {}
        while cap.grab():
            if count in reference:
                ok, im = cap.retrieve()
                if not ok:
                    raise RuntimeError("Cannot decode checkpoint")
                reduced = cv.resize(im, (72, 96), interpolation=cv.INTER_AREA)
                err[count] = round(float(cv.absdiff(reduced, reference[count]).mean()), 3)
            count += 1
        cap.release()
        if count != frames or len(err) != len(reference) or max(err.values()) > 10:
            raise RuntimeError(f"Encoded output mismatch {count}/{frames}, {len(err)} checks")
        tmp.rename(out / "album.mp4")
        return dict(
            decoded_frames=count,
            verified_frames=len(clean),
            maximum_mean_error=max(err[k] for k in clean),
            sample_errors={k: v for k, v in err.items() if k in clean},
            title_errors={k: v for k, v in err.items() if k in added},
        )


def run():
    cv.setNumThreads(3)
    args = parse()
    images, issues, other = scan(args.folder)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / ".year-in-photos-output").touch()

    def save(name, data):
        (args.out / name).write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    save("inputs.json", dict(photos=len(images), unreadable_or_video=issues, other=other))
    if not images:
        sys.exit("No readable photographs. See inputs.json.")
    year = args.year
    dates = set(im["date"][:4] if im["date"] else None for im in images)
    if not year and None not in dates and len(dates) == 1:
        year = next(iter(dates))
    notes(images, args.notes)
    seq, groups = arrange(images, args.order)
    windows(seq)
    # A musical pickup stretches only the title. Keep every clear window
    # and every transition aligned with its original bar of music.
    for n, shot in enumerate(seq):
        shot["end"] += INTRO
        if n:
            shot["start"] += INTRO
    seq[0]["head"] += INTRO
    seq[0]["intro_extra"] = INTRO
    last = seq[-1]
    last["photo_end"] = last["end"]
    last["tail"] += CODA
    last["end"] += CODA
    opening, ending = titles(year)
    assert len({s["file"] for s in seq}) == len(images)
    ratio = np.median([s["pixels"][0] / s["pixels"][1] for s in seq])
    aspect = args.aspect
    if aspect == "auto":
        aspect = (
            "2:3"
            if ratio < 0.71
            else "3:4"
            if ratio < 0.89
            else "1:1"
            if ratio < 1.15
            else "4:3"
            if ratio < 1.6
            else "16:9"
        )
    x, y = map(int, aspect.split(":"))
    W, H = [2 * round(args.size * v / min(x, y) / 2) for v in (x, y)]
    for s in seq:
        ratio = s["ratio"] / (W / H)
        if s["transition"] == "deal" and min(ratio, 1 / ratio) < 0.43:
            s["transition"] = "slide"
    with (args.out / "coverage.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(
            [
                "序号",
                "相对路径",
                "入点(秒)",
                "出点(秒)",
                "清晰开始",
                "清晰结束",
                "清晰秒数",
                "转场",
                "SHA256",
            ]
        )
        for i, s in enumerate(seq):
            a, b = interval(s, i, len(seq))
            s["clear"] = [a, b]
            name = s["file"]
            wr.writerow(
                [
                    i + 1,
                    ("'" + name if name[:1] in "=+-@\t\r\n" else name),
                    round(s["start"] / FPS, 3),
                    round(s["end"] / FPS, 3),
                    round(a / FPS, 3),
                    round(b / FPS, 3),
                    round((b - a) / FPS, 3),
                    s["transition"],
                    s["sha256"],
                ]
            )
    duration = seq[-1]["end"] / FPS
    save(
        "timeline.json",
        dict(
            template="Daybreak v07",
            music_offset_frames=INTRO,
            opening_hold_frames=[SETTLED, RELEASE],
            title=opening,
            closing=ending,
            closing_frames=CODA,
            closing_start=last["photo_end"] - 6,
            opening_title_frames=seq[0]["head"],
            fps=FPS,
            dimensions=[W, H],
            year=year,
            order=args.order,
            duration=duration,
            music_ranges_frames=groups,
            opener_frames=0,
            shots=seq,
        ),
    )
    print(
        f"{len(seq)} stills, {len(issues)} exceptions, {len(other)} unclassified, {W}x{H}, {duration}s",
        flush=True,
    )
    if not args.plan_only:
        checks = render(args, seq, groups, W, H, year)
        save("verified.json", dict(images=len(seq), exceptions=issues, other_files=other, **checks))
        print(
            "Decoded and checked",
            checks["verified_frames"],
            "photo samples plus",
            len(checks["title_errors"]),
            "title samples.",
        )
    if issues or other:
        print("Inspect inputs.json before reporting coverage.", file=sys.stderr)


if __name__ == "__main__":
    run()
