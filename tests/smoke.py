"""Run with python -B tests/smoke.py. No network, private photos or saved fixtures."""

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def make_album(folder):
    (folder / "子目录").mkdir(parents=True)
    for i in range(8):
        size = (480, 320) if i % 2 else (320, 480)
        image = Image.new("RGB", size, (40 + i * 20, 130, 195 - i * 15))
        ImageDraw.Draw(image).ellipse((60, 55, 240, 235), fill=(245, 175 + i * 8, 100))
        exif = Image.Exif()
        if i:  # Reverse chronological names, plus one undated photo.
            exif[36867] = f"2024:01:0{8 - i} 12:00:00"
        image.save(folder / f"{i}.jpg", exif=exif)
    shutil.copyfile(folder / "7.jpg", folder / "子目录/7.jpg")
    (folder / "坏图.jpg").write_bytes(b"not a JPEG")


def launch(folder, *args):
    previous = set(folder.parent.glob("year-film-*"))
    subprocess.run(
        [sys.executable, "-B", "run.py", str(folder), "--size", "360", *args],
        cwd=ROOT,
        check=True,
    )
    (output,) = set(folder.parent.glob("year-film-*")) - previous
    return output


def report(out, name):
    return json.loads((out / name).read_text(encoding="utf-8"))


def check_movie(out, names):
    timeline = report(out, "timeline.json")
    shots = timeline["shots"]
    assert timeline["year"] is None
    assert (timeline["title"], timeline["closing"]) == ("我的这一年", "明年，等你入镜")
    assert sorted(s["file"] for s in shots) == names
    sampled = set()
    for s in shots:
        a, b = s["clear"]
        assert s["start"] <= a < b <= s["end"] and b - a >= 15
        sampled.update((a, (a + b) // 2, b - 1))
    with (out / "coverage.csv").open(encoding="utf-8-sig", newline="") as fp:
        assert [row[1] for row in list(csv.reader(fp))[1:]] == [s["file"] for s in shots]

    inputs = report(out, "inputs.json")
    verified = report(out, "verified.json")
    assert inputs["photos"] == verified["images"] == len(names)
    assert [r[0] for r in inputs["unreadable_or_video"]] == ["坏图.jpg"]
    assert verified["exceptions"] == inputs["unreadable_or_video"]
    assert verified["verified_frames"] == len(sampled) == 3 * len(names)
    assert set(map(int, verified["sample_errors"])) == sampled
    assert verified["maximum_mean_error"] <= 10
    titles = sorted(map(int, verified["title_errors"]))
    assert len(titles) == 6
    assert titles[2] < shots[0]["clear"][0] and titles[3] >= timeline["closing_start"]
    assert max(verified["title_errors"].values()) <= 10
    assert verified["decoded_frames"] == shots[-1]["end"]
    # The renderer decoded every frame. Check the MP4 container and both
    # sample descriptions here without requiring a separate ffprobe binary.
    movie = (out / "album.mp4").read_bytes()
    assert movie[4:8] == b"ftyp"
    metadata = movie[movie.index(b"moov") : movie.index(b"mdat")]
    assert b"avc1" in metadata and b"mp4a" in metadata


def snapshot(folder):
    return {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*")
        if p.is_file()
    }


def main():
    with tempfile.TemporaryDirectory(prefix="相册 测试 ") as temp:
        folder = Path(temp) / "照片 集"
        make_album(folder)
        original = snapshot(folder)
        names = [f"{i}.jpg" for i in range(8)] + ["子目录/7.jpg"]
        check_movie(launch(folder), names)
        dates = ["7.jpg", "子目录/7.jpg"] + [f"{i}.jpg" for i in range(6, -1, -1)]
        for order, expected in (("name", names), ("date", dates)):
            out = launch(folder, "--plan-only", "--order", order)
            assert not (out / "album.mp4").exists()
            actual = [s["file"] for s in report(out, "timeline.json")["shots"]]
            assert actual == expected, (order, actual)
        assert snapshot(folder) == original
    print("PASS: MP4, titles, coverage, bad input, ordering and unchanged originals.")


if __name__ == "__main__":
    main()
