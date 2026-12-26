"""Replay Chapter 9 full-duplex stereo WAVs (legacy package codes/chapters/ch11/audio) in memory. No microphone or speaker route.

Run with --browser for a fresh, muted Chrome measurement, or --check FILE for
an offline comparison of saved software observations with the current inputs.
"""
from __future__ import annotations

import argparse
from base64 import b64encode
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import same_metadata, strict_json_loads, validate_report_destination

AUDIO = ROOT / "codes/chapters/ch11/audio"
RATE = 16000
FRAMES = 51200
LAYOUT = "Ch0=User, Ch1=System"
LEAD = 320
# Mute the system channel from 1.30 s (inclusive) to 1.50 s (exclusive)
# in the source, not in the delayed output. No acoustic measurement is implied.
START, END = 20800, 24000
UNMEASURED = ("hardware_playback", "human_conversation", "assistive_technology")


def reference(pcm: bytes) -> tuple[bytes, bytes]:
    """Return two interleaved PCM16LE byte strings using direct sample indexing."""
    if len(pcm) != 4 * FRAMES:
        raise ValueError("Expected 51200 stereo PCM16 frames")
    silent = bytes(4 * LEAD)
    masked = np.frombuffer(pcm, dtype="<i2").reshape(-1, 2).copy()
    masked[START:END, 1] = 0
    return silent + pcm, silent + masked.tobytes()


def calibration() -> bytes:
    """An in-memory WAV with every signed 16-bit code, for decoder calibration only."""
    buf = BytesIO()
    with wave.open(buf, "wb") as stream:
        stream.setparams((1, 2, RATE, 65536, "NONE", "not compressed"))
        stream.writeframes(np.arange(-32768, 32768, dtype="<i2").tobytes())
    return buf.getvalue()


def inputs(directory: Path = AUDIO) -> tuple[list[dict], list[bytes]]:
    manifest = strict_json_loads((directory / "MANIFEST.json").read_bytes())
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        raise ValueError("Invalid Chapter 9 full-duplex stereo WAVs (legacy package codes/chapters/ch11/audio) manifest")
    common = {"channels": 2, "sample_rate": RATE, "channel_layout": LAYOUT}
    extra = {"sample_width_bytes": 2, "n_frames": FRAMES, "duration_s": FRAMES / RATE}
    for key, expected in {"chapter": "ch11", **common, **extra}.items():
        if key in extra and key not in manifest:
            continue  # These fields are normally per clip only.
        if not same_metadata(manifest.get(key), expected):
            raise ValueError(f"Unexpected manifest {key}")
    names = sorted(p.name for p in directory.glob("*.wav"))
    if (len(names) != 10 or any(not isinstance(item, dict) for item in manifest["files"])
            or names != [item.get("filename") for item in manifest["files"]]):
        raise ValueError("Expected the ten Chapter 9 full-duplex stereo WAVs (legacy package codes/chapters/ch11/audio) in manifest order")
    rows, signals = [], []
    for name, entry in zip(names, manifest["files"]):
        path = directory / name
        if path.is_symlink() or not re.fullmatch(r"ch11_\d\d_[a-z0-9_]+\.wav", name):
            raise ValueError("Invalid fixture path")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != entry.get("sha256"):
            raise ValueError(f"Fixture hash differs: {name}")
        # The ten generated fixtures have a canonical 44-byte PCM header. Check
        # bit depth explicitly: wave.getsampwidth() rounds 15 bits up to 2 bytes.
        header = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + 4 * FRAMES, b"WAVE",
                             b"fmt ", 16, 1, 2, RATE, RATE * 4, 4, 16, b"data", 4 * FRAMES)
        if not raw.startswith(header) or len(raw) != len(header) + 4 * FRAMES:
            raise ValueError(f"Unexpected audio format: {name}")
        for key, expected in {**common, **extra, "bytes": len(raw)}.items():
            if not same_metadata(entry.get(key), expected):
                raise ValueError(f"Unexpected {key} for {name}")
        pcm = raw[len(header):]
        clean, muted = reference(pcm)
        changed = np.count_nonzero(np.frombuffer(pcm, "<i2")[2 * START + 1:2 * END:2])
        rows.append({"file": name, "wav_sha256": entry["sha256"], "changed_system_samples": int(changed),
                     "through": sha256(clean).hexdigest(), "gated": sha256(muted).hexdigest()})
        signals.append(raw)
    return rows, signals


# Node supplies anonymous pipes and a SHA-256 implementation for the isolated
# about:blank page. No npm modules, browser profile or TCP debugging port.
_DRIVER = r"""
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';

async function calibrate(base64, rate) {
  const ctx = new OfflineAudioContext(1, 65536, rate);
  const wav = Uint8Array.from(atob(base64), x => x.charCodeAt(0));
  const buffer = await ctx.decodeAudioData(wav.buffer);
  if (buffer.length !== 65536 || buffer.sampleRate !== rate || buffer.numberOfChannels !== 1)
    throw Error("Calibration shape mismatch");
  const samples = buffer.getChannelData(0);
  const scales = [32767, 32768].filter(scale =>
    samples.every((v, i) => Math.round(v * (v < 0 ? 32768 : scale)) === i - 32768));
  if (scales.length !== 1) throw Error("Unsupported PCM conversion");
  return {positive_scale: scales[0], last_code: samples[65535]};
}

async function play(base64, config) {
  if (navigator.onLine) throw Error("Page must be offline");
  const {rate, frames, lead, start, end} = config;
  const newGraph = () => new OfflineAudioContext(2, frames + lead, rate);
  const first = newGraph();
  const bytes = Uint8Array.from(atob(base64), x => x.charCodeAt(0));
  const buffer = await first.decodeAudioData(bytes.buffer);
  if (buffer.length !== frames || buffer.sampleRate !== rate || buffer.numberOfChannels !== 2)
    throw Error("Unexpected decoded shape");
  async function render(ctx, mute) {
    const source = ctx.createBufferSource(), gain = ctx.createGain();
    const split = ctx.createChannelSplitter(2), join = ctx.createChannelMerger(2);
    source.buffer = buffer;
    source.connect(split);
    split.connect(join, 0, 0);
    split.connect(gain, 1);
    gain.connect(join, 0, 1);
    if (mute) {
      gain.gain.setValueAtTime(0, (start + lead) / rate);
      gain.gain.setValueAtTime(1, (end + lead) / rate);
    }
    join.connect(ctx.destination);
    source.start(lead / rate);
    const out = await ctx.startRendering();
    const pcm = new DataView(new ArrayBuffer(out.length * 4));
    for (let ch = 0; ch < 2; ++ch) {
      const x = out.getChannelData(ch);
      for (let i = 0; i < x.length; ++i) {
        const value = Math.round(x[i] * (x[i] < 0 ? 32768 : config.positiveScale));
        if (!Number.isFinite(value) || value < -32768 || value > 32767) throw Error("Invalid PCM");
        pcm.setInt16(4 * i + 2 * ch, value, true);
      }
    }
    const bytes = new Uint8Array(pcm.buffer);
    let result = "";
    for (let i = 0; i < bytes.length; i += 8192)
      result += String.fromCharCode(...bytes.subarray(i, i + 8192));
    return btoa(result);
  }
  return [await render(first, false), await render(newGraph(), true)];
}

const {chrome, profile, config, clips, sweep} = JSON.parse(readFileSync(0, 'utf8'));
const proc = spawn(chrome, [
  '--headless=new', '--mute-audio', '--disable-background-networking',
  '--disable-extensions', '--disable-sync', '--disable-component-update',
  '--no-first-run', '--no-default-browser-check', '--remote-debugging-pipe',
  '--host-resolver-rules=MAP * ~NOTFOUND', '--user-data-dir=' + profile, 'about:blank'
], {stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe']});
const exit = once(proc, 'exit');
let id = 0, buffer = '', sessionId;
const pending = new Map();
proc.stdio[4].setEncoding('utf8').on('data', chunk => {
  const messages = (buffer + chunk).split('\0');
  buffer = messages.pop();
  for (const frame of messages) {
    const msg = JSON.parse(frame);
    pending.get(msg.id)?.(msg);
  }
});
function send(method, params = {}) {
  const seq = ++id;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Error(method + ' timed out')), 15000);
    pending.set(seq, msg => {
      pending.delete(seq);
      clearTimeout(timer);
      if (msg.error) reject(Error(msg.error.message)); else resolve(msg.result);
    });
    proc.stdio[3].write(JSON.stringify({id: seq, sessionId, method, params}) + '\0');
  });
}
try {
  const version = (await send('Browser.getVersion')).product;
  const {targetId} = await send('Target.createTarget', {url:'about:blank'});
  ({sessionId} = await send('Target.attachToTarget', {targetId, flatten:true}));
  await send('Network.enable');
  await send('Network.emulateNetworkConditions',
    {offline:true, latency:0, downloadThroughput:0, uploadThroughput:0});
  const calibration = '(' + calibrate.toString() + ')(' + JSON.stringify(sweep) + ',' + config.rate + ')';
  const measured = await send('Runtime.evaluate', {expression:calibration, awaitPromise:true, returnByValue:true});
  if (measured.exceptionDetails) throw Error(measured.exceptionDetails.exception?.description);
  config.positiveScale = measured.result.value.positive_scale;
  const rows = [];
  for (const clip of [clips[0], ...clips]) {
    const expression = '(' + play.toString() + ')(' + JSON.stringify(clip) + ',' + JSON.stringify(config) + ')';
    const result = await send('Runtime.evaluate', {expression, awaitPromise:true, returnByValue:true});
    if (result.exceptionDetails) throw Error(result.exceptionDetails.exception?.description);
    const [through, gated] = result.result.value.map(
      s => createHash('sha256').update(Buffer.from(s,'base64')).digest('hex'));
    rows.push({through, gated});
  }
  console.log(JSON.stringify({version, ...measured.result.value, warmup: rows.shift(), rows}));
} finally {
  if (proc.exitCode === null && !proc.signalCode) {
    proc.stdio[3].end(JSON.stringify({id: ++id, method:'Browser.close'}) + '\0');
    const timeout = setTimeout(() => proc.kill('SIGKILL'), 10000);
    await exit.finally(() => clearTimeout(timeout));
  }
}
"""


def chrome_binary() -> str:
    """Locate the optional browser without importing the book-building toolchain."""
    override = os.environ.get("CHROME_BIN")
    if override:
        if Path(override).is_file():
            return override
        binary = shutil.which(override)
        if binary:
            return binary
        raise SystemExit("Set CHROME_BIN to the Chrome or Chromium executable")
    candidates: list[str] = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    if os.name == "nt" or sys.platform.startswith("win"):
        for root_dir in (
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ):
            if not root_dir:
                continue
            for rel_bin in (
                Path("Google/Chrome/Application/chrome.exe"),
                Path("Chromium/Application/chrome.exe"),
                Path("Microsoft/Edge/Application/msedge.exe"),
            ):
                candidates.append(str(Path(root_dir) / rel_bin))
    candidates.extend(["google-chrome", "chromium", "chromium-browser", "chrome", "msedge"])
    for name in candidates:
        if Path(name).is_file():
            return name
        binary = shutil.which(name)
        if binary:
            return binary
    raise SystemExit("Set CHROME_BIN to the Chrome or Chromium executable")


def browser(signals: list[bytes]) -> dict:
    node = shutil.which("node")
    if node is None:
        raise SystemExit("Install Node.js 22 or newer to run the optional browser replay")
    with tempfile.TemporaryDirectory(prefix="omni-replay-") as profile:
        payload = {"chrome": chrome_binary(), "profile": profile,
                   "config": {"rate": RATE, "frames": FRAMES, "lead": LEAD, "start": START, "end": END},
                   "sweep": b64encode(calibration()).decode("ascii"),
                   "clips": [b64encode(raw).decode("ascii") for raw in signals]}
        proc = subprocess.run([node, "--input-type=module", "--eval", _DRIVER],
                              input=json.dumps(payload), text=True, capture_output=True, timeout=240)
        if proc.returncode:
            raise RuntimeError("Browser replay failed: " + proc.stderr[-500:])
        return strict_json_loads(proc.stdout)


def simulation(rows: list[dict]) -> dict:
    return {"status": "computed", "device": "none", "clock": "source PCM frames",
            "network": "none", "warmup_clips": 0, "sample_rate_hz": RATE, "channels": 2,
            "source_frames": FRAMES, "lead_frames": LEAD, "mute_system_frames": [START, END],
            "events": 2 * len(rows), "faults": None, "inputs": rows}


def result(rows: list[dict], observed: dict | None = None) -> dict:
    report = {key: {"status": "unverified", "events": None, "faults": None}
              for key in ("browser", *UNMEASURED)}
    report.update(schema=1, simulation=simulation(rows))
    if observed is None:
        return report
    actual = observed["rows"]
    if not rows or len(actual) != len(rows):
        raise ValueError("Incomplete browser measurement")
    faults = sum(row[mode] != trial[mode] for row, trial in zip(rows, actual)
                 for mode in ("through", "gated"))
    if any(observed["warmup"][mode] != rows[0][mode] for mode in ("through", "gated")):
        raise ValueError("Warm-up mismatch")
    report["browser"] = {
        "status": "mismatch" if faults else "matched",
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.system(), "device": "none", "route": "OfflineAudioContext",
        "version": observed["version"], "driver_sha256": sha256(_DRIVER.encode()).hexdigest(),
        "clock": "rendered PCM frames", "sample_rate_hz": RATE,
        "network": "offline page", "warmup_clips": 1, "events": 2 * len(rows), "faults": faults,
        "calibration_codes": 65536, "negative_scale": 32768, "positive_scale": observed["positive_scale"],
        "last_code": observed["last_code"], "warmup": observed["warmup"], "rows": actual,
    }
    return report


def check(report: dict, directory: Path = AUDIO) -> None:
    """Check recorded bytes and labels. No browser is launched and no run is attested."""
    rows, _ = inputs(directory)
    saved = report.get("browser") if isinstance(report, dict) else None
    if not isinstance(saved, dict) or saved.get("status") != "matched":
        raise ValueError("Expected a completed, matching browser replay")
    timestamp = saved.get("recorded_utc")
    if (not isinstance(timestamp, str) or not timestamp.endswith("+00:00")
            or datetime.fromisoformat(timestamp).isoformat(timespec="seconds") != timestamp):
        raise ValueError("Expected UTC recording time with seconds")
    version = saved.get("version")
    last_code = saved.get("last_code")
    if (not isinstance(version, str) or not re.fullmatch(r"(?:Headless)?Chrom(?:e|ium)/[0-9]+(?:\.[0-9]+){3}", version)
            or saved.get("host") not in ("Darwin", "Windows", "Linux")
            or type(saved.get("positive_scale")) is not int or saved["positive_scale"] not in (32767, 32768)
            or type(last_code) not in (int, float) or last_code != 32767 / saved["positive_scale"]):
        raise ValueError("Invalid browser environment or calibration")
    hashes = [{key: row[key] for key in ("through", "gated")} for row in rows]
    expected = result(rows, {"rows": hashes, "warmup": hashes[0], "version": version,
                             "positive_scale": saved["positive_scale"], "last_code": last_code})
    expected["browser"].update(host=saved["host"], recorded_utc=timestamp)
    if not same_metadata(report, expected):
        raise ValueError("Changed inputs, PCM, counters or evidence scope")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--browser", action="store_true", help="Run an offline Chrome replay using Node.js 22+")
    mode.add_argument("--check", type=Path, help="Verify a recorded browser report without re-running it")
    parser.add_argument("--save", type=Path, help="Create a new JSON file for a fresh browser run")
    args = parser.parse_args()
    if args.save and not args.browser:
        parser.error("--save needs --browser")
    try:
        if args.check:
            check(strict_json_loads(args.check.read_bytes()))
            print("10 WAVs and 20 recorded renders match. Hardware, humans and accessibility unverified.")
            return 0
        if args.save:
            path = validate_report_destination(args.save)
            if path.exists():
                raise FileExistsError(f"Choose a new report path: {path}")
        rows, signals = inputs()
        report = result(rows, browser(signals) if args.browser else None)
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.save:
            with path.open("x", encoding="utf-8", newline="\n") as output:
                output.write(text + "\n")
        else:
            print(text)
        if args.browser:
            check(report)
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
