"""Replay the four orientation cases, with optional prediction and feedback."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.first_omni_lab import run_first_omni_lab
from codes.chapters.ch01.core.rate_mismatch import dpi_prosody_bottleneck_loss
from codes.chapters.ch12.core.turn_rollback_memory import (
    GanderTaskLedger,
    PlaybackSyncTracker,
    WordTimestamp,
)
from codes.chapters.ch19.core.neuro_bio_industrial import nyquist_foldover_hz


@dataclass(frozen=True)
class Checkpoint:
    prompt: str
    choices: tuple[str, str, str]
    answer: str
    feedback: str


def vowel(variant: bool, en: bool) -> Checkpoint:
    pool = 4 if variant else 8
    lab = run_first_omni_lab(pool=pool, quiet=True)
    hop = lab["frame_buf_ms"]
    first = lab["first_group_ms"]
    return Checkpoint(
        (f"A 25 ms window starts every 10 ms. Pool {pool} frames without padding. "
         "What are the token hop and first complete group's audio span?"
         if en else f"窗长 25 ms，每隔 10 ms 开一窗。每 {pool} 帧一组，不补零。"
         "token 步进和第一组所需音频时长分别是多少？"),
        ("40 ms / 55 ms", "80 ms / 80 ms", "80 ms / 95 ms"),
        {(40, 55): "A", (80, 95): "C"}[hop, first],
        (f"{lab['token_frames']} groups. Hop = {pool} × 10 = {hop:g} ms. "
         f"First span = 25 + {pool - 1} × 10 = {first:g} ms. "
         "The first window starts at zero. Offline fitting gives no packet arrival time."
         if en else f"共 {lab['token_frames']} 组。步进为 {pool} × 10 = {hop:g} ms。"
         f"首组跨度为 25 + {pool - 1} × 10 = {first:g} ms。"
         "第一窗从零开始。离线拟合无法测出首包到达时间。"),
    )


def order(variant: bool, en: bool) -> Checkpoint:
    ledger = GanderTaskLedger()
    original = ledger.task_start("order", "Find order 42")
    player = PlaybackSyncTracker()
    player.push_synthesized_words([
        WordTimestamp("Checking", 0, 300, "m1"),
        WordTimestamp("42", 300, 500, "m2"),
    ])
    player.advance_playout(350)
    rollback = player.handle_barge_in(mode="twilio_mark")
    if variant:
        change = ledger.task_send("order", "Check delivery policy", mode="fork")
        request = ("Ask about delivery policy in a read-only fork. Keep order 42 active."
                   if en else "另开只读旁路查询配送规则，主单仍是 42。")
    else:
        change = ledger.task_send("order", "Replace with order 99", mode="main")
        request = ("Replace the main lookup with order 99." if en else "把主任务的订单号改成 99。")
    task = str(original["task_id"])
    current = ledger.deliver_worker_result(task, int(change["generation"]), "new result",
                                           run_id=str(change["run_id"]), is_fork=variant)
    late = ledger.deliver_worker_result(task, int(original["generation"]), "42",
                                        run_id=str(original["run_id"]))
    heard = rollback["heard_word_count"]
    generation = change["generation"]
    accepted = late["accepted"]
    if not current["accepted"] or heard != 1 or late["reason"] not in {"delivered", "stale_generation_fenced"}:
        raise ValueError("Check receipt and callback traces before grading the order example")
    return Checkpoint(
        (("Playback stops at 350 ms. Chunks end at 300 and 500 ms. Only full chunks get receipts. "
          if en else "播放在 350 ms 停止。两块音频分别在 300、500 ms 结束，仅播完的块有回执。")
         + request
         + (" The new request returns first. How many chunks count as heard? Can the main task accept 42?"
            if en else "新请求先返回。按回执保留几块音频？主任务还能接收迟到的 42 号结果吗？")),
        ("1 / yes", "1 / no", "2 / yes") if en else ("1 / 能", "1 / 不能", "2 / 能"),
        "A" if accepted else "B",
        (f"Receipts = {heard}. Main generation 1 → {generation}. "
         f"Order 42 was {'accepted' if accepted else 'rejected'}. "
         "A new main target invalidates the old result. A side query keeps the original target. "
         "Accepting a tool result does not start playback."
         if en else f"已回执 {heard} 块。主任务代际从 1 变为 {generation}，"
         f"42 号结果{'已接收' if accepted else '已拦截'}。"
         "改主单会使旧结果失效，只读旁路保留原目标。接收工具结果也不等于立即播报。"),
    )


def irony(variant: bool, en: bool) -> Checkpoint:
    probability = 0.75 if variant else 0.5
    result = dpi_prosody_bottleneck_loss(p_irony=probability)
    accuracy = result["bayes_acc_text"]
    bits = result["I_Y_text_bits"]
    return Checkpoint(
        (f"Literal polarity is balanced. Sarcasm independently flips intent {probability:.0%} of the time. "
         "With a perfect transcript and no other cues, which text-only strategy is optimal?"
         if en else f"字面正负各半。反讽以 {probability:.0%} 的概率独立翻转意图。"
         "转写无误且无其他线索。只看文字，哪项是最优策略？"),
        (("Trust the words, 75%", "Reverse the words, 75%", "Either rule, 50%")
         if en else ("照字面判断，对 75%", "反着判断，对 75%", "两种都对 50%")),
        "B" if probability > 0.5 else "C",
        (f"Text accuracy = {accuracy:.0%}, mutual information = {bits:.4f} bit. "
         "Compare the chance of a flip with the chance of no flip. "
         "Speaker cues or dependent flips can change the bound."
         if en else f"文字最优准确率 {accuracy:.0%}，互信息 {bits:.4f} bit。"
         "比较翻转和不翻转的概率。若说话人泄漏了意图，或反讽与字面相关，原上限就未必成立。"),
    )


def birdsong(variant: bool, en: bool) -> Checkpoint:
    tone = 9600 if variant else 6412
    peaks = []
    for rate in (8000, 16000):
        # One second of an integer-Hz cosine gives 1 Hz bins with no leakage.
        samples = np.cos(2 * np.pi * tone * np.arange(rate) / rate)
        peak = int(np.argmax(np.abs(np.fft.rfft(samples))))
        if peak != nyquist_foldover_hz(tone, rate):
            raise ValueError(f"FFT disagrees with foldover at {rate} Hz")
        peaks.append(peak)
    return Checkpoint(
        (f"Sample a {tone} Hz tone directly at 8 and 16 kHz without filtering. "
         "Which peaks appear, in that order?"
         if en else f"对 {tone} Hz 单音不加滤波，分别以 8 和 16 kHz 直接采样。两次频谱峰值依次是多少？"),
        ("1588 Hz / 6412 Hz", "1600 Hz / 9600 Hz", "1600 Hz / 6400 Hz"),
        {(1588, 6412): "A", (1600, 6400): "C"}[tuple(peaks)],
        (f"FFT peaks = {peaks[0]} and {peaks[1]} Hz. Use the distance to the nearest multiple "
         "of the sample rate. The 16 kHz channel stops at 8 kHz. "
         "For field comparisons, pair the same recording and control filtering, site and recorder."
         if en else f"频谱峰值依次为 {peaks[0]}、{peaks[1]} Hz。取原频率到最近采样率整数倍的距离。"
         "16 kHz 采样的上限是 8 kHz。做野外对照时应对同一条录音配对处理，控制滤波、地点和设备。"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=("zh", "en"), default="zh")
    parser.add_argument("--station", type=int, choices=range(1, 5), help="Run only this station.")
    parser.add_argument("--variant", action="store_true", help="Change one condition at each station.")
    parser.add_argument("--quiz", action="store_true", help="Predict before seeing each result.")
    args = parser.parse_args(argv)
    en = args.lang == "en"
    for i, case in enumerate((vowel, order, irony, birdsong), 1):
        if args.station is not None and i != args.station:
            continue
        question = case(args.variant, en)
        print(f"\n{i}. {question.prompt}")
        for letter, choice in zip("ABC", question.choices):
            print(f"  {letter}  {choice}")
        if args.quiz:
            while True:
                try:
                    guess = input("A / B / C > ").strip().upper()
                except EOFError:
                    print("Incomplete run." if en else "本次作答未完成。", file=sys.stderr)
                    return 2
                if guess in ("A", "B", "C"):
                    break
                print("Choose A, B or C." if en else "请输入 A、B 或 C。")
            if guess == question.answer:
                print("Correct." if en else "答对了。")
            else:
                print("Recheck the changed condition." if en else "请再核对改变的条件。")
        print(f"[{question.answer}] {question.feedback}")
    return 0


if __name__ == "__main__":
    # A redirected Windows console can use a code page without arrows or Han.
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
