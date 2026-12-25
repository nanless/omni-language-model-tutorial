"""Student TODO stubs for Chapter 15 (package ch14; Evaluation, Normalizers & License Gates).

Implement each ``todo_*`` function using pure Python / NumPy. Do NOT import
target solution functions from ``codes.chapters.ch14.core``.
"""

from __future__ import annotations

from typing import Any, Sequence

try:
    from codes.chapters.ch00.cli_runner import StudentTodoError
except ImportError:

    class StudentTodoError(NotImplementedError):
        """Raised when a student micro-lab TODO function is not yet implemented."""

        def __init__(
            self,
            todo_id: str,
            *,
            equation: str = "",
            hint_zh: str = "",
            hint_en: str = "",
            expected_contract: str = "",
        ) -> None:
            self.todo_id = todo_id
            self.equation = equation
            self.hint_zh = hint_zh
            self.hint_en = hint_en
            self.expected_contract = expected_contract
            msg = f"[{todo_id}] Not implemented yet."
            if equation:
                msg += f" Equation: {equation}"
            if hint_en:
                msg += f" Hint: {hint_en}"
            super().__init__(msg)


def todo_e14_01_levenshtein_wer_cer(
    ref_tokens: Sequence[str],
    hyp_tokens: Sequence[str],
) -> dict[str, Any]:
    """E15-01: Minimum edit distance Levenshtein alignment on arbitrary token sequences.

    Implements Ch. 15 §15.3.1, Eq. (15-2), Eq. (15-3), and Eq. (15-4).
    The caller evaluates this function on the canonical 8-word toy pair, the
    silence-loop insertion hallucination pair, and the Chinese character CER pair.

    Args:
        ref_tokens: 1D sequence of reference ``str`` tokens (words for WER or chars for CER),
            length ``n_ref >= 0``.
        hyp_tokens: 1D sequence of hypothesis ``str`` tokens, length ``n_hyp >= 0``.

    Returns:
        dict[str, Any] with keys:
            - ``n_ref`` (int): reference token count
            - ``n_correct`` (int): exact matches
            - ``n_sub`` (int): substitutions
            - ``n_del`` (int): deletions
            - ``n_ins`` (int): insertions
            - ``error_rate`` (float): unrounded ``(n_sub + n_del + n_ins) / n_ref``
              (``0.0`` when both sequences are empty; caller rounds to 4 decimals)
    """
    raise StudentTodoError(
        "E15-01",
        equation=(
            "Ch. 15 §15.3.1, Eq. (15-2)–(15-4): Levenshtein minimum edit distance DP recurrence, "
            "WER/CER error rate, and alignment conservation laws."
        ),
        hint_zh=(
            "按式 (15-3) 实现标准 (n_ref + 1) x (n_hyp + 1) 动态规划最小编辑距离与回溯。"
            "相等时优先走对角线 (n_correct += 1)，否则在替换、删除、插入中取最小代价路径。"
            "按式 (15-4) 校验守恒律：n_correct + n_sub + n_del == n_ref 且 n_correct + n_sub + n_ins == n_hyp。"
            "若参考与假设均为空序列，error_rate 返回 0.0；无需在此函数内四舍五入，调用方统一保留 4 位小数。"
        ),
        hint_en=(
            "Build the (n_ref + 1) x (n_hyp + 1) DP edit-distance matrix per Eq. (15-3) and backtrace "
            "from (n_ref, n_hyp) to (0, 0). When the reference and hypothesis tokens match, step diagonally "
            "(correct); otherwise follow the minimum-cost transition among substitution, deletion, and insertion. "
            "Verify the Eq. (15-4) conservation laws. Return error_rate = 0.0 if both sequences are empty. "
            "Do not round error_rate here; the caller rounds to 4 decimal places."
        ),
        expected_contract=(
            "dict with keys: n_ref (int), n_correct (int), n_sub (int), "
            "n_del (int), n_ins (int), error_rate (float, unrounded)"
        ),
    )


def todo_e14_10_four_layer_license_audit(
    stacks: dict[str, Sequence[dict[str, Any]]],
    license_catalog: dict[str, dict[str, Any]],
    policy: dict[str, Any],
) -> dict[str, Any]:
    """E15-10: Four-layer commercial license gate audit across open voice stacks.

    Implements the max-rank veto propagation law in Ch. 15 §15.5.1, Eq. (15-9).

    Args:
        stacks: ``dict[str, Sequence[dict[str, Any]]]`` mapping stack key to component dicts,
            each containing ``'name'`` (``str``) and optional layer overrides
            ``'code'``, ``'weight'``, ``'data'``, ``'dep'`` (``str``).
        license_catalog: ``dict[str, dict[str, Any]]`` mapping component name to its 4-layer
            license tag dict with keys ``'code'``, ``'weight'``, ``'data'``, ``'dep'`` (``str``).
        policy: ``dict[str, Any]`` with policy keys ``commercial`` (``bool``),
            ``on_device_edge`` (``bool``), ``framework`` (``str``),
            ``revenue_arr_usd`` (``int``/``float``), and optional ``allow_custom_aup`` (``bool``),
            ``allow_strong_copyleft`` (``bool``), ``dau`` (``int``/``float``),
            ``baichuan_written_license`` (``bool``).

    Returns:
        dict[str, Any] with keys:
            - ``verdicts`` (``dict[str, str]``): mapping stack key to ``'PASS'`` / ``'WARN'`` / ``'BLOCK'``
            - ``n_blocked`` (``int``): count of stacks with verdict ``'BLOCK'``
            - ``n_shippable`` (``int``): count of stacks with verdict ``!= 'BLOCK'``
    """
    raise StudentTodoError(
        "E15-10",
        equation=(
            "Ch. 15 §15.5.1, Eq. (15-9): four-layer max-rank veto propagation "
            "(PASS=0 < WARN=1 < BLOCK=2; empty stack fails closed to BLOCK)."
        ),
        hint_zh=(
            "对每个组件从 license_catalog 补全缺失的四层标签（code/weight/data/dep；空白或缺失记为 'Unknown'），"
            "按以下优先级判定单层结论："
            "1) commercial 且按 ASCII 字母数字词边界匹配 NC / NonCommercial / Non-Commercial / Research-Only / Academic-Only -> BLOCK；"
            "2) 强著佐权 GPL-2.0 / GPL-3.0 / AGPL-3.0 -> commercial 且未设 allow_strong_copyleft 时 BLOCK，否则 WARN；"
            "3) Baichuan-Community-1M-DAU / Written-Commercial-Approval -> commercial 且 (dau >= 1M 或未获书面授权) 时 BLOCK，否则 WARN；"
            "4) NVIDIA-Open-Model-License / Gemma-Terms-AUP -> allow_custom_aup 为真（默认 True）时 WARN，否则 BLOCK；"
            "5) LiveKit-Agents-Only / LiveKit-Framework-Lock -> 框架非 livekit（忽略大小写）时 BLOCK，否则 WARN；"
            "6) NoCompete-NoEdge / Apache-2.0+NoCompete-NoEdge / Agora-Restriction -> on_device_edge 或 commercial 时 BLOCK；"
            "7) Community-Cap-10M-ARR -> commercial 且 revenue_arr_usd >= 10M 时 BLOCK，否则 WARN；"
            "8) CC-BY-4.0 -> WARN；"
            "9) 白名单宽松标签（MIT / Apache-2.0 / BSD-2-Clause / BSD-3-Clause / ISC / NCSA / CC0-1.0 / MPL-2.0 / Unlicense / "
            "Clean-Commercial / Permissive-Synthetic）或（layer 为 'dep' 且标签为 'None'）-> PASS；"
            "10) 其余未知标签按默认阻断（fail-closed）：commercial -> BLOCK，否则 WARN。"
        ),
        hint_en=(
            "For each stack and component, resolve layers ('code', 'weight', 'data', 'dep') from the "
            "component dict falling back to license_catalog (empty or missing -> 'Unknown'). "
            "Apply single-layer policy rules in priority order: "
            "(1) commercial with ASCII-alphanumeric token-boundary match on NC, NonCommercial, Non-Commercial, "
            "Research-Only, or Academic-Only -> BLOCK; "
            "(2) strong copyleft (GPL-2.0, GPL-3.0, AGPL-3.0) -> BLOCK if commercial and not allow_strong_copyleft else WARN; "
            "(3) Baichuan-Community-1M-DAU or Written-Commercial-Approval -> BLOCK if commercial and "
            "(dau >= 1e6 or no baichuan_written_license) else WARN; "
            "(4) NVIDIA-Open-Model-License or Gemma-Terms-AUP -> WARN if allow_custom_aup (default True) else BLOCK; "
            "(5) LiveKit-Agents-Only or LiveKit-Framework-Lock -> BLOCK if framework (case-insensitive) is not 'livekit' else WARN; "
            "(6) NoCompete-NoEdge, Apache-2.0+NoCompete-NoEdge, or Agora-Restriction -> BLOCK if on_device_edge or commercial; "
            "(7) Community-Cap-10M-ARR -> BLOCK if commercial and revenue_arr_usd >= 1e7 else WARN; "
            "(8) CC-BY-4.0 -> WARN; "
            "(9) permissive tags {MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, NCSA, CC0-1.0, MPL-2.0, Unlicense, "
            "Clean-Commercial, Permissive-Synthetic} or ('None' on the 'dep' layer) -> PASS; "
            "(10) unknown tags fail closed -> BLOCK if commercial else WARN. "
            "Per Eq. (15-9), aggregate the worst verdict per stack (empty stack -> BLOCK), then count "
            "n_blocked and n_shippable (verdict != 'BLOCK')."
        ),
        expected_contract=(
            "dict with keys: verdicts (dict[str, str] mapping stack key to PASS/WARN/BLOCK), "
            "n_blocked (int), n_shippable (int)"
        ),
    )
