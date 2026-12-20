"""Student TODO stubs for Chapter 14 (Evaluation, Normalizers & License Gates).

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
    """E14-01: Minimum edit distance Levenshtein alignment on arbitrary token sequences.

    The caller evaluates this function on the canonical 8-word toy pair, the
    silence-loop insertion hallucination pair, and the Chinese character CER pair.

    Args:
        ref_tokens: Reference token sequence (words for WER or characters for CER).
        hyp_tokens: Hypothesis token sequence (words for WER or characters for CER).
    """
    raise StudentTodoError(
        "E14-01",
        equation=(
            "error_rate = (n_sub + n_del + n_ins) / n_ref (0.0 if n_ref == 0 and len(hyp) == 0); "
            "n_correct + n_sub + n_del == n_ref; n_correct + n_sub + n_ins == len(hyp)"
        ),
        hint_zh=(
            "实现标准 (len(ref)+1) x (len(hyp)+1) 动态规划最小编辑距离与回溯。"
            "相等时优先走对角线 (n_correct += 1)，否则在替换、删除、插入中取最小代价路径。"
            "无需在此函数内四舍五入，调用方会统一保留 4 位小数。"
        ),
        hint_en=(
            "Build the (m+1) x (n+1) DP edit-distance matrix and backtrace from (m, n) to (0, 0). "
            "When ref_tokens[i-1] == hyp_tokens[j-1], step diagonally (n_correct += 1); otherwise "
            "take the minimum-cost transition among substitution (n_sub += 1), deletion (n_del += 1), "
            "and insertion (n_ins += 1). Do not round error_rate here; the caller rounds to 4 decimals."
        ),
        expected_contract=(
            "dict with keys: n_ref (int), n_correct (int), n_sub (int), "
            "n_del (int), n_ins (int), error_rate (float)"
        ),
    )


def todo_e14_10_four_layer_license_audit(
    stacks: dict[str, Sequence[dict[str, Any]]],
    license_catalog: dict[str, dict[str, Any]],
    policy: dict[str, Any],
) -> dict[str, Any]:
    """E14-10: Four-layer commercial license gate audit across open voice stacks.

    Args:
        stacks: Mapping from stack key to list of component dicts (each with 'name'
            and optional layer overrides 'code', 'weight', 'data', 'dep').
        license_catalog: Mapping from component name to its 4-layer license tag dict
            with keys 'code', 'weight', 'data', 'dep'.
        policy: Policy dict with keys such as commercial (bool), on_device_edge (bool),
            framework (str), revenue_arr_usd (int/float), and optional allow_custom_aup,
            allow_strong_copyleft, dau, baichuan_written_license.
    """
    raise StudentTodoError(
        "E14-10",
        equation=(
            "overall_verdict = max_rank(layer_verdict for comp in stack for layer in {code, weight, data, dep}); "
            "rank: PASS=0 < WARN=1 < BLOCK=2 (empty stack -> BLOCK)"
        ),
        hint_zh=(
            "对每个组件从 license_catalog 补全缺失的四层标签 (空白或缺失记为 'Unknown')，"
            "按以下优先级判定单层 (verdict): "
            "1) commercial 且词边界匹配 NC/NonCommercial/Non-Commercial/Research-Only/Academic-Only -> BLOCK; "
            "2) 强著佐权 GPL-2.0/GPL-3.0/AGPL-3.0 -> BLOCK (commercial 且非 allow_strong_copyleft) 否则 WARN; "
            "3) Baichuan-Community-1M-DAU / Written-Commercial-Approval -> BLOCK (commercial 且 (dau>=1M 或未授权)) 否则 WARN; "
            "4) NVIDIA-Open-Model-License / Gemma-Terms-AUP -> WARN (若 allow_custom_aup=True) 否则 BLOCK; "
            "5) LiveKit-Agents-Only / LiveKit-Framework-Lock -> BLOCK (framework != 'livekit') 否则 WARN; "
            "6) NoCompete-NoEdge / Apache-2.0+NoCompete-NoEdge / Agora-Restriction -> BLOCK (on_device_edge 或 commercial); "
            "7) Community-Cap-10M-ARR -> BLOCK (commercial 且 arr>=10M) 否则 WARN; "
            "8) CC-BY-4.0 -> WARN; "
            "9) 白名单宽松标签 (MIT/Apache-2.0/BSD-2-Clause/BSD-3-Clause/ISC/NCSA/CC0-1.0/MPL-2.0/Unlicense/Clean-Commercial/Permissive-Synthetic) "
            "或 (layer=='dep' 且 tag=='None') -> PASS; "
            "10) 其余未知标签 fail-closed: commercial -> BLOCK 否则 WARN。"
        ),
        hint_en=(
            "For each stack and component, resolve layers ('code','weight','data','dep') from "
            "component dict falling back to license_catalog[name] (empty/missing -> 'Unknown'). "
            "Single-layer rules: (1) commercial & token-boundary regex "
            "(?<![A-Za-z0-9])(NC|NonCommercial|Non-Commercial|Research-Only|Academic-Only)(?![A-Za-z0-9]) -> BLOCK; "
            "(2) strong copyleft (GPL-2.0/3.0, AGPL-3.0) -> BLOCK if commercial and not allow_strong_copyleft else WARN; "
            "(3) Baichuan-Community-1M-DAU/Written-Commercial-Approval -> BLOCK if commercial and (dau>=1e6 or not baichuan_written_license) else WARN; "
            "(4) NVIDIA-Open-Model-License / Gemma-Terms-AUP -> WARN if allow_custom_aup (default True) else BLOCK; "
            "(5) LiveKit-Agents-Only / LiveKit-Framework-Lock -> BLOCK if framework.lower()!='livekit' else WARN; "
            "(6) NoCompete-NoEdge / Apache-2.0+NoCompete-NoEdge / Agora-Restriction -> BLOCK if on_device_edge or commercial; "
            "(7) Community-Cap-10M-ARR -> BLOCK if commercial and revenue_arr_usd>=1e7 else WARN; "
            "(8) CC-BY-4.0 -> WARN; "
            "(9) permissive tags {MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, NCSA, CC0-1.0, MPL-2.0, Unlicense, "
            "Clean-Commercial, Permissive-Synthetic} or (layer=='dep' and tag=='None') -> PASS; "
            "(10) unknown tags fail-closed -> BLOCK if commercial else WARN. "
            "Aggregate worst verdict per stack, then return n_blocked and n_shippable (= count != 'BLOCK')."
        ),
        expected_contract=(
            "dict with keys: verdicts (dict[str, str] mapping stack key to PASS/WARN/BLOCK), "
            "n_blocked (int), n_shippable (int)"
        ),
    )
