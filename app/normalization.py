"""变异校验与参考左对齐归一化（纯函数，不依赖 Flask）。

支持的变异形式（均为 ACGT 大写、1-based 坐标）：
  * 单碱基替换：len(REF)==1 且 len(ALT)==1，REF != ALT
  * 带锚碱基的纯插入：len(REF)==1 且 len(ALT)>=2，且 ALT[0] == REF
  * 带锚碱基的纯缺失：len(REF)>=2 且 len(ALT)==1，且 REF[0] == ALT

一行 TSV 可含多个 ALT（逗号分隔，按书写顺序从 1 编号，0 表示 REF）：
  * 每个 ALT 都按上述单 ALT 规则校验并归一化，同一行的规范变异须互异；
  * 多 ALT 行的 GT 为两个用 / 隔开的有效编号（至少一个非零），
    只有 GT 指到的 ALT 视为「检出」，如 1/2 表示检出第 1、2 个 ALT；
  * 单 ALT 行保持旧规则：GT 仅允许 0/1 或 1/1。

归一化采用经典 left-align 流程（与 bcftools norm / vt normalize 等价）：
  1. 不断去掉两个等位基因相同的末尾碱基；
  2. 无法去尾时，把事件整体左移一位，在两个等位基因前补参考前缀碱基；
  3. 到达参考起点后，若出现空等位基因则向右补一个参考碱基重新锚定；
  4. 最后去除共同前缀（每条等位基因至少保留 1 个碱基）。
同一次插入/缺失在重复序列中无论以何种坐标书写，归一化结果都唯一。
"""

from __future__ import annotations

ACGT = frozenset("ACGT")
VALID_GTS = ("0/1", "1/1")  # 单 ALT 行的合法 GT（保持旧行为）
MAX_NAME_LEN = 128


class ValidationError(Exception):
    """输入数据不合法；message 可直接展示给用户。"""


# --------------------------------------------------------------------------- #
# 参考序列
# --------------------------------------------------------------------------- #
def parse_reference(raw: bytes | str) -> str:
    """解析参考序列上传内容，支持纯文本和单记录 FASTA。仅接受大写 ACGT。"""
    text = _decode(raw)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValidationError("参考序列为空。")

    is_fasta = any(line.startswith(">") for line in lines)
    if is_fasta:
        headers = [line for line in lines if line.startswith(">")]
        if len(headers) != 1:
            raise ValidationError("FASTA 参考序列只能包含一条记录（仅允许一个 '>' 标题行）。")
        seq = "".join(line for line in lines if not line.startswith(">"))
    else:
        seq = "".join(lines)  # 去掉所有空白/换行

    if not seq:
        raise ValidationError("参考序列为空。")
    bad = sorted(set(seq) - ACGT)
    if bad:
        raise ValidationError(
            "参考序列只允许包含大写 A/C/G/T，发现非法字符：" + " ".join(bad[:10])
        )
    return seq


# --------------------------------------------------------------------------- #
# TSV
# --------------------------------------------------------------------------- #
def parse_tsv(raw: bytes | str) -> list[dict]:
    """解析样本 TSV，返回原始行列表。

    可选首行表头（首列不是整数即视为表头）。空行跳过。
    每行必须恰好 4 列：POS(1-based)、REF、ALT、GT。
    ALT 列可含多个等位基因（逗号分隔），此处保留原始字符串，
    拆分与校验在 validate_and_normalize 中完成。
    """
    text = _decode(raw)
    rows: list[dict] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        fields = [f.strip() for f in line.split("\t")]
        if not rows and fields and not _is_int(fields[0]):
            # 首行且首列不是数字 -> 视为表头
            continue
        if len(fields) != 4:
            raise ValidationError(f"第 {lineno} 行：应为 4 列（POS\\tREF\\tALT\\tGT），实际 {len(fields)} 列。")
        pos_s, ref, alt, gt = fields
        if not _is_int(pos_s):
            raise ValidationError(f"第 {lineno} 行：POS 必须是正整数，收到 '{pos_s}'。")
        rows.append(
            {"lineno": lineno, "pos": int(pos_s), "ref": ref, "alt": alt, "gt": gt}
        )
    if not rows:
        raise ValidationError("TSV 中没有任何变异记录。")
    return rows


def validate_and_normalize(rows: list[dict], ref_seq: str) -> list[dict]:
    """逐行核对 REF、校验每个 ALT 并左对齐归一化。

    一行可含多个 ALT（逗号分隔，从 1 编号，0 表示 REF）：
      * 每个 ALT 都按原规则校验并归一化，同一行的规范变异须互异；
      * 只有 GT 指到的 ALT 视为「检出」并入库，携带拷贝数（1 或 2）；
      * 同一样本重复检出同一规范变异（同一规范坐标）-> 整份文件拒绝。
    返回 [{pos, ref, alt, gt, kind, copies,
           orig_pos, orig_ref, orig_alt, orig_line}, ...]。
    """
    genome_len = len(ref_seq)
    seen: dict[tuple, int] = {}  # 已检出的规范键 -> 首次出现的行号
    result: list[dict] = []

    for row in rows:
        lineno = row["lineno"]
        pos, ref, alt_field, gt = row["pos"], row["ref"], row["alt"], row["gt"]

        if not ref or not alt_field:
            raise ValidationError(f"第 {lineno} 行：REF/ALT 不能为空。")
        if set(ref) - ACGT:
            raise ValidationError(f"第 {lineno} 行：REF 只允许大写 A/C/G/T。")
        alts = alt_field.split(",")
        if any(not a for a in alts):
            raise ValidationError(
                f"第 {lineno} 行：ALT 列表中存在空等位基因（多个 ALT 用逗号分隔）。"
            )
        if any(set(a) - ACGT for a in alts):
            raise ValidationError(f"第 {lineno} 行：ALT 只允许大写 A/C/G/T。")
        if pos < 1:
            raise ValidationError(f"第 {lineno} 行：POS 必须从 1 开始计数。")

        copies_by_alt = _parse_gt(gt, len(alts), lineno)

        end = pos + len(ref) - 1
        if end > genome_len:
            raise ValidationError(
                f"第 {lineno} 行：变异结束位置 {end} 超出参考序列长度 {genome_len}。"
            )
        actual = ref_seq[pos - 1 : pos - 1 + len(ref)]
        if actual != ref:
            raise ValidationError(
                f"第 {lineno} 行：REF 核对失败，参考序列 {pos}-{end} 位为 '{actual}'，上传为 '{ref}'。"
            )

        # 每个 ALT（无论是否被 GT 指到）都按原规则校验并归一化；
        # 同一行的规范变异须互异。
        canonical: list[dict] = []
        row_keys: set[tuple] = set()
        for idx, alt in enumerate(alts, start=1):
            where = (
                f"第 {lineno} 行"
                if len(alts) == 1
                else f"第 {lineno} 行第 {idx} 个 ALT"
            )
            kind = _classify(ref, alt, where)
            if kind == "INS" and alt[0] != ref:
                raise ValidationError(f"{where}：插入的锚碱基必须与 REF 相同。")
            if kind == "DEL" and ref[0] != alt:
                raise ValidationError(f"{where}：缺失的锚碱基必须与 ALT 相同。")
            key = normalize_variant(pos, ref, alt, ref_seq)
            if key in row_keys:
                raise ValidationError(
                    f"第 {lineno} 行：多个 ALT 归一化后为同一规范变异 "
                    f"({key[0]}:{key[1]}>{key[2]})，同一行的规范变异须互异，整份文件已拒绝。"
                )
            row_keys.add(key)
            canonical.append({"idx": idx, "kind": kind, "key": key})

        # 只检出 GT 指到的变异；同一样本内不得重复检出同一规范变异
        for item in canonical:
            idx = item["idx"]
            if idx not in copies_by_alt:
                continue
            npos, nref, nalt = item["key"]
            if item["key"] in seen:
                raise ValidationError(
                    f"第 {lineno} 行：归一化后与第 {seen[item['key']]} 行为同一变异 "
                    f"({npos}:{nref}>{nalt})，同一样本不允许重复变异，整份文件已拒绝。"
                )
            seen[item["key"]] = lineno
            result.append(
                {
                    "pos": npos,
                    "ref": nref,
                    "alt": nalt,
                    "gt": gt,
                    "kind": item["kind"],
                    "copies": copies_by_alt[idx],
                    "orig_pos": pos,
                    "orig_ref": ref,
                    "orig_alt": alt_field,
                    "orig_line": lineno,
                }
            )
    return result


def normalize_variant(pos: int, ref: str, alt: str, genome: str) -> tuple[int, str, str]:
    """把一个已通过校验的带锚变异左对齐到规范表示。

    左对齐过程中若在参考起点出现无法重新锚定的空等位基因
    （例如参考首位碱基上的纯重复插入），回退到最后一个合法的带锚状态，
    保证任何合法带锚输入都能得到合法的带锚规范表示。
    """
    # 单碱基替换不存在等价滑动，直接返回
    if len(ref) == 1 and len(alt) == 1:
        return pos, ref, alt

    last_anchored = (pos, ref, alt)
    while True:
        # 1) 去除共同后缀
        if ref and alt and ref[-1] == alt[-1]:
            ref, alt = ref[:-1], alt[:-1]
            if ref and alt:
                last_anchored = (pos, ref, alt)
            continue
        # 2) 无法去尾：左移并补参考前缀碱基
        if pos > 1:
            pos -= 1
            base = genome[pos - 1]
            ref = base + ref
            alt = base + alt
            last_anchored = (pos, ref, alt)
            continue
        # 3) 已到参考起点
        if ref and alt:
            break
        # 空等位基因且无法向左取锚：回退到最后一个合法带锚状态
        pos, ref, alt = last_anchored
        break

    # 4) 去除共同前缀，每个等位基因至少保留一个锚碱基
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref, alt = ref[1:], alt[1:]
        pos += 1

    return pos, ref, alt


# --------------------------------------------------------------------------- #
# 内部工具
# --------------------------------------------------------------------------- #
def _parse_gt(gt: str, n_alts: int, lineno: int) -> dict[int, int]:
    """校验 GT 并返回 {ALT 编号: 拷贝数}（仅含被 GT 指到的 ALT）。

    单 ALT 行保持旧规则：仅允许 0/1 或 1/1；
    多 ALT 行：两个用 / 隔开的有效编号（0 表示 REF，1..N 对应各 ALT），
    至少一个非零；同一编号出现两次即该 ALT 检出两个拷贝。
    """
    if n_alts == 1:
        if gt not in VALID_GTS:
            raise ValidationError(f"第 {lineno} 行：GT 只允许 0/1 或 1/1，收到 '{gt}'。")
        return {1: 2 if gt == "1/1" else 1}

    parts = gt.split("/")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValidationError(
            f"第 {lineno} 行：多 ALT 行的 GT 必须是两个用 / 隔开的编号"
            f"（0 表示 REF，1-{n_alts} 对应各 ALT），收到 '{gt}'。"
        )
    a, b = int(parts[0]), int(parts[1])
    if a > n_alts or b > n_alts:
        raise ValidationError(
            f"第 {lineno} 行：GT 编号超出范围，本行共 {n_alts} 个 ALT"
            f"（0 表示 REF，1-{n_alts} 为有效编号），收到 '{gt}'。"
        )
    if a == 0 and b == 0:
        raise ValidationError(
            f"第 {lineno} 行：GT 的两个编号不能都为 0（至少一个非零），收到 '{gt}'。"
        )
    copies: dict[int, int] = {}
    for i in (a, b):
        if i:
            copies[i] = copies.get(i, 0) + 1
    return copies


def _classify(ref: str, alt: str, where: str) -> str:
    if len(ref) == 1 and len(alt) == 1:
        if ref == alt:
            raise ValidationError(f"{where}：REF 与 ALT 相同，不是变异。")
        return "SNP"
    if len(ref) == 1 and len(alt) >= 2:
        return "INS"
    if len(ref) >= 2 and len(alt) == 1:
        return "DEL"
    raise ValidationError(
        f"{where}：仅支持单碱基替换、带锚碱基的纯插入或纯缺失；"
        f"收到 REF='{ref}' ALT='{alt}'。"
    )


def _is_int(value: str) -> bool:
    return value.isdigit() and int(value) > 0


def _decode(raw: bytes | str) -> str:
    if isinstance(raw, bytes):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationError(f"文件不是合法的 UTF-8 文本：{exc}") from exc
    return raw
