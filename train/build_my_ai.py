"""strong_ai.py と学習した点数表から、my_ai.py (スロースタート AI) を作る。

    python train/build_my_ai.py

my_ai.py に入るもの:
- strong_ai.py の探索エンジン (反復深化 αβ・Multi-ProbCut・評価・終盤の読み切り)
- strong_ai_weights.bin の点数表は埋め込まず、my_ai.py と同じフォルダに置いて読む (無くても動く)
- スロースタート AI の処理 (仕様書 A-7_33%メガネ)
点数表を学習し直したら、このスクリプトを実行し直す。
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HEADER = '''"""スロースタート AI: 最初の方は詰めが甘いが、途中から本気を出す AI。

    python play.py

仕様書 (A-7_33%メガネ) に基づく。探索エンジンはこのファイルに入っている。
学習した点数表 strong_ai_weights.bin をこのファイルと同じフォルダ (無ければ今のフォルダ) に置くと使い、
無ければ手作りの評価だけで打つ (このファイル 1 つでも動く。点数表があると強い)。
このファイルは train/build_my_ai.py で strong_ai.py と strong_ai_weights.bin から作っている。
- 普通の手 (normal) から強い手 (strong) に移行する。
  切り替えるのは、自分の手番が random[1-5] + 3 回目 (4〜8 手目のどこか) になったとき。
- normal のとき:
    * 角の周り (X 打ち・C 打ち) には打たない (それしか無いときは除く)。
    * 打てる手を全部読んで評価し、最悪の手を除外してから、評価値が ±NORMAL_RANDOM_RANGE 以内の手があれば
      その中からランダムに選ぶ。無ければ評価値が 0 に近い手を選ぶ
      (序盤で勝負が決まらないよう、互角を保つ)。NORMAL_POLICY = "plus" で 0 以上で一番小さい手
      (200 局の比較で勝率 46.5%、強くならなかった)、"median" で中央値の手を選ぶ。
    * 最善手以外も正確に評価する (NORMAL_TIME_LIMIT 秒)。
- strong のとき: strong_ai.py と同じ選び方 (反復深化 αβ + Multi-ProbCut + 学習した評価、
  残り ENDGAME_EMPTIES マス以下は勝ち負けの読み切り)。
- 角 [0,0] [0,7] [7,0] [7,7] に打てるなら、どちらのモードでも優先して取る。
- 毎手、コマンドプロンプトに次の内容を出力する (VERBOSE):
    相手が打った手と返したコマの数 (パスも)、自分の手番とモード、
    置ける場所ごとの「返すコマの数・評価値・種類・判定」の一覧、選んだ手と理由。
"""

import random
import sys

# --- スロースタート AI の設定 ---
NORMAL_POLICY = "zero"      # "zero": 評価値が 0 に近い手 / "plus": 0 以上で一番小さい手 / "median": 中央値の手
NORMAL_RANDOM_RANGE = 5.0   # normal のとき、評価値がこの範囲 (±石数) の手があればその中からランダムに選ぶ。0 で使わない
NORMAL_TIME_LIMIT = 1.0     # normal のときに全部の手を評価する時間 (秒)
STRONG_TIME_LIMIT = 2.0     # strong のとき、中盤に読む時間 (秒)
STRONG_ENDGAME_TIME_LIMIT = 5.0  # strong のとき、残り 20 マス以下で読み切る時間の上限 (秒)
SWITCH_RANDOM = (1, 5)      # 切り替える手番 = random[1-5] + SWITCH_OFFSET
SWITCH_OFFSET = 3
VERBOSE = True              # 状況を詳しく出力する
REFERENCE_TIME_LIMIT = 0.2  # strong のとき、表示用の参考値を読む時間 (秒)。手の選び方には使わない

# ======================================================================
# 探索エンジン (strong_ai.py と同じ)
# ======================================================================
'''

EMBEDDED_LOADER = '''

_weights_status = ["まだ読んでいない"]


def _load_weights_near():
    """点数表 (strong_ai_weights.bin) を、このファイルと同じフォルダ、無ければ今のフォルダから読む。
    見つからない・壊れているときは None を返し、手作りの評価だけで打つ。"""
    import os

    dirs = []
    try:
        dirs.append(os.path.dirname(os.path.abspath(__file__)))
    except NameError:
        pass
    dirs.append(os.getcwd())
    for d in dirs:
        path = os.path.join(d, WEIGHTS_FILE)
        if os.path.exists(path):
            try:
                w = load_learned_weights(path)
            except Exception:
                w = None
            if w is not None:
                _weights_status[0] = f"学習した点数表を使う ({path})"
                return w
            _weights_status[0] = f"{path} が読めないので、手作りの評価だけで打つ"
            return None
    _weights_status[0] = f"{WEIGHTS_FILE} が見つからないので、手作りの評価だけで打つ (置くと強くなる)"
    return None
'''

SLOW_START = '''

# ======================================================================
# スロースタート AI
# ======================================================================

class _State:
    """1 局の間だけ覚えておくこと。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.turn = 0              # 自分が何手目か
        self.switch_at = random.randint(*SWITCH_RANDOM) + SWITCH_OFFSET
        self.last_discs = 0
        self.after = None          # 自分が打った直後の局面 (自分の石, 相手の石)


_state = _State()


def _log(msg=""):
    """コマンドプロンプトに出力する。表示できない文字は ? に置き換えて、止まらないようにする。"""
    if not VERBOSE:
        return
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "utf-8"
        print(msg.encode(enc, "replace").decode(enc), flush=True)


def _corner_squares(w, h):
    return {(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)}


def _near_corner_squares(w, h):
    """角の周り: 角が空いているかに関係なく、角に隣接する X 打ち・C 打ちのマス。"""
    near = set()
    for cx, cy in _corner_squares(w, h):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                x, y = cx + dx, cy + dy
                if (dx or dy) and 0 <= x < w and 0 <= y < h:
                    near.add((x, y))
    return near


def _to_bits(board, w, h):
    p = o = 0
    for y in range(h):
        for x in range(w):
            if board[y][x] == 1:
                p |= 1 << (y * w + x)
            elif board[y][x] == -1:
                o |= 1 << (y * w + x)
    return p, o


def _xy(b, w):
    i = b.bit_length() - 1
    return [i % w, i // w]


def _to_disc(v):
    """探索の値を「石何個分」に直す (読み切った値は実際の石差)。"""
    return v / EXACT_SCALE if abs(v) >= MPC_GUARD else v / 100


def _get_engine(h, w):
    eng = _engines.get((h, w))
    if eng is None:
        eng = _engines[(h, w)] = Engine(h, w)
    return eng


def _report_opponent(eng, p, o, w):
    """前の自分の手からの変化を見て、相手が打った手を出力する。"""
    if _state.after is None:
        _log("  相手の手: (この対局で最初の自分の手番)")
        return
    p0, o0 = _state.after
    placed = (p | o) & ~(p0 | o0)
    n_opp_moves = eng.moves(o0, p0).bit_count()
    if not placed:
        _log(f"  相手の手: パス (相手が置ける場所は {n_opp_moves} か所)")
        return
    flipped = (p0 & o).bit_count()
    squares = []
    x = placed
    while x:
        b = x & -x
        x ^= b
        squares.append(_xy(b, w))
    if len(squares) == 1:
        _log(f"  相手の手: {squares[0]} (返したコマ {flipped}、相手が置けた場所 {n_opp_moves} か所)")
    else:
        _log(f"  相手の手: {', '.join(map(str, squares))} の {len(squares)} 手 (その間こちらはパス、返されたコマ 合計 {flipped})")


def _w(s):
    """表示幅 (全角は 2)。"""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(ch) in "WFA" else 1 for ch in s)


def _rj(s, n):
    return " " * max(0, n - _w(s)) + s


def _lj(s, n):
    return s + " " * max(0, n - _w(s))


def _print_table(rows):
    """置ける場所の一覧を表にして出力する。rows: [(手, 返すコマ, 評価値の文字, 種類, 判定), ...]"""
    _log("    手       返すコマ   評価値      種類        判定")
    for mv, fl, ev, kind, verdict in rows:
        _log(f"    [{mv[0]},{mv[1]}]    {fl:>3}      {ev:>8}    {kind:<8}    {verdict}")


def _evaluate_all(eng, p, o, cand_bits, time_limit, max_depth=None):
    """候補の手を全部、窓を狭めずに読んで正確に評価する。時間内 (かつ max_depth 以内) に読み終えた一番深い値を返す。"""
    start = time.perf_counter()
    eng.deadline = start + time_limit
    empties = eng.n - (p | o).bit_count()
    scores, prev, depth_done = {}, {}, 0
    for depth in range(1, min(empties, max_depth or empties) + 1):
        cur = {}
        try:
            for b in cand_bits:
                f = eng.flips(p, o, b)
                cur[b] = -eng.search(o & ~f, p | b | f, depth - 1, -INF, INF, False)
        except _Timeout:
            break
        prev, scores, depth_done = scores, cur, depth
        if time.perf_counter() - start > time_limit * 0.4:
            break  # 次の深さは間に合わない見込み
    if not scores:  # 1 手分も読めなかったときは、局面の評価だけで決める
        for b in cand_bits:
            f = eng.flips(p, o, b)
            scores[b] = -eng.evaluate(o & ~f, p | b | f)
    return {b: _even_odd_avg(v, prev.get(b)) for b, v in scores.items()}, depth_done


def _even_odd_avg(v, v_prev):
    """読みの深さが偶数か奇数かで評価値が上下にぶれる (最後に打った側が 2〜3 石分有利に見える) ので、
    1 手浅い読みの値と平均して打ち消す。読み切った値はそのまま使う。"""
    if v_prev is None or abs(v) >= MPC_GUARD or abs(v_prev) >= MPC_GUARD:
        return _to_disc(v)
    return _to_disc((v + v_prev) / 2)


def _strong_midgame(eng, p, o, legal_bits):
    """strong 用 (中盤): strong_ai の反復深化と同じ手順で選ぶ。(手, 各手の値, 読んだ深さ, 秒) を返す。"""
    start = time.perf_counter()
    eng.deadline = start + STRONG_TIME_LIMIT
    eng.nodes = 0
    if len(eng.tt) > 2_000_000:
        eng.tt.clear()
    root = eng.order(p, o, legal_bits, 3, 0)
    empties = eng.n - (p | o).bit_count()
    best, scores, depth_done = root[0], {}, 0
    prev_best_v = None  # 1 手浅い読みでの最善の値 (偶数・奇数のぶれを打ち消す表示用)
    for depth in range(1, empties + 1):
        cur_best, cur = 0, {}
        try:
            alpha = -INF
            for i, b in enumerate(root):
                f = eng.flips(p, o, b)
                np_, no = p | b | f, o & ~f
                if i == 0:
                    v = -eng.search(no, np_, depth - 1, -INF, -alpha, False)
                else:
                    v = -eng.search(no, np_, depth - 1, -alpha - 1, -alpha, False)
                    if v > alpha:
                        v = -eng.search(no, np_, depth - 1, -INF, -v, False)
                cur[b] = v
                if v > alpha:
                    alpha, cur_best = v, b
        except _Timeout:
            if cur_best:
                best = cur_best
            break
        if scores:
            prev_best_v = scores[best]
        best, scores, depth_done = cur_best, cur, depth
        root.sort(key=lambda b: -cur[b])
        if time.perf_counter() - start > STRONG_TIME_LIMIT * 0.6:
            break
    out = {b: _to_disc(v) for b, v in scores.items()}
    if best in scores:
        out[best] = _even_odd_avg(scores[best], prev_best_v)
    return best, out, depth_done, time.perf_counter() - start


def _choose(board, moves):
    h, w = len(board), len(board[0])
    discs = sum(1 for row in board for c in row if c != 0)
    if discs < _state.last_discs or discs <= 5:
        _state.reset()  # 新しい対局が始まった
    _state.last_discs = discs
    _state.turn += 1
    mode = "normal" if _state.turn < _state.switch_at else "strong"

    eng = _get_engine(h, w)
    p, o = _to_bits(board, w, h)
    bit = lambda m: 1 << (m[1] * w + m[0])
    flips = {tuple(m): eng.flips(p, o, bit(m)).bit_count() for m in moves}
    corners, near = _corner_squares(w, h), _near_corner_squares(w, h)
    kind = lambda m: "角" if tuple(m) in corners else ("角の周り" if tuple(m) in near else "-")

    _log("=" * 64)
    _log(f"[スロースタートAI] 自分の {_state.turn} 手目 / 本気を出すのは {_state.switch_at} 手目から → 今は {mode}")
    if _state.turn == 1:
        _log(f"  点数表: {_weights_status[0]}")
    _report_opponent(eng, p, o, w)
    _log(f"  空きマス {w * h - discs}、石 自分 {p.bit_count()} - 相手 {o.bit_count()}、置ける場所 {len(moves)} か所")

    if len(moves) == 1:
        m = moves[0]
        _print_table([(m, flips[tuple(m)], "-", kind(m), "選択 (打てるのはここだけ)")])
        return m, "打てるのはここだけ"

    corner_moves = [m for m in moves if tuple(m) in corners]
    if corner_moves:
        m = max(corner_moves, key=lambda c: flips[tuple(c)])
        _print_table([(c, flips[tuple(c)], "-", kind(c),
                       "選択 (角を優先)" if c == m else ("角 (返すコマが少ない)" if c in corner_moves else "-"))
                      for c in moves])
        return m, "角が空いているので優先して取った"

    if mode == "strong":
        empties = w * h - discs
        if empties <= ENDGAME_EMPTIES:
            t = time.perf_counter()
            m = _strong_get_action(board, moves)
            _print_table([(c, flips[tuple(c)], "-", kind(c), "選択" if c == m else "-") for c in moves])
            return m, f"本気モード: 残り {empties} マスなので勝ち負けを最後まで読み切った ({time.perf_counter() - t:.1f} 秒、読んだ局面 {eng.nodes})"
        legal_bits = 0
        for c in moves:
            legal_bits |= bit(c)
        b, sc, depth, sec = _strong_midgame(eng, p, o, legal_bits)
        m = _xy(b, w)
        nodes = eng.nodes
        # 表示用の参考値: 本番の探索は最善手以外の正確な値を残さないので、全部の手を浅めに正確に読み直す
        ref_depth = max(1, min(4, depth - 2))
        ref, ref_done = _evaluate_all(eng, p, o, [bit(c) for c in moves], REFERENCE_TIME_LIMIT, ref_depth)
        best_v = sc.get(b)
        best_txt = "-" if best_v is None else f"{best_v:+.1f}"
        h_main, h_ref = f"本番({depth}手先)", f"浅い読み({ref_done}手先)"
        _log("    " + _lj("手", 9) + _lj("返すコマ", 10) + _rj(h_main, 16) + _rj(h_ref, 20) + "    " + _lj("種類", 12) + "判定")
        for c in sorted(moves, key=lambda c: (c != m, -ref.get(bit(c), -1e9))):
            v = ref.get(bit(c))
            main = best_txt if c == m else ("-" if best_v is None else f"{best_v:+.1f} より悪い")
            verdict = "選択 (本番の探索でいちばん良い手)" if c == m else "-"
            _log("    " + _lj(f"[{c[0]},{c[1]}]", 9) + _rj(str(flips[tuple(c)]), 5) + " " * 5 + _rj(main, 16)
                 + _rj("-" if v is None else f"{v:+.1f}", 20) + "    " + _lj(kind(c), 12) + verdict)
        _log(f"    (本番: {depth} 手先まで読んで手を決めた値。速く読むため、選んだ手より悪いとわかった手は正確な値を出さない。"
             f"浅い読み: 全部の手を {ref_done} 手先と 1 手浅い読みの平均で読み直した参考値で、手の選び方には使わない)")
        return m, f"本気モード: strong_ai と同じ探索でいちばん良い手 ({sec:.1f} 秒、読んだ局面 {nodes})"

    # --- normal ---
    cand = [c for c in moves if tuple(c) not in near]
    note = ""
    if not cand:
        cand, note = list(moves), "角の周りにしか打てないので、角の周りも候補にした。"
    t = time.perf_counter()
    scores, depth = _evaluate_all(eng, p, o, [bit(c) for c in cand], NORMAL_TIME_LIMIT)
    sc = {tuple(c): scores[bit(c)] for c in cand}
    worst = min(sc.values())
    keep = [c for c in cand if sc[tuple(c)] > worst] if len(cand) >= 2 else cand
    if not keep:
        keep = cand  # 全部同じ評価値なら何も外さない
    near_zero = [c for c in keep if abs(sc[tuple(c)]) <= NORMAL_RANDOM_RANGE] if NORMAL_RANDOM_RANGE > 0 else []
    if near_zero:
        m = random.choice(near_zero)
        why = f"評価値が ±{NORMAL_RANDOM_RANGE:g} 以内の {len(near_zero)} 手からランダム"
    elif NORMAL_POLICY == "median":
        ordered = sorted(keep, key=lambda c: sc[tuple(c)])
        m = ordered[len(ordered) // 2]
        why = "評価値が中央値の手"
    elif NORMAL_POLICY == "zero":
        m = min(keep, key=lambda c: (abs(sc[tuple(c)]), -sc[tuple(c)]))
        why = "評価値が 0 に近い手 (互角を保つ)"
    else:
        plus = [c for c in keep if sc[tuple(c)] >= 0]
        if plus:
            m = min(plus, key=lambda c: sc[tuple(c)])
            why = "評価値が 0 以上で一番小さい手 (互角を保ちつつ不利にしない)"
        else:
            m = max(keep, key=lambda c: sc[tuple(c)])
            why = "0 以上の手がないので一番良い手"
    rows = []
    for c in sorted(moves, key=lambda c: -sc.get(tuple(c), -1e9)):
        v = sc.get(tuple(c))
        if c == m:
            verdict = "選択 (" + why + ")"
        elif v is None:
            verdict = "除外 (角の周り)"
        elif c not in keep:
            verdict = "除外 (最悪の手)"
        elif c in near_zero:
            verdict = f"候補 (±{NORMAL_RANDOM_RANGE:g} 以内)"
        else:
            verdict = "候補"
        rows.append((c, flips[tuple(c)], "-" if v is None else f"{v:+.1f}", kind(c), verdict))
    _print_table(rows)
    _log(f"    (評価値は石何個分の有利さ。全部の手を {depth} 手先と 1 手浅い読みの平均、{time.perf_counter() - t:.1f} 秒)")
    if note:
        _log("    " + note)
    return m, f"普通の手: {why}"


def get_action(board, moves):
    """次の一手を返す。

    board: 盤面。board[y][x] で、自分の石 = 1、相手の石 = -1、空き = 0。
    moves: 今打てる場所の一覧。[[x, y], [x, y], ...]
    戻り値: moves の中の 1 つ ([x, y])。
    """
    h, w = len(board), len(board[0])
    m, reason = _choose(board, moves)
    # 打った直後の局面を覚えておく (次の手番で、相手が何を打ったかを調べるため)
    eng = _get_engine(h, w)
    p, o = _to_bits(board, w, h)
    b = 1 << (m[1] * w + m[0])
    f = eng.flips(p, o, b)
    _state.after = (p | b | f, o & ~f)
    _log(f"  → 選んだ手: [{m[0]},{m[1]}] (返すコマ {f.bit_count()})  理由: {reason}")
    return m
'''


FILE_HEADER = "# スロースタート AI (my_ai.py)。仕組みの説明は仕様書「スロースタートAI（my_ai.py）仕様書」にまとめてある。\n# このファイルは train/build_my_ai.py で生成する (直接書き換えず、build_my_ai.py か strong_ai.py を直す)。\n"


def _strip_explanations(src):
    """変数・設定値の説明のコメントだけ残し、処理の説明 (docstring・処理の前のコメント) は消す。
    消した説明は仕様書の「コードの詳細」に移してある。"""
    import ast
    import io
    import tokenize

    lines = src.splitlines()
    drop = set()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(node):
            d = node.body[0]
            drop.update(range(d.lineno - 1, d.end_lineno))

    def is_assign(code):
        code = code.strip()
        if code.startswith(("if ", "elif ", "for ", "while ", "return", "break", "pass", "continue")):
            return False
        return ("=" in code and not code.startswith("==")) or code.startswith('"')

    def next_code(i):
        j = i + 1
        while j < len(lines) and (not lines[j].strip() or lines[j].strip().startswith("#")):
            j += 1
        return lines[j] if j < len(lines) else ""

    in_func = set()  # 処理の中 (__init__ 以外の関数の中) の行。ここのコメントは処理の説明なので消す
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name not in ("__init__", "reset"):
            in_func.update(range(node.lineno - 1, node.end_lineno))
    method_notes = ("# 盤面を 8 通り", "# 形ごとに、3 進数", "# 点数表は train/")  # 処理の説明 (変数の説明ではない)

    cut = {}
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type != tokenize.COMMENT:
            continue
        i, col = tok.start[0] - 1, tok.start[1]
        code = lines[i][:col]
        if "noqa" in tok.string:
            continue
        if i in in_func or tok.string.startswith(method_notes):
            if code.strip():
                cut[i] = code.rstrip()
            else:
                drop.add(i)
        elif code.strip():  # 行末のコメント: 代入 (変数の説明) なら残す
            if not is_assign(code):
                cut[i] = code.rstrip()
        elif not is_assign(next_code(i)):  # 行全体のコメント: 次の行が代入なら変数の説明として残す
            drop.add(i)
    out = []
    for i, line in enumerate(lines):
        if i in drop:
            continue
        out.append(cut.get(i, line))
    text = "\n".join(out) + "\n"
    while "\n\n\n\n" in text:
        text = text.replace("\n\n\n\n", "\n\n\n")
    return FILE_HEADER + text.lstrip("\n")


def main():
    src = (ROOT / "strong_ai.py").read_text(encoding="utf-8")
    start = src.index("import math\n")
    end = src.index("\ndef get_action(board, moves):")
    engine = src[start:end]
    strong_get_action = src[end:].replace("def get_action(board, moves):", "def _strong_get_action(board, moves):", 1)
    old = "_learned_cache.append(load_learned_weights())"
    assert engine.count(old) == 1
    engine = engine.replace(old, "_learned_cache.append(_load_weights_near())  # 同じフォルダの点数表を使う (無ければ手作りの評価)")
    footer = ""

    override = ("\n\n# 考える時間は、ファイルの先頭の設定を使う\n"
                "TIME_LIMIT = STRONG_TIME_LIMIT\n"
                "ENDGAME_TIME_LIMIT = STRONG_ENDGAME_TIME_LIMIT\n")
    out = HEADER + engine.rstrip() + "\n" + override + EMBEDDED_LOADER + strong_get_action.rstrip() + "\n" + SLOW_START + footer
    out = _strip_explanations(out)
    (ROOT / "my_ai.py").write_text(out, encoding="utf-8")
    print(f"my_ai.py を作りました ({len(out.encode('utf-8')) // 1024} KB。点数表 strong_ai_weights.bin は同じフォルダに置く)")


if __name__ == "__main__":
    import sys
    if "--force" not in sys.argv:
        sys.exit("my_ai.py は 2026-12-17 から直接編集する形に変えた (名前を分かりやすくした版)。"
                 "このスクリプトで作り直すと古い名前の版で上書きされるので、使うときは --force を付ける。")
    main()
