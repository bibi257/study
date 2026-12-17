# スロースタート AI (my_ai.py)。処理の説明は仕様書「スロースタートAI（my_ai.py）仕様書」にまとめてある。
# 点数表 strong_ai_weights.bin を同じフォルダに置くと学習した評価を使う (無くても動く)。

import array
import math
import os
import random
import sys
import time
import unicodedata
import zlib


# =============================================================================
# 1. 設定値 (仕様書に記載された調整可能パラメータ)
# =============================================================================

NORMAL_POLICY = "zero"           # normal の選択方針: "zero"=0に近い手 / "plus"=0以上で最小 / "median"=中央値
NORMAL_RANDOM_RANGE = 5.0        # normal で評価値が ±この範囲内の手からランダム選択 (0 で無効)
NORMAL_TIME_LIMIT = 1.0          # normal で全候補手を評価する制限時間 (秒)
STRONG_TIME_LIMIT = 2.0          # strong の中盤探索に使う制限時間 (秒)
STRONG_ENDGAME_TIME_LIMIT = 5.0  # strong の終盤読み切りに使う制限時間の上限 (秒)
SWITCH_RANDOM = (1, 5)           # 本気へ切り替える手番の乱数範囲 (SWITCH_OFFSET を足す)
SWITCH_OFFSET = 3                # 切り替え手番の基準値 (1〜5 + 3 = 4〜8手目)
VERBOSE = True                   # True なら探索状況や候補手一覧を標準出力へ詳しく表示する
REFERENCE_TIME_LIMIT = 0.2       # strong 中盤で表示用の浅い読みに使う時間 (秒)。手選択には使わない
ENDGAME_EMPTIES = 18             # 残り空きマスがこの数以下なら終盤の完全読み切りに切り替える
USE_LEARNED = True               # 学習済み点数表 (strong_ai_weights.bin) を使うか (False なら手作り評価のみ)
USE_MPC = True                   # Multi-ProbCut による前向き枝刈りを使うか
WEIGHTS_FILE = "strong_ai_weights.bin"


# =============================================================================
# 2. 探索・評価アルゴリズムの定数
# =============================================================================

INF = 10 ** 9
EXACT_SCALE = 100_000            # 終局時の正確な石差スコア倍率 (通常評価値より必ず大きくする)
MPC_GUARD = EXACT_SCALE // 2     # 読み切りスコアが絡む探索窓では Multi-ProbCut を無効化する

# 置換表 (Transposition Table) のエントリ種別・上限
TT_EXACT = 0                     # 正確な評価値
TT_LOWER_BOUND = 1               # 下界 (beta カット発生)
TT_UPPER_BOUND = 2               # 上界 (alpha 未達)
TT_EXACT_DEPTH = 100             # 終盤読み切り済みエントリを示す仮想深さ
MAX_TT_ENTRIES = 2_000_000
MAX_EVAL_CACHE_ENTRIES = 2_000_000
TIME_CHECK_NODE_MASK = 1023      # 1024 ノードごとにタイムアウトを確認する

# Multi-ProbCut (MPC) のパラメータ
MPC_SIGMA_THRESHOLD = 1.5        # 予測値から何σ外れたら枝刈りするか (大きいほど安全)
MPC_MIN_DEPTH = 3                # MPC を適用する最小探索深さ
MPC_MAX_DEPTH = 30               # MPC を適用する最大探索深さ

# MPC_PARAMS[(深さ, 段階)] = (傾き a, 切片 b, 標準偏差 σ)
# 深い探索の評価値 ≈ a * 浅い探索の評価値 + b (段階: 空きマス 45以上=0, 33〜44=1, 32以下=2)
MPC_PARAMS = {
    (3, 0): (0.977, -49.2, 205.2), (3, 1): (1.092, -83.8, 211.5), (3, 2): (1.124, -81.1, 430.6),
    (4, 0): (0.987,  23.6, 162.7), (4, 1): (1.082,  61.3, 183.7), (4, 2): (1.095,  62.3, 366.0),
    (5, 0): (0.988, -56.3, 238.4), (5, 1): (1.146, -98.0, 284.2), (5, 2): (1.220, -47.7, 621.0),
    (6, 0): (1.004,  47.2, 204.2), (6, 1): (1.131,  88.9, 250.0), (6, 2): (1.203, 121.3, 560.4),
    (7, 0): (1.039, -16.7, 160.5), (7, 1): (1.129,  -0.3, 235.7), (7, 2): (1.182,  70.7, 519.7),
    (8, 0): (1.050,  25.0, 159.2), (8, 1): (1.138,  34.6, 242.0), (8, 2): (1.202,  75.4, 563.4),
}

# 手作り評価関数の重み (石 1 個分 ≒ 100)
HANDCRAFTED_WEIGHTS = {
    "mobility_ratio": 1500,   # 着手可能数の比率
    "mobility_diff": 30,      # 着手可能数の差
    "corner_move": 250,       # 角に打てる合法手の差
    "potential_mob": 500,     # 潜在的な着手可能数 (相手の石に隣接する空きマス)
    "frontier": 600,          # 開放度 (空きマスに隣接する石の少なさ)
    "corner": 1000,           # 角を取っているボーナス
    "x_square": 450,          # 角が空いた状態の X 打ちペナルティ
    "c_square": 120,          # 角が空いた状態の C 打ちペナルティ
    "stable_edge": 180,       # 角から連続する辺の確定石ボーナス
    "disc_count": -5,         # 石数の差 (中盤は少ない方が有利になりやすい)
}


class SearchTimeout(Exception):
    pass


def get_mpc_shallow_depth(depth):
    return max(1, depth - 2 * ((depth + 3) // 4))


def get_mpc_params(depth, empties):
    if depth < MPC_MIN_DEPTH or depth > MPC_MAX_DEPTH:
        return None
    table_depth = depth if depth <= 8 else (8 if depth % 2 == 0 else 7)
    stage = 0 if empties >= 45 else (1 if empties >= 33 else 2)
    return MPC_PARAMS.get((table_depth, stage))


# =============================================================================
# 3. 学習済みパターン評価 (8x8 盤面専用)
# =============================================================================

NUM_PHASES = 6  # 空きマス 1-10, 11-20, ..., 51-60 の 6 段階で点数表を切り替える

# 10 ビットの 2 進数を、同じ桁に 1 が立つ 3 進数へ変換するテーブル
BIT_TO_TERNARY = [
    sum(3 ** digit for digit in range(10) if (bits >> digit) & 1)
    for bits in range(1024)
]
# 1 行 (8 ビット) を左右反転させる変換テーブル
BYTE_BIT_REVERSE = bytes(int(format(byte_val, "08b")[::-1], 2) for byte_val in range(256))

# 各パターンの重み配列内オフセット (3進数: 空き=0, 自分=1, 相手=2)
OFFSET_EDGE = 0                           # 辺 8 マス + X 打ち 2 マス (10 マス)
OFFSET_CORNER_2X5 = OFFSET_EDGE + 3 ** 10       # 角の 2x5 (10 マス)
OFFSET_CORNER_3X3 = OFFSET_CORNER_2X5 + 3 ** 10 # 角の 3x3 (9 マス)
OFFSET_ROW_2 = OFFSET_CORNER_3X3 + 3 ** 9       # 2 行目 (8 マス)
OFFSET_ROW_3 = OFFSET_ROW_2 + 3 ** 8            # 3 行目 (8 マス)
OFFSET_ROW_4 = OFFSET_ROW_3 + 3 ** 8            # 4 行目 (8 マス)
OFFSET_DIAGONAL = OFFSET_ROW_4 + 3 ** 8         # 主対角線 (8 マス)
NUM_PATTERN_WEIGHTS = OFFSET_DIAGONAL + 3 ** 8

INDEX_MOBILITY = NUM_PATTERN_WEIGHTS      # 着手可能数の差の重み
INDEX_BIAS = NUM_PATTERN_WEIGHTS + 1      # バイアス項
INDEX_HANDCRAFTED = NUM_PATTERN_WEIGHTS + 2  # 手作り評価値 (石単位) の重み
NUM_WEIGHTS_PER_PHASE = NUM_PATTERN_WEIGHTS + 3

# 8x8 ビットボードの主対角線 8 マスを上位 1 バイトへ集約するための定数
MAIN_DIAGONAL_MASK = 0x8040201008040201
DIAGONAL_GATHER_MUL = 0x0101010101010101

# 7 種類のパターンの (重みオフセット, マス数)
PATTERN_SPECS = (
    (OFFSET_EDGE, 10),
    (OFFSET_CORNER_2X5, 10),
    (OFFSET_CORNER_3X3, 9),
    (OFFSET_ROW_2, 8),
    (OFFSET_ROW_3, 8),
    (OFFSET_ROW_4, 8),
    (OFFSET_DIAGONAL, 8),
)

_weights_loaded = False
_cached_learned_weights = None
_weights_status_message = "まだ読んでいない"


def transpose_bitboard(bits):
    temp = 0x0F0F0F0F00000000 & (bits ^ (bits << 28))
    bits ^= temp ^ (temp >> 28)
    temp = 0x3333000033330000 & (bits ^ (bits << 14))
    bits ^= temp ^ (temp >> 14)
    temp = 0x5500550055005500 & (bits ^ (bits << 7))
    bits ^= temp ^ (temp >> 7)
    return bits


def extract_pattern_indices(my_bits, opp_bits):
    to_ternary = BIT_TO_TERNARY
    reverse_row = BYTE_BIT_REVERSE
    indices = []
    append = indices.append

    for cur_my, cur_opp in ((my_bits, opp_bits), (transpose_bitboard(my_bits), transpose_bitboard(opp_bits))):
        my_rows = cur_my.to_bytes(8, "little")
        opp_rows = cur_opp.to_bytes(8, "little")
        my_rows_vflip = my_rows[::-1]
        opp_rows_vflip = opp_rows[::-1]

        orientations = (
            (my_rows, opp_rows),
            (my_rows_vflip, opp_rows_vflip),
            (my_rows.translate(reverse_row), opp_rows.translate(reverse_row)),
            (my_rows_vflip.translate(reverse_row), opp_rows_vflip.translate(reverse_row)),
        )
        for my_r, opp_r in orientations:
            my_r0, my_r1, my_r2, my_r3 = my_r[0], my_r[1], my_r[2], my_r[3]
            opp_r0, opp_r1, opp_r2, opp_r3 = opp_r[0], opp_r[1], opp_r[2], opp_r[3]

            my_edge = my_r0 | ((my_r1 & 2) << 7) | ((my_r1 & 64) << 3)
            opp_edge = opp_r0 | ((opp_r1 & 2) << 7) | ((opp_r1 & 64) << 3)
            append(to_ternary[my_edge] + 2 * to_ternary[opp_edge])

            my_c25 = (my_r0 & 31) | ((my_r1 & 31) << 5)
            opp_c25 = (opp_r0 & 31) | ((opp_r1 & 31) << 5)
            append(OFFSET_CORNER_2X5 + to_ternary[my_c25] + 2 * to_ternary[opp_c25])

            my_c33 = (my_r0 & 7) | ((my_r1 & 7) << 3) | ((my_r2 & 7) << 6)
            opp_c33 = (opp_r0 & 7) | ((opp_r1 & 7) << 3) | ((opp_r2 & 7) << 6)
            append(OFFSET_CORNER_3X3 + to_ternary[my_c33] + 2 * to_ternary[opp_c33])

            append(OFFSET_ROW_2 + to_ternary[my_r1] + 2 * to_ternary[opp_r1])
            append(OFFSET_ROW_3 + to_ternary[my_r2] + 2 * to_ternary[opp_r2])
            append(OFFSET_ROW_4 + to_ternary[my_r3] + 2 * to_ternary[opp_r3])

            my_board_int = int.from_bytes(my_r, "little")
            opp_board_int = int.from_bytes(opp_r, "little")
            my_diag = ((my_board_int & MAIN_DIAGONAL_MASK) * DIAGONAL_GATHER_MUL >> 56) & 255
            opp_diag = ((opp_board_int & MAIN_DIAGONAL_MASK) * DIAGONAL_GATHER_MUL >> 56) & 255
            append(OFFSET_DIAGONAL + to_ternary[my_diag] + 2 * to_ternary[opp_diag])

    return indices


def build_symmetry_index_maps():
    empty_indices = extract_pattern_indices(0, 0)
    square_at_digit = [{} for _ in empty_indices]
    for square in range(64):
        single_indices = extract_pattern_indices(1 << square, 0)
        for pattern_id, (base_idx, new_idx) in enumerate(zip(empty_indices, single_indices)):
            if base_idx != new_idx:
                digit = 0
                diff = new_idx - base_idx
                while diff > 1:
                    digit += 1
                    diff //= 3
                square_at_digit[pattern_id][digit] = square

    symmetry_maps = []
    num_types = len(PATTERN_SPECS)
    for type_id, (offset, num_cells) in enumerate(PATTERN_SPECS):
        rep_squares = set(square_at_digit[type_id].values())
        equivalent_ids = [
            pattern_id
            for pattern_id in range(len(empty_indices))
            if pattern_id % num_types == type_id
            and set(square_at_digit[pattern_id].values()) == rep_squares
        ]

        index_tables = []
        for pattern_id in equivalent_ids:
            digit_of_square = {sq: d for d, sq in square_at_digit[pattern_id].items()}
            digit_weights = [3 ** digit_of_square[square_at_digit[type_id][d]] for d in range(num_cells)]
            table = [0]
            for step in digit_weights:
                table = [val + state * step for state in range(3) for val in table]
            index_tables.append(table)

        symmetry_maps.append((offset, index_tables))
    return symmetry_maps


def build_merged_pattern_tables(learned_weights):
    symmetry_maps = build_symmetry_index_maps()
    merged_by_phase = []
    for phase_weights in learned_weights:
        phase_tables = []
        for offset, index_tables in symmetry_maps:
            table_size = len(index_tables[0])
            if len(index_tables) == 1:
                phase_tables.append(phase_weights[offset:offset + table_size])
            else:
                phase_tables.append([
                    sum(phase_weights[offset + tbl[i]] for tbl in index_tables)
                    for i in range(table_size)
                ])
        merged_by_phase.append(phase_tables)
    return merged_by_phase


def sum_pattern_scores(merged_tables, my_bits, opp_bits):
    to_ternary = BIT_TO_TERNARY
    reverse_row = BYTE_BIT_REVERSE
    edge_tbl, c25_tbl, c33_tbl, row2_tbl, row3_tbl, row4_tbl, diag_tbl = merged_tables

    total_score = 0.0
    is_original_orientation = True

    for cur_my, cur_opp in ((my_bits, opp_bits), (transpose_bitboard(my_bits), transpose_bitboard(opp_bits))):
        my_rows = cur_my.to_bytes(8, "little")
        opp_rows = cur_opp.to_bytes(8, "little")
        my_rows_vflip = my_rows[::-1]
        opp_rows_vflip = opp_rows[::-1]

        for my_r, opp_r in ((my_rows, opp_rows), (my_rows_vflip, opp_rows_vflip)):
            my_r0, my_r1, my_r2, my_r3 = my_r[0], my_r[1], my_r[2], my_r[3]
            opp_r0, opp_r1, opp_r2, opp_r3 = opp_r[0], opp_r[1], opp_r[2], opp_r[3]

            total_score += (
                edge_tbl[
                    to_ternary[my_r0 | ((my_r1 & 2) << 7) | ((my_r1 & 64) << 3)]
                    + 2 * to_ternary[opp_r0 | ((opp_r1 & 2) << 7) | ((opp_r1 & 64) << 3)]
                ]
                + c25_tbl[
                    to_ternary[(my_r0 & 31) | ((my_r1 & 31) << 5)]
                    + 2 * to_ternary[(opp_r0 & 31) | ((opp_r1 & 31) << 5)]
                ]
                + row2_tbl[to_ternary[my_r1] + 2 * to_ternary[opp_r1]]
                + row3_tbl[to_ternary[my_r2] + 2 * to_ternary[opp_r2]]
                + row4_tbl[to_ternary[my_r3] + 2 * to_ternary[opp_r3]]
            )
            if is_original_orientation:
                my_board_int = int.from_bytes(my_r, "little")
                opp_board_int = int.from_bytes(opp_r, "little")
                total_score += (
                    c33_tbl[
                        to_ternary[(my_r0 & 7) | ((my_r1 & 7) << 3) | ((my_r2 & 7) << 6)]
                        + 2 * to_ternary[(opp_r0 & 7) | ((opp_r1 & 7) << 3) | ((opp_r2 & 7) << 6)]
                    ]
                    + diag_tbl[
                        to_ternary[((my_board_int & MAIN_DIAGONAL_MASK) * DIAGONAL_GATHER_MUL >> 56) & 255]
                        + 2 * to_ternary[((opp_board_int & MAIN_DIAGONAL_MASK) * DIAGONAL_GATHER_MUL >> 56) & 255]
                    ]
                )

        for my_r, opp_r in (
            (my_rows.translate(reverse_row), opp_rows.translate(reverse_row)),
            (my_rows_vflip.translate(reverse_row), opp_rows_vflip.translate(reverse_row)),
        ):
            my_r0, my_r1 = my_r[0], my_r[1]
            opp_r0, opp_r1 = opp_r[0], opp_r[1]
            total_score += c25_tbl[
                to_ternary[(my_r0 & 31) | ((my_r1 & 31) << 5)]
                + 2 * to_ternary[(opp_r0 & 31) | ((opp_r1 & 31) << 5)]
            ]
            if is_original_orientation:
                my_r2, opp_r2 = my_r[2], opp_r[2]
                total_score += c33_tbl[
                    to_ternary[(my_r0 & 7) | ((my_r1 & 7) << 3) | ((my_r2 & 7) << 6)]
                    + 2 * to_ternary[(opp_r0 & 7) | ((opp_r1 & 7) << 3) | ((opp_r2 & 7) << 6)]
                ]

        is_original_orientation = False

    return total_score


def get_game_phase(empties):
    return min(NUM_PHASES - 1, max(0, (empties - 1) // 10))


def load_learned_weights():
    global _weights_loaded, _cached_learned_weights, _weights_status_message
    if _weights_loaded:
        return _cached_learned_weights

    _weights_loaded = True
    search_dirs = []
    try:
        search_dirs.append(os.path.dirname(os.path.abspath(__file__)))
    except NameError:
        pass
    search_dirs.append(os.getcwd())

    for directory in search_dirs:
        path = os.path.join(directory, WEIGHTS_FILE)
        if not os.path.exists(path):
            continue
        try:
            with open(path, "rb") as file_handle:
                raw_bytes = zlib.decompress(file_handle.read())
            float_array = array.array("f")
            float_array.frombytes(raw_bytes)
            if len(float_array) == NUM_PHASES * NUM_WEIGHTS_PER_PHASE:
                _cached_learned_weights = [
                    float_array[i * NUM_WEIGHTS_PER_PHASE:(i + 1) * NUM_WEIGHTS_PER_PHASE].tolist()
                    for i in range(NUM_PHASES)
                ]
                _weights_status_message = f"学習した点数表を使う ({path})"
                return _cached_learned_weights
        except Exception:
            pass
        _weights_status_message = f"{path} が読めないので、手作りの評価だけで打つ"
        return None

    _weights_status_message = f"{WEIGHTS_FILE} が見つからないので、手作りの評価だけで打つ (置くと強くなる)"
    return None


# =============================================================================
# 4. ビットボード・スコア変換ヘルパー
# =============================================================================

def board_to_bitboards(board, width, height):
    my_bits = 0
    opp_bits = 0
    for y in range(height):
        row = board[y]
        row_offset = y * width
        for x in range(width):
            cell = row[x]
            if cell == 1:
                my_bits |= 1 << (row_offset + x)
            elif cell == -1:
                opp_bits |= 1 << (row_offset + x)
    return my_bits, opp_bits


def xy_to_bit(move, width):
    return 1 << (move[1] * width + move[0])


def bit_to_xy(move_bit, width):
    square_index = move_bit.bit_length() - 1
    return [square_index % width, square_index // width]


def score_to_discs(score):
    return score / EXACT_SCALE if abs(score) >= MPC_GUARD else score / 100


def average_even_odd_score(score, prev_score):
    if prev_score is None or abs(score) >= MPC_GUARD or abs(prev_score) >= MPC_GUARD:
        return score_to_discs(score)
    return score_to_discs((score + prev_score) / 2)


# =============================================================================
# 5. オセロ探索エンジン
# =============================================================================

class OthelloEngine:

    def __init__(self, height, width):
        self.height = height
        self.width = width
        self.num_squares = height * width
        self.full_mask = (1 << self.num_squares) - 1

        def square_bit(x, y):
            return 1 << (y * width + x)

        # 左右の端をまたいだシフトを防ぐための列マスク
        left_col_mask = 0
        right_col_mask = 0
        for y in range(height):
            left_col_mask |= square_bit(0, y)
            right_col_mask |= square_bit(width - 1, y)

        # 8 方向の (ビットシフト量, 折り返し防止マスク) を左シフトと右シフトに分けて保持
        self.left_shift_dirs = []
        self.right_shift_dirs = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                shift = dy * width + dx
                wrap_mask = self.full_mask
                if dx == 1:
                    wrap_mask &= ~left_col_mask
                elif dx == -1:
                    wrap_mask &= ~right_col_mask
                if shift > 0:
                    self.left_shift_dirs.append((shift, wrap_mask))
                else:
                    self.right_shift_dirs.append((-shift, wrap_mask))

        # 4 つの角と、各角の X 打ち・C 打ち・辺に沿った確定石チェック経路
        corner_coords = [(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)]
        self.corner_mask = 0
        self.corner_info = []
        x_squares_mask = 0
        c_squares_mask = 0

        for cx, cy in corner_coords:
            step_x = 1 if cx == 0 else -1
            step_y = 1 if cy == 0 else -1
            corner_bit = square_bit(cx, cy)
            x_bit = square_bit(cx + step_x, cy + step_y)
            c_mask = square_bit(cx + step_x, cy) | square_bit(cx, cy + step_y)
            horiz_path = [square_bit(cx + step_x * i, cy) for i in range(width)]
            vert_path = [square_bit(cx, cy + step_y * i) for i in range(height)]

            self.corner_mask |= corner_bit
            x_squares_mask |= x_bit
            c_squares_mask |= c_mask
            self.corner_info.append((corner_bit, x_bit, c_mask, horiz_path, vert_path))

        # 角に隣接する 12 マス (X 打ち + C 打ち)
        self.near_corner_mask = x_squares_mask | c_squares_mask

        # 4 本の辺のマスク (確定石判定および優先度計算に使用)
        top_edge = sum(square_bit(x, 0) for x in range(width))
        bottom_edge = sum(square_bit(x, height - 1) for x in range(width))
        left_edge = sum(square_bit(0, y) for y in range(height))
        right_edge = sum(square_bit(width - 1, y) for y in range(height))
        self.edge_lines = [top_edge, bottom_edge, left_edge, right_edge]
        pure_edge_mask = (top_edge | bottom_edge | left_edge | right_edge) & ~self.corner_mask & ~c_squares_mask

        # 手の並べ替え用の静的な優先度 (大きいほど先に探索する)
        self.square_priority = {}
        for y in range(height):
            for x in range(width):
                bit = square_bit(x, y)
                if bit & self.corner_mask:
                    priority = 5
                elif bit & x_squares_mask:
                    priority = 0
                elif bit & c_squares_mask:
                    priority = 1
                elif bit & pure_edge_mask:
                    priority = 3
                elif x in (1, width - 2) or y in (1, height - 2):
                    priority = 1
                else:
                    priority = 2
                self.square_priority[bit] = priority

        # 準偶数理論用: 盤面を 4 区画 (象限) に分け、各マスが属する区画マスクを覚える
        self.quadrant_of_square = {}
        for y_range in (range(0, height // 2), range(height // 2, height)):
            for x_range in (range(0, width // 2), range(width // 2, width)):
                quad_mask = 0
                for y in y_range:
                    for x in x_range:
                        quad_mask |= square_bit(x, y)
                bits = quad_mask
                while bits:
                    bit = bits & -bits
                    bits ^= bit
                    self.quadrant_of_square[bit] = quad_mask

        # 探索状態・キャッシュ
        self.transposition_table = {}
        self.eval_cache = {}
        self.killer_moves = {}    # 残りの深さ → その深さで枝を切った手 (新しい順に 2 つ)
        self.history_scores = {}  # 手のビット → 枝を切った回数の重み (深さの 2 乗の合計)
        self.nodes = 0
        self.deadline = 0.0

        # 8x8 盤面かつ設定が有効な場合のみ学習済み重みと高速テーブルを準備
        self.learned_weights = None
        self.fast_pattern_tables = None
        if height == 8 and width == 8 and USE_LEARNED:
            self.learned_weights = load_learned_weights()
            if self.learned_weights is not None:
                self.fast_pattern_tables = build_merged_pattern_tables(self.learned_weights)

    # --- 盤面操作 ---

    def get_legal_moves(self, my_bits, opp_bits):
        empty_mask = ~(my_bits | opp_bits) & self.full_mask
        legal_mask = 0
        for shift, wrap_mask in self.left_shift_dirs:
            masked_opp = wrap_mask & opp_bits
            masked_empty = wrap_mask & empty_mask
            line = (my_bits << shift) & masked_opp
            while line:
                line <<= shift
                legal_mask |= line & masked_empty
                line &= masked_opp
        for shift, wrap_mask in self.right_shift_dirs:
            masked_opp = wrap_mask & opp_bits
            masked_empty = wrap_mask & empty_mask
            line = (my_bits >> shift) & masked_opp
            while line:
                line >>= shift
                legal_mask |= line & masked_empty
                line &= masked_opp
        return legal_mask

    def get_flips(self, my_bits, opp_bits, move_bit):
        flipped = 0
        for shift, wrap_mask in self.left_shift_dirs:
            cursor = (move_bit << shift) & wrap_mask & opp_bits
            candidates = 0
            while cursor:
                candidates |= cursor
                cursor = (cursor << shift) & wrap_mask
                if cursor & my_bits:
                    flipped |= candidates
                    break
                cursor &= opp_bits
        for shift, wrap_mask in self.right_shift_dirs:
            cursor = (move_bit >> shift) & wrap_mask & opp_bits
            candidates = 0
            while cursor:
                candidates |= cursor
                cursor = (cursor >> shift) & wrap_mask
                if cursor & my_bits:
                    flipped |= candidates
                    break
                cursor &= opp_bits
        return flipped

    def get_neighbors(self, bits):
        adjacent = 0
        for shift, wrap_mask in self.left_shift_dirs:
            adjacent |= (bits << shift) & wrap_mask
        for shift, wrap_mask in self.right_shift_dirs:
            adjacent |= (bits >> shift) & wrap_mask
        return adjacent

    # --- 評価・確定石 ---

    def calc_final_score(self, my_bits, opp_bits):
        my_count = my_bits.bit_count()
        opp_count = opp_bits.bit_count()
        empties = self.num_squares - my_count - opp_count
        if my_count > opp_count:
            my_count += empties
        elif opp_count > my_count:
            opp_count += empties
        return (my_count - opp_count) * EXACT_SCALE

    def evaluate(self, my_bits, opp_bits, my_legal_moves=None):
        learned_weights = self.learned_weights
        if learned_weights is not None:
            if len(self.eval_cache) > MAX_EVAL_CACHE_ENTRIES:
                self.eval_cache.clear()
            cached = self.eval_cache.get((my_bits, opp_bits))
            if cached is not None:
                return cached

        bit_count = int.bit_count
        weights = HANDCRAFTED_WEIGHTS
        occupied = my_bits | opp_bits
        empty_mask = ~occupied & self.full_mask

        if my_legal_moves is None:
            my_legal_moves = self.get_legal_moves(my_bits, opp_bits)
        opp_legal_moves = self.get_legal_moves(opp_bits, my_bits)
        my_mobility = bit_count(my_legal_moves)
        opp_mobility = bit_count(opp_legal_moves)

        score = (
            weights["mobility_ratio"] * (my_mobility - opp_mobility) / (my_mobility + opp_mobility + 2)
            + weights["mobility_diff"] * (my_mobility - opp_mobility)
            + weights["corner_move"] * (
                bit_count(my_legal_moves & self.corner_mask) - bit_count(opp_legal_moves & self.corner_mask)
            )
        )

        my_potential = bit_count(empty_mask & self.get_neighbors(opp_bits))
        opp_potential = bit_count(empty_mask & self.get_neighbors(my_bits))
        score += weights["potential_mob"] * (my_potential - opp_potential) / (my_potential + opp_potential + 2)

        around_empty = self.get_neighbors(empty_mask)
        my_frontier = bit_count(my_bits & around_empty)
        opp_frontier = bit_count(opp_bits & around_empty)
        score += weights["frontier"] * (opp_frontier - my_frontier) / (my_frontier + opp_frontier + 1)

        my_stable_edge = 0
        opp_stable_edge = 0
        for corner_bit, x_bit, c_mask, horiz_path, vert_path in self.corner_info:
            if corner_bit & my_bits:
                score += weights["corner"]
                for path in (horiz_path, vert_path):
                    for bit in path:
                        if bit & my_bits:
                            my_stable_edge |= bit
                        else:
                            break
            elif corner_bit & opp_bits:
                score -= weights["corner"]
                for path in (horiz_path, vert_path):
                    for bit in path:
                        if bit & opp_bits:
                            opp_stable_edge |= bit
                        else:
                            break
            else:
                if x_bit & my_bits:
                    score -= weights["x_square"]
                elif x_bit & opp_bits:
                    score += weights["x_square"]
                score -= weights["c_square"] * (bit_count(c_mask & my_bits) - bit_count(c_mask & opp_bits))

        score += weights["stable_edge"] * (
            bit_count(my_stable_edge & ~self.corner_mask) - bit_count(opp_stable_edge & ~self.corner_mask)
        )
        score += weights["disc_count"] * (bit_count(my_bits) - bit_count(opp_bits))

        if learned_weights is not None:
            phase = get_game_phase(self.num_squares - bit_count(occupied))
            phase_weights = learned_weights[phase]
            combined = (
                phase_weights[INDEX_BIAS]
                + phase_weights[INDEX_MOBILITY] * (my_mobility - opp_mobility)
                + phase_weights[INDEX_HANDCRAFTED] * score / 100
                + sum_pattern_scores(self.fast_pattern_tables[phase], my_bits, opp_bits)
            )
            result = int(combined * 100)
            self.eval_cache[(my_bits, opp_bits)] = result
            return result

        return int(score)

    def get_stable_edge_discs(self, my_bits, opp_bits):
        my_stable = 0
        opp_stable = 0
        for corner_bit, _, _, horiz_path, vert_path in self.corner_info:
            if corner_bit & my_bits:
                owner = my_bits
            elif corner_bit & opp_bits:
                owner = opp_bits
            else:
                continue
            connected = 0
            for path in (horiz_path, vert_path):
                for bit in path:
                    if bit & owner:
                        connected |= bit
                    else:
                        break
            if owner is my_bits:
                my_stable |= connected
            else:
                opp_stable |= connected

        occupied = my_bits | opp_bits
        for edge_line in self.edge_lines:
            if (occupied & edge_line) == edge_line:
                my_stable |= edge_line & my_bits
                opp_stable |= edge_line & opp_bits
        return my_stable, opp_stable

    # --- 手の並べ替え・探索 ---

    def order_moves(self, my_bits, opp_bits, legal_mask, depth, tt_best_move):
        move_bits = []
        while legal_mask:
            move_bit = legal_mask & -legal_mask
            legal_mask ^= move_bit
            move_bits.append(move_bit)
        if len(move_bits) <= 1:
            return move_bits

        square_priority = self.square_priority
        history_scores = self.history_scores
        killers = self.killer_moves.get(depth, ())
        if depth >= 3:
            bit_count = int.bit_count
            scored_moves = []
            for move_bit in move_bits:
                flipped = self.get_flips(my_bits, opp_bits, move_bit)
                next_my = my_bits | move_bit | flipped
                next_opp = opp_bits & ~flipped
                empty_after = ~(next_my | next_opp) & self.full_mask
                frontier_after = bit_count(self.get_neighbors(next_my) & empty_after)
                opp_mob_after = bit_count(self.get_legal_moves(next_opp, next_my))
                sort_key = (opp_mob_after * 8 + frontier_after - square_priority[move_bit] * 6
                            - min(history_scores.get(move_bit, 0) >> 6, 24))
                if move_bit == tt_best_move:
                    sort_key = -INF
                elif move_bit in killers:
                    sort_key -= 1000
                scored_moves.append((sort_key, move_bit))
            scored_moves.sort()
            return [move_bit for _, move_bit in scored_moves]

        move_bits.sort(key=lambda bit: (bit not in killers,
                                        -square_priority[bit] - min(history_scores.get(bit, 0) >> 6, 24) / 6))
        if tt_best_move in move_bits:
            move_bits.remove(tt_best_move)
            move_bits.insert(0, tt_best_move)
        return move_bits

    def search_midgame(self, my_bits, opp_bits, depth, alpha, beta, prev_passed):
        self.nodes += 1
        if (self.nodes & TIME_CHECK_NODE_MASK) == 0 and time.perf_counter() > self.deadline:
            raise SearchTimeout

        if (my_bits | opp_bits) == self.full_mask:
            return self.calc_final_score(my_bits, opp_bits)

        legal_mask = self.get_legal_moves(my_bits, opp_bits)
        if not legal_mask:
            if prev_passed:
                return self.calc_final_score(my_bits, opp_bits)
            return -self.search_midgame(opp_bits, my_bits, depth, -beta, -alpha, True)

        if depth <= 0:
            return self.evaluate(my_bits, opp_bits, legal_mask)

        original_alpha = alpha
        tt_key = (my_bits, opp_bits)
        tt_best_move = 0
        if depth >= 2:
            cached = self.transposition_table.get(tt_key)
            if cached is not None:
                cached_depth, cached_flag, cached_score, cached_move = cached
                tt_best_move = cached_move
                if cached_depth >= depth:
                    if cached_flag == TT_EXACT:
                        return cached_score
                    if cached_flag == TT_LOWER_BOUND:
                        if cached_score > alpha:
                            alpha = cached_score
                    elif cached_score < beta:
                        beta = cached_score
                    if alpha >= beta:
                        return cached_score

        if USE_MPC and depth >= MPC_MIN_DEPTH and -MPC_GUARD < alpha and beta < MPC_GUARD:
            empties = self.num_squares - (my_bits | opp_bits).bit_count()
            mpc = get_mpc_params(depth, empties)
            if mpc is not None:
                slope, intercept, std_dev = mpc
                shallow_depth = get_mpc_shallow_depth(depth)
                upper_bound = math.ceil((beta + MPC_SIGMA_THRESHOLD * std_dev - intercept) / slope)
                if upper_bound < MPC_GUARD and self.search_midgame(my_bits, opp_bits, shallow_depth, upper_bound - 1, upper_bound, False) >= upper_bound:
                    return beta
                lower_bound = math.floor((alpha - MPC_SIGMA_THRESHOLD * std_dev - intercept) / slope)
                if lower_bound > -MPC_GUARD and self.search_midgame(my_bits, opp_bits, shallow_depth, lower_bound, lower_bound + 1, False) <= lower_bound:
                    return alpha

        best_score = -INF
        best_move = 0
        is_first_move = True
        for move_bit in self.order_moves(my_bits, opp_bits, legal_mask, depth, tt_best_move):
            flipped = self.get_flips(my_bits, opp_bits, move_bit)
            next_my = my_bits | move_bit | flipped
            next_opp = opp_bits & ~flipped
            if is_first_move:
                score = -self.search_midgame(next_opp, next_my, depth - 1, -beta, -alpha, False)
                is_first_move = False
            else:
                score = -self.search_midgame(next_opp, next_my, depth - 1, -alpha - 1, -alpha, False)
                if alpha < score < beta:
                    score = -self.search_midgame(next_opp, next_my, depth - 1, -beta, -score, False)
            if score > best_score:
                best_score = score
                best_move = move_bit
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        killers = self.killer_moves.get(depth)
                        if killers is None:
                            self.killer_moves[depth] = [move_bit]
                        elif killers[0] != move_bit:
                            self.killer_moves[depth] = [move_bit, killers[0]]
                        self.history_scores[move_bit] = self.history_scores.get(move_bit, 0) + depth * depth
                        break

        if depth >= 2:
            if best_score <= original_alpha:
                flag = TT_UPPER_BOUND
            elif best_score >= beta:
                flag = TT_LOWER_BOUND
            else:
                flag = TT_EXACT
            self.transposition_table[tt_key] = (depth, flag, best_score, best_move)
        return best_score

    def search_endgame(self, my_bits, opp_bits, alpha, beta, prev_passed, empties):
        self.nodes += 1
        if (self.nodes & TIME_CHECK_NODE_MASK) == 0 and time.perf_counter() > self.deadline:
            raise SearchTimeout

        legal_mask = self.get_legal_moves(my_bits, opp_bits)
        if not legal_mask:
            if prev_passed or empties == 0:
                return self.calc_final_score(my_bits, opp_bits)
            return -self.search_endgame(opp_bits, my_bits, -beta, -alpha, True, empties)

        if empties == 1:
            flipped = self.get_flips(my_bits, opp_bits, legal_mask)
            return self.calc_final_score(my_bits | legal_mask | flipped, opp_bits & ~flipped)

        if empties >= 6:
            my_stable, opp_stable = self.get_stable_edge_discs(my_bits, opp_bits)
            max_possible = (self.num_squares - 2 * opp_stable.bit_count()) * EXACT_SCALE
            if max_possible <= alpha:
                return max_possible
            min_possible = (2 * my_stable.bit_count() - self.num_squares) * EXACT_SCALE
            if min_possible >= beta:
                return min_possible

        original_alpha = alpha
        tt_key = None
        tt_best_move = 0
        if empties >= 7:
            tt_key = (my_bits, opp_bits)
            cached = self.transposition_table.get(tt_key)
            if cached is not None:
                cached_depth, cached_flag, cached_score, cached_move = cached
                tt_best_move = cached_move
                if cached_depth >= TT_EXACT_DEPTH:
                    if cached_flag == TT_EXACT:
                        return cached_score
                    if cached_flag == TT_LOWER_BOUND:
                        if cached_score > alpha:
                            alpha = cached_score
                    elif cached_score < beta:
                        beta = cached_score
                    if alpha >= beta:
                        return cached_score

        if empties >= 6:
            ordered_moves = self.order_moves(my_bits, opp_bits, legal_mask, 3, tt_best_move)
        else:
            ordered_moves = []
            while legal_mask:
                move_bit = legal_mask & -legal_mask
                legal_mask ^= move_bit
                ordered_moves.append(move_bit)
            empty_mask = ~(my_bits | opp_bits) & self.full_mask
            quadrant_of = self.quadrant_of_square
            square_priority = self.square_priority
            ordered_moves.sort(
                key=lambda bit: (-((empty_mask & quadrant_of[bit]).bit_count() & 1), -square_priority[bit])
            )

        best_score = -INF
        best_move = 0
        is_first_move = True
        for move_bit in ordered_moves:
            flipped = self.get_flips(my_bits, opp_bits, move_bit)
            next_my = my_bits | move_bit | flipped
            next_opp = opp_bits & ~flipped
            if is_first_move:
                score = -self.search_endgame(next_opp, next_my, -beta, -alpha, False, empties - 1)
                is_first_move = False
            else:
                score = -self.search_endgame(next_opp, next_my, -alpha - 1, -alpha, False, empties - 1)
                if alpha < score < beta:
                    score = -self.search_endgame(next_opp, next_my, -beta, -score, False, empties - 1)
            if score > best_score:
                best_score = score
                best_move = move_bit
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break

        if tt_key is not None:
            if best_score <= original_alpha:
                flag = TT_UPPER_BOUND
            elif best_score >= beta:
                flag = TT_LOWER_BOUND
            else:
                flag = TT_EXACT
            self.transposition_table[tt_key] = (TT_EXACT_DEPTH, flag, best_score, best_move)
        return best_score

    def iterative_deepening_search(self, my_bits, opp_bits, ordered_moves, max_depth, start_time, time_budget):
        self.deadline = start_time + time_budget
        best_move = ordered_moves[0]
        completed_scores = {}
        completed_depth = 0
        prev_best_score = None

        for depth in range(1, max_depth + 1):
            current_best = 0
            current_scores = {}
            try:
                alpha = -INF
                for index, move_bit in enumerate(ordered_moves):
                    flipped = self.get_flips(my_bits, opp_bits, move_bit)
                    next_my = my_bits | move_bit | flipped
                    next_opp = opp_bits & ~flipped
                    if index == 0:
                        score = -self.search_midgame(next_opp, next_my, depth - 1, -INF, -alpha, False)
                    else:
                        score = -self.search_midgame(next_opp, next_my, depth - 1, -alpha - 1, -alpha, False)
                        if score > alpha:
                            score = -self.search_midgame(next_opp, next_my, depth - 1, -INF, -score, False)
                    current_scores[move_bit] = score
                    if score > alpha:
                        alpha = score
                        current_best = move_bit
            except SearchTimeout:
                if current_best:
                    best_move = current_best
                break

            if completed_scores:
                prev_best_score = completed_scores[best_move]
            best_move = current_best
            completed_scores = current_scores
            completed_depth = depth
            ordered_moves.sort(key=lambda bit: -current_scores[bit])

            if time.perf_counter() - start_time > time_budget * 0.6:
                break

        best_score_discs = None
        if best_move in completed_scores:
            best_score_discs = average_even_odd_score(completed_scores[best_move], prev_best_score)

        return best_move, ordered_moves, completed_depth, best_score_discs

    def evaluate_all_moves(self, my_bits, opp_bits, candidate_bits, time_limit, max_depth=None):
        start_time = time.perf_counter()
        self.deadline = start_time + time_limit
        empties = self.num_squares - (my_bits | opp_bits).bit_count()
        depth_limit = min(empties, max_depth or empties)

        scores = {}
        prev_scores = {}
        completed_depth = 0
        for depth in range(1, depth_limit + 1):
            current_scores = {}
            try:
                for move_bit in candidate_bits:
                    flipped = self.get_flips(my_bits, opp_bits, move_bit)
                    current_scores[move_bit] = -self.search_midgame(
                        opp_bits & ~flipped, my_bits | move_bit | flipped, depth - 1, -INF, INF, False
                    )
            except SearchTimeout:
                break
            prev_scores = scores
            scores = current_scores
            completed_depth = depth
            if time.perf_counter() - start_time > time_limit * 0.4:
                break

        if not scores:
            for move_bit in candidate_bits:
                flipped = self.get_flips(my_bits, opp_bits, move_bit)
                scores[move_bit] = -self.evaluate(opp_bits & ~flipped, my_bits | move_bit | flipped)

        averaged_scores = {
            move_bit: average_even_odd_score(score, prev_scores.get(move_bit))
            for move_bit, score in scores.items()
        }
        return averaged_scores, completed_depth

    def choose_strong_midgame_move(self, my_bits, opp_bits, legal_mask):
        start_time = time.perf_counter()
        self.nodes = 0
        if len(self.transposition_table) > MAX_TT_ENTRIES:
            self.transposition_table.clear()
        self.killer_moves = {}
        self.history_scores = {bit: score >> 1 for bit, score in self.history_scores.items()}

        empties = self.num_squares - (my_bits | opp_bits).bit_count()
        ordered_moves = self.order_moves(my_bits, opp_bits, legal_mask, 3, 0)
        best_move, _, completed_depth, best_score_discs = self.iterative_deepening_search(
            my_bits, opp_bits, ordered_moves, empties, start_time, STRONG_TIME_LIMIT
        )
        elapsed_sec = time.perf_counter() - start_time
        return best_move, best_score_discs, completed_depth, elapsed_sec

    def choose_endgame_move(self, my_bits, opp_bits, legal_mask):
        start_time = time.perf_counter()
        empties = self.num_squares - (my_bits | opp_bits).bit_count()
        self.nodes = 0
        if len(self.transposition_table) > MAX_TT_ENTRIES:
            self.transposition_table.clear()
        self.killer_moves = {}
        self.history_scores = {bit: score >> 1 for bit, score in self.history_scores.items()}

        ordered_moves = self.order_moves(my_bits, opp_bits, legal_mask, 3, 0)
        if len(ordered_moves) == 1:
            return ordered_moves[0]

        best_move, ordered_moves, _, _ = self.iterative_deepening_search(
            my_bits, opp_bits, ordered_moves, min(empties, 8), start_time, STRONG_ENDGAME_TIME_LIMIT * 0.15
        )

        self.deadline = start_time + STRONG_ENDGAME_TIME_LIMIT
        try:
            alpha = -EXACT_SCALE
            beta = EXACT_SCALE
            win_or_draw_move = 0
            for index, move_bit in enumerate(ordered_moves):
                flipped = self.get_flips(my_bits, opp_bits, move_bit)
                next_my = my_bits | move_bit | flipped
                next_opp = opp_bits & ~flipped
                if index == 0:
                    score = -self.search_endgame(next_opp, next_my, -beta, -alpha, False, empties - 1)
                else:
                    score = -self.search_endgame(next_opp, next_my, -alpha - 1, -alpha, False, empties - 1)
                    if alpha < score < beta:
                        score = -self.search_endgame(next_opp, next_my, -beta, -score, False, empties - 1)
                if score > alpha:
                    alpha = score
                    win_or_draw_move = move_bit
                    if score >= beta:
                        break
            if win_or_draw_move:
                best_move = win_or_draw_move
        except SearchTimeout:
            pass

        return best_move


_engines_by_size = {}


def get_engine(height, width):
    engine = _engines_by_size.get((height, width))
    if engine is None:
        engine = _engines_by_size[(height, width)] = OthelloEngine(height, width)
    return engine


# =============================================================================
# 6. 対局状態の管理とログ出力
# =============================================================================

class GameState:

    def __init__(self):
        self.reset()

    def reset(self):
        self.turn_count = 0
        self.switch_turn = random.randint(*SWITCH_RANDOM) + SWITCH_OFFSET
        self.last_disc_count = 0
        self.board_after_my_move = None  # 直前に自分が打った直後の (my_bits, opp_bits)


_game_state = GameState()


def log_message(message=""):
    if not VERBOSE:
        return
    try:
        print(message, flush=True)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "utf-8"
        print(message.encode(encoding, "replace").decode(encoding), flush=True)


def display_width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in "WFA" else 1 for ch in text)


def pad_left(text, target_width):
    return " " * max(0, target_width - display_width(text)) + text


def pad_right(text, target_width):
    return text + " " * max(0, target_width - display_width(text))


def report_opponent_moves(engine, my_bits, opp_bits, width):
    if not VERBOSE:
        return
    if _game_state.board_after_my_move is None:
        log_message("  相手の手: (この対局で最初の自分の手番)")
        return

    prev_my, prev_opp = _game_state.board_after_my_move
    placed_mask = (my_bits | opp_bits) & ~(prev_my | prev_opp)
    opp_legal_count = engine.get_legal_moves(prev_opp, prev_my).bit_count()

    if not placed_mask:
        log_message(f"  相手の手: パス (相手が置ける場所は {opp_legal_count} か所)")
        return

    flipped_count = (prev_my & opp_bits).bit_count()
    placed_squares = []
    bits = placed_mask
    while bits:
        move_bit = bits & -bits
        bits ^= move_bit
        placed_squares.append(bit_to_xy(move_bit, width))

    if len(placed_squares) == 1:
        log_message(f"  相手の手: {placed_squares[0]} (返したコマ {flipped_count}、相手が置けた場所 {opp_legal_count} か所)")
    else:
        moves_text = ", ".join(map(str, placed_squares))
        log_message(
            f"  相手の手: {moves_text} の {len(placed_squares)} 手 "
            f"(その間こちらはパス、返されたコマ 合計 {flipped_count})"
        )


def print_move_table(rows):
    if not VERBOSE:
        return
    log_message("    手       返すコマ   評価値      種類        判定")
    for move, flip_count, eval_text, kind_label, verdict in rows:
        log_message(f"    [{move[0]},{move[1]}]    {flip_count:>3}      {eval_text:>8}    {kind_label:<8}    {verdict}")


def print_strong_midgame_table(
    moves, chosen_move, best_score, main_depth, ref_scores, ref_depth, flipped_counts, get_square_kind, width
):
    best_text = "-" if best_score is None else f"{best_score:+.1f}"
    header_main = f"本番({main_depth}手先)"
    header_ref = f"浅い読み({ref_depth}手先)"
    log_message(
        "    "
        + pad_right("手", 9)
        + pad_right("返すコマ", 10)
        + pad_left(header_main, 16)
        + pad_left(header_ref, 20)
        + "    "
        + pad_right("種類", 12)
        + "判定"
    )

    sorted_moves = sorted(moves, key=lambda m: (m != chosen_move, -ref_scores.get(xy_to_bit(m, width), -1e9)))
    for move in sorted_moves:
        ref_val = ref_scores.get(xy_to_bit(move, width))
        if move == chosen_move:
            main_text = best_text
            verdict = "選択 (本番の探索でいちばん良い手)"
        else:
            main_text = "-" if best_score is None else f"{best_score:+.1f} より悪い"
            verdict = "-"
        ref_text = "-" if ref_val is None else f"{ref_val:+.1f}"
        log_message(
            "    "
            + pad_right(f"[{move[0]},{move[1]}]", 9)
            + pad_left(str(flipped_counts[tuple(move)]), 5)
            + " " * 5
            + pad_left(main_text, 16)
            + pad_left(ref_text, 20)
            + "    "
            + pad_right(get_square_kind(move), 12)
            + verdict
        )

    log_message(
        f"    (本番: {main_depth} 手先まで読んで手を決めた値。速く読むため、選んだ手より悪いとわかった手は正確な値を出さない。"
        f"浅い読み: 全部の手を {ref_depth} 手先と 1 手浅い読みの平均で読み直した参考値で、手の選び方には使わない)"
    )


# =============================================================================
# 7. スロースタート AI の手選択ロジック
# =============================================================================

def select_normal_move(candidates, scores_by_move):
    worst_score = min(scores_by_move.values())
    if len(candidates) >= 2:
        filtered = [move for move in candidates if scores_by_move[tuple(move)] > worst_score]
        if not filtered:
            filtered = candidates
    else:
        filtered = candidates

    near_zero_moves = (
        [move for move in filtered if abs(scores_by_move[tuple(move)]) <= NORMAL_RANDOM_RANGE]
        if NORMAL_RANDOM_RANGE > 0
        else []
    )

    if near_zero_moves:
        chosen = random.choice(near_zero_moves)
        reason = f"評価値が ±{NORMAL_RANDOM_RANGE:g} 以内の {len(near_zero_moves)} 手からランダム"
    elif NORMAL_POLICY == "median":
        ordered = sorted(filtered, key=lambda move: scores_by_move[tuple(move)])
        chosen = ordered[len(ordered) // 2]
        reason = "評価値が中央値の手"
    elif NORMAL_POLICY == "zero":
        chosen = min(filtered, key=lambda move: (abs(scores_by_move[tuple(move)]), -scores_by_move[tuple(move)]))
        reason = "評価値が 0 に近い手 (互角を保つ)"
    else:
        non_negative = [move for move in filtered if scores_by_move[tuple(move)] >= 0]
        if non_negative:
            chosen = min(non_negative, key=lambda move: scores_by_move[tuple(move)])
            reason = "評価値が 0 以上で一番小さい手 (互角を保ちつつ不利にしない)"
        else:
            chosen = max(filtered, key=lambda move: scores_by_move[tuple(move)])
            reason = "0 以上の手がないので一番良い手"

    return chosen, filtered, near_zero_moves, reason


def choose_move(engine, my_bits, opp_bits, moves, width, height):
    my_discs = my_bits.bit_count()
    opp_discs = opp_bits.bit_count()
    total_discs = my_discs + opp_discs
    empties = width * height - total_discs

    if total_discs < _game_state.last_disc_count or total_discs <= 5:
        _game_state.reset()
    _game_state.last_disc_count = total_discs
    _game_state.turn_count += 1

    mode = "normal" if _game_state.turn_count < _game_state.switch_turn else "strong"

    move_bits = {tuple(move): xy_to_bit(move, width) for move in moves}
    flips_cache = {}

    def get_move_flips(move):
        key = tuple(move)
        flipped = flips_cache.get(key)
        if flipped is None:
            flipped = engine.get_flips(my_bits, opp_bits, move_bits[key])
            flips_cache[key] = flipped
        return flipped

    flipped_counts = {tuple(move): get_move_flips(move).bit_count() for move in moves} if VERBOSE else {}

    def get_square_kind(move):
        bit = move_bits[tuple(move)]
        if bit & engine.corner_mask:
            return "角"
        if bit & engine.near_corner_mask:
            return "角の周り"
        return "-"

    log_message("=" * 64)
    log_message(
        f"[スロースタートAI] 自分の {_game_state.turn_count} 手目 / "
        f"本気を出すのは {_game_state.switch_turn} 手目から → 今は {mode}"
    )
    if _game_state.turn_count == 1:
        log_message(f"  点数表: {_weights_status_message}")
    report_opponent_moves(engine, my_bits, opp_bits, width)
    log_message(f"  空きマス {empties}、石 自分 {my_discs} - 相手 {opp_discs}、置ける場所 {len(moves)} か所")

    if len(moves) == 1:
        chosen = moves[0]
        if VERBOSE:
            print_move_table([(chosen, flipped_counts[tuple(chosen)], "-", get_square_kind(chosen), "選択 (打てるのはここだけ)")])
        return chosen, get_move_flips(chosen), "打てるのはここだけ"

    corner_moves = [move for move in moves if move_bits[tuple(move)] & engine.corner_mask]
    if corner_moves:
        chosen = max(corner_moves, key=lambda move: get_move_flips(move).bit_count())
        if VERBOSE:
            rows = []
            for move in moves:
                if move == chosen:
                    verdict = "選択 (角を優先)"
                elif move in corner_moves:
                    verdict = "角 (返すコマが少ない)"
                else:
                    verdict = "-"
                rows.append((move, flipped_counts[tuple(move)], "-", get_square_kind(move), verdict))
            print_move_table(rows)
        return chosen, get_move_flips(chosen), "角が空いているので優先して取った"

    if mode == "strong":
        legal_mask = 0
        for move in moves:
            legal_mask |= move_bits[tuple(move)]

        if empties <= ENDGAME_EMPTIES:
            start_time = time.perf_counter()
            best_bit = engine.choose_endgame_move(my_bits, opp_bits, legal_mask)
            elapsed_sec = time.perf_counter() - start_time
            chosen = bit_to_xy(best_bit, width)
            if VERBOSE:
                rows = [
                    (move, flipped_counts[tuple(move)], "-", get_square_kind(move), "選択" if move == chosen else "-")
                    for move in moves
                ]
                print_move_table(rows)
            reason = (
                f"本気モード: 残り {empties} マスなので勝ち負けを最後まで読み切った "
                f"({elapsed_sec:.1f} 秒、読んだ局面 {engine.nodes})"
            )
            return chosen, get_move_flips(chosen), reason

        best_bit, best_score, main_depth, elapsed_sec = engine.choose_strong_midgame_move(my_bits, opp_bits, legal_mask)
        chosen = bit_to_xy(best_bit, width)
        searched_nodes = engine.nodes

        if VERBOSE:
            ref_max_depth = max(1, min(4, main_depth - 2))
            ref_scores, ref_depth = engine.evaluate_all_moves(
                my_bits, opp_bits, [move_bits[tuple(move)] for move in moves], REFERENCE_TIME_LIMIT, ref_max_depth
            )
            print_strong_midgame_table(
                moves, chosen, best_score, main_depth, ref_scores, ref_depth, flipped_counts, get_square_kind, width
            )

        reason = f"本気モード: strong_ai と同じ探索でいちばん良い手 ({elapsed_sec:.1f} 秒、読んだ局面 {searched_nodes})"
        return chosen, get_move_flips(chosen), reason

    candidates = [move for move in moves if not (move_bits[tuple(move)] & engine.near_corner_mask)]
    extra_note = ""
    if not candidates:
        candidates = list(moves)
        extra_note = "角の周りにしか打てないので、角の周りも候補にした。"

    start_time = time.perf_counter()
    raw_scores, completed_depth = engine.evaluate_all_moves(
        my_bits, opp_bits, [move_bits[tuple(move)] for move in candidates], NORMAL_TIME_LIMIT
    )
    scores_by_move = {tuple(move): raw_scores[move_bits[tuple(move)]] for move in candidates}
    chosen, filtered, near_zero_moves, policy_reason = select_normal_move(candidates, scores_by_move)

    if VERBOSE:
        rows = []
        for move in sorted(moves, key=lambda m: -scores_by_move.get(tuple(m), -1e9)):
            val = scores_by_move.get(tuple(move))
            if move == chosen:
                verdict = f"選択 ({policy_reason})"
            elif val is None:
                verdict = "除外 (角の周り)"
            elif move not in filtered:
                verdict = "除外 (最悪の手)"
            elif move in near_zero_moves:
                verdict = f"候補 (±{NORMAL_RANDOM_RANGE:g} 以内)"
            else:
                verdict = "候補"
            eval_text = "-" if val is None else f"{val:+.1f}"
            rows.append((move, flipped_counts[tuple(move)], eval_text, get_square_kind(move), verdict))
        print_move_table(rows)
        log_message(
            f"    (評価値は石何個分の有利さ。全部の手を {completed_depth} 手先と 1 手浅い読みの平均、"
            f"{time.perf_counter() - start_time:.1f} 秒)"
        )
        if extra_note:
            log_message("    " + extra_note)

    return chosen, get_move_flips(chosen), f"普通の手: {policy_reason}"


def get_action(board, moves):
    height = len(board)
    width = len(board[0])
    engine = get_engine(height, width)
    my_bits, opp_bits = board_to_bitboards(board, width, height)

    chosen_move, flipped_bits, reason = choose_move(engine, my_bits, opp_bits, moves, width, height)
    chosen_bit = xy_to_bit(chosen_move, width)

    _game_state.board_after_my_move = (my_bits | chosen_bit | flipped_bits, opp_bits & ~flipped_bits)
    log_message(f"  → 選んだ手: [{chosen_move[0]},{chosen_move[1]}] (返すコマ {flipped_bits.bit_count()})  理由: {reason}")
    return chosen_move
