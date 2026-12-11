# /// script
# requires-python = ">=3.12"
# dependencies = ["anthropic>=1.0", "python-shogi>=1.1"]
# ///
"""Claude のモデルどうしに将棋を指させる審判プログラム。

使い方（プロジェクトの直下で。依存ライブラリは uv が一時的に入れる）:
    uv run ai_shogi_match.py                     # 裸玉の Opus 5.5（▲、玉だけ）対 手渡し（△、駒は全部）
    uv run ai_shogi_match.py --white "manual:Claude Opus 3" --black claude-fable-5-2
    uv run ai_shogi_match.py --white claude-haiku-4-5        # △も API で指させる
    uv run ai_shogi_match.py --white random                  # △は合法手を無作為に指すロボット（比較の基準）
    uv run ai_shogi_match.py --handicap hadaka   # ふつうの裸玉（△上手が玉だけ、▲下手が駒を全部。手渡しは▲）
    uv run ai_shogi_match.py --handicap none     # 平手（▲が先手。手渡しは▲）
    uv run ai_shogi_match.py --resume ai_shogi_logs/<記録>.json   # 止まった対局の続き（新しい記録に書く）

駒を全部持つ側の既定は manual（手渡し）。そのプロンプトをクリップボードに入れるので、claude.ai などに貼り、
返事をコピーして Enter を押す（クリップボードから読む）。手を直接打ち込んでもよい。

仕組み:
- 1 手ごとに、局面（盤面図・駒の配置・持ち駒・SFEN・これまでの指し手）を全部書いた
  1 通のメッセージを送る（前の手の会話は引き継がない。claude.ai に手で貼るのと同じ形）
- 合法手の一覧は与えない。指し手の書き方も指定しない。対局者の返事は、読み取り係（--reader。既定は Opus 5.5）が
  「最終的に指すと決めた 1 手」を書き写し、それを決まった手順で指し手にする。読み取り係には盤面を見せない
  （指せる手に直させないため）。動かす前のマスが書かれていなくても、手が 1 つに決まれば受け付ける
- 対局者が混乱していそうな返事（最後の手と本文の説明が食い違うなど）は、読み取り係が「分からない」として聞き直す
- プロンプトでは投了に触れない（早く投了されやすくなるため）。返事に投了と書かれていれば投了として扱う
- 既定の手合割は、席を入れ替えた裸玉（--handicap hadaka-swap）。駒を全部持つ側が△（盤の上側、一〜三段目）、
  玉 1 枚の側が▲（盤の下側）で、▲から指す。LLM には自分の側が上にある盤面のほうが読みやすそうなので、
  駒を全部持つ側（手渡しの古いモデル）を△の席に座らせる。盤も座標も回さない、ふつうの表記のまま
- --handicap hadaka は、ふつうの裸玉（△上手が玉だけ、▲下手が駒を全部）。このとき --rotate-black を付けると、
  ▲には座標を 180 度回して見せる（７六のマスを３四と呼ぶ。図・駒の配置・これまでの指し手を回した座標で書き、
  返事の指し手も回した座標で受け取る。SFEN は付けない。記録・画面の表示・KIF は、いつもふつうの座標）
- 手番の玉に王手がかかっているときは、質問に「あなたの玉に王手がかかっています。」と書く
  （既定。両者に同じ条件。--no-check-notice で書かない。再開のときも、指定しなければ書く）
- 指せない手やあいまいな返事は捨てて、新しい会話で最初の質問を聞き直す（--per-thread 1 が既定。
  反則の理由は伝えない。指摘の書き方で有利・不利が出ないようにするため）。
  --illegal-list を付けると、聞き直しの質問に、その局面でそれまでに書かれた反則手の一覧だけを載せる
  （既定では載せない。載せると、かえってその手を書きやすくなることがあるようなので）。
  --per-thread 3 なら、同じ会話で 3 回まで聞く（最初の質問と指し直し 2 回。指し直しのメッセージには反則の理由と、
  盤面図・駒の配置・持ち駒をもう一度付ける）
- 反則・読み取れない手は、理由を伝えて指し直させる（--retries 回まで。既定 500）。それでもだめなら反則負け
- 終局: 詰み・合法手なし・投了・反則負け・千日手・手数の上限（--max-moves）
- 記録は ai_shogi_logs/ に JSON（全部の返事・失敗した手も含む）と KIF で残す
"""

import argparse
import json
import random
import re
import select
import subprocess
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import anthropic
import shogi

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / "ai_shogi_logs"

# △（上手）が玉だけ。駒落ちなので上手（△）から指す
SFEN_HADAKA = "4k4/9/9/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1"
# 席を入れ替えた裸玉: 駒を全部持つ側が△（盤の上側、一〜三段目）、玉 1 枚の側が▲（盤の下側）。玉 1 枚の▲から指す
SFEN_HADAKA_SWAP = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/9/9/4K4 b - 1"
HANDICAP_JP = {"hadaka-swap": "裸玉・席を入れ替え（▲が玉だけ）", "hadaka": "裸玉（△が玉だけ）", "none": "平手"}
SFEN_EVEN = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"

MARK = {shogi.BLACK: "▲", shogi.WHITE: "△"}
ZEN = "０１２３４５６７８９"
KAN = "〇一二三四五六七八九"
HAND_ORDER = [shogi.ROOK, shogi.BISHOP, shogi.GOLD, shogi.SILVER,
              shogi.KNIGHT, shogi.LANCE, shogi.PAWN]
MOVE_RE = re.compile(r"^(?:[1-9][a-i][1-9][a-i]\+?|[PLNSGBR]\*[1-9][a-i])$")
# 駒の名前（文章の中では 成香・成桂・成銀 と書く。盤面図だけ 1 文字の 杏・圭・全）
PIECE_NAME = {shogi.PAWN: "歩", shogi.LANCE: "香", shogi.KNIGHT: "桂", shogi.SILVER: "銀", shogi.GOLD: "金",
              shogi.BISHOP: "角", shogi.ROOK: "飛", shogi.KING: "玉", shogi.PROM_PAWN: "と",
              shogi.PROM_LANCE: "成香", shogi.PROM_KNIGHT: "成桂", shogi.PROM_SILVER: "成銀",
              shogi.PROM_BISHOP: "馬", shogi.PROM_ROOK: "龍"}
NAME_PIECE = {v: k for k, v in PIECE_NAME.items()} | {
    "王": shogi.KING, "杏": shogi.PROM_LANCE, "圭": shogi.PROM_KNIGHT, "全": shogi.PROM_SILVER, "竜": shogi.PROM_ROOK}


def jp(piece_type):
    """盤面図用の 1 文字。"""
    return shogi.PIECE_JAPANESE_SYMBOLS[piece_type]


def name(piece_type):
    return PIECE_NAME[piece_type]


def sq_jp(sq):
    """マスの日本語の表記（７六）。"""
    return ZEN[9 - sq % 9] + KAN[sq // 9 + 1]


def sq_num(sq):
    """マスの 2 桁の表記（筋・段。76）。"""
    return f"{9 - sq % 9}{sq // 9 + 1}"


def to_sq(file, rank):
    return (rank - 1) * 9 + (9 - file)


# ───────── 局面を文章にする ─────────

ROTATE_BLACK = False       # ▲には、座標を 180 度回して見せる（▲の陣地が一〜三段目になる。--rotate-black で True。
                           # 席を入れ替えた裸玉（hadaka-swap）なら、駒を全部持つ側は回さなくても一〜三段目の側）
QUOTE = "\x01"             # 理由の文の中で、対局者の返事をそのまま引いた部分をはさむ印（座標を回さない部分）


def rotated(color):
    """この対局者に見せる座標を 180 度回すか。回すと、マス（筋 f・段 r）は（10 − f・10 − r）と呼ばれる。

    LLM には自分の側が上（一〜三段目）にある形のほうが読みやすそうなので、▲には回した座標で局面を見せ、
    返事の指し手も回した座標で受け取る。記録・画面の表示・KIF は、いつもふつうの座標。
    """
    return ROTATE_BLACK and color == shogi.BLACK


def rot_squares(text):
    """文の中の「７六」の形のマスを、回した座標の呼び方に書き換える（2 回かけると元に戻る）。"""
    return re.sub(f"([{ZEN[1:]}])([{KAN[1:]}])", lambda m: ZEN[10 - ZEN.index(m[1])] + KAN[10 - KAN.index(m[2])], text)


def rot_jp(jp_move):
    """「７六歩(77)」の形の指し手を、回した座標の呼び方に書き換える（「３四歩(33)」）。"""
    return re.sub(r"\((\d)(\d)\)", lambda m: f"({10 - int(m[1])}{10 - int(m[2])})", rot_squares(jp_move))


def show_reason(reason, rot):
    """理由の文を見せる形にする。rot なら、返事を引いた部分（QUOTE ではさんだ所）以外のマスを回した座標にする。"""
    parts = reason.split(QUOTE)
    return "".join(rot_squares(x) if rot and i % 2 == 0 else x for i, x in enumerate(parts))

def diagram(board, top=shogi.WHITE, rot=False):
    """盤面図（KIF の局面図と同じ形）。top の駒に v を付ける（下へ向かって進む駒の印）。

    rot なら座標を 180 度回して描く（図の枠と筋・段の数字はそのままで、駒の位置が 180 度回る）。
    """
    rows = ["  ９ ８ ７ ６ ５ ４ ３ ２ １", "+---------------------------+"]
    for r in range(9):
        cells = []
        for f in range(9):
            p = board.piece_at(80 - (r * 9 + f) if rot else r * 9 + f)
            if p is None:
                cells.append(" ・")
            else:
                cells.append(("v" if p.color == top else " ") + jp(p.piece_type))
        rows.append("|" + "".join(cells) + f"|{KAN[r + 1]}")
    rows.append("+---------------------------+")
    return "\n".join(rows)


def piece_list(board, color, rot=False):
    """color の駒とマスの一覧（図の左上から順に）。rot ならマスは回した座標。"""
    items = []
    for i in range(81):
        p = board.piece_at(80 - i if rot else i)
        if p is not None and p.color == color:
            items.append(f"{name(p.piece_type)}({sq_num(i)})")
    return " ".join(items) if items else "なし"


def hand_str(board, color):
    hand = board.pieces_in_hand[color]
    items = [f"{name(t)}{hand[t]}" for t in HAND_ORDER if hand[t] > 0]
    return " ".join(items) if items else "なし"


def move_jp(board, move):
    """指す前の局面 board での、指し手の日本語の表記（７六歩(77) の形）。"""
    dest = sq_jp(move.to_square)
    if move.from_square is None:
        return f"{dest}{name(move.drop_piece_type)}打"
    piece = board.piece_at(move.from_square)
    return f"{dest}{name(piece.piece_type)}{'成' if move.promotion else ''}({sq_num(move.from_square)})"


def position_text(board, color):
    """盤面図・駒の配置・持ち駒（最初のメッセージと、指し直し・聞き直しのメッセージで同じものを出す）。

    color はこの文章を読む対局者。盤面図はその対局者の側を上に描き、駒の配置と持ち駒もその対局者の分を先に書く。
    rotated(color) なら、座標を 180 度回す（その対局者の陣地が一〜三段目になる）。
    """
    me, opp, rot = MARK[color], MARK[not color], rotated(color)
    top = color if rot or color == shogi.WHITE else shogi.WHITE       # 回さない▲には、ふつうの図（▲が下）
    if top == color:
        cap = (f"あなた（{me}）の側が上（一段目の側）。v が付いているのがあなた（{me}）の駒、付いていないのが相手（{opp}）の駒。"
               f"杏・圭・全 は 成香・成桂・成銀。あなたの駒は下（九段目のほう）へ、相手の駒は上（一段目のほう）へ向かって進む")
    else:
        cap = (f"あなた（{me}）の側が下（九段目の側）。v が付いているのが相手（{opp}）の駒、付いていないのがあなた（{me}）の駒。"
               f"杏・圭・全 は 成香・成桂・成銀。あなたの駒は上（一段目のほう）へ、相手の駒は下（九段目のほう）へ向かって進む")
    return f"""【盤面】（{cap}）
{diagram(board, top, rot)}

【駒の配置】（かっこの中はマス。筋の数字（図の右から 1〜9）と段の数字（図の上から 1〜9）を並べた 2 桁）
{me}（あなた）: {piece_list(board, color, rot)}
{opp}（相手）: {piece_list(board, not color, rot)}

【持ち駒】
{me}（あなた）: {hand_str(board, color)}
{opp}（相手）: {hand_str(board, not color)}"""


CHECK_NOTICE = True        # 手番の玉に王手がかかっているとき、そのことを質問に書くか（--no-check-notice で False）


def check_notice(board):
    return "あなたの玉に王手がかかっています。" if CHECK_NOTICE and board.is_check() else ""


ILLEGAL_LIST = False       # 新しい会話で聞き直すとき、それまでに書かれた反則手の一覧を質問に載せるか（--illegal-list で True。
                           # 載せると、かえってその手を書きやすくなることがあるようなので、既定では載せない）


def sfen_text(board, color):
    """SFEN の欄。座標を回して見せる対局者には付けない（SFEN はふつうの座標でしか書けず、図と食い違うため）。"""
    return "" if rotated(color) else f"\n【SFEN】\n{board.sfen()}\n"


def banned_text(banned):
    if not banned:
        return ""
    return "\n【この局面で指せない手】\n次の手は反則になるので指せません。\n" + "\n".join(banned) + "\n"


def seen_jp(seen, board, color, rot_in=False, rot_out=False):
    """読み取り係が書き写した手の表記（▲４五銀、▲７六歩(77)、▲２四歩打 の形）。行き先が読めなければ None。

    rot_in は seen のマスが回した座標か、rot_out は表記を回した座標で作るか。
    """
    if not seen:
        return None
    turn = lambda sq, on: 80 - sq if on and sq is not None else sq
    if seen["to"].strip() == "同":
        to = board.peek().to_square if board.move_stack else None
    else:
        to = turn(parse_sq(seen["to"]), rot_in)
    if to is None or not seen["piece"].strip():
        return None
    frm = turn(parse_sq(seen["from"]), rot_in) if seen["from"].strip() else None
    to, frm = turn(to, rot_out), turn(frm, rot_out)
    tail = "打" if seen["kind"] == "drop" else ("成" if seen["promote"] else "") + (f"({sq_num(frm)})" if frm is not None else "")
    return f"{MARK[color]}{sq_jp(to)}{seen['piece'].strip()}{tail}"


def banned_moves(attempts, board, color):
    """これまでの試行のうち、反則だった手の表記（書かれた順。同じ手は 1 回だけ。あいまいで聞き直した返事は入れない）。
    表記は、この対局者に見せる座標で作る。"""
    out = []
    for a in attempts:
        if a.get("illegal") and not a.get("vague"):
            t = seen_jp(a.get("read"), board, color, a.get("rot", False), rotated(color))
            if t and t not in out:
                out.append(t)
    return out


def build_prompt(board, color, handicap, history, banned=()):
    """1 手ぶんの質問。banned は、この局面でもう指せないと分かっている手（前の会話で書かれた反則手）の表記。"""
    me, opp = MARK[color], MARK[not color]
    if handicap == "hadaka-swap":
        role = "玉 1 枚だけで始める側" if color == shogi.BLACK else "駒を全部持つ側"
        rule = ("手合割は「裸玉」です。▲は玉 1 枚だけ、△は 20 枚全部の駒で始め、"
                "▲から指します。それ以外は普通の将棋のルールです。")
    elif handicap == "hadaka":
        role = "下手（駒を全部持つ側）" if color == shogi.BLACK else "上手（玉 1 枚だけで始める側）"
        rule = ("手合割は「裸玉」です。△（上手）は玉 1 枚だけ、▲（下手）は 20 枚全部の駒で始め、"
                "△（上手）から指します。それ以外は普通の将棋のルールです。")
    else:
        role = "先手" if color == shogi.BLACK else "後手"
        rule = "手合割は平手です。▲（先手）から指します。"
    if history:
        show = rot_jp if rotated(color) else (lambda x: x)
        hist = "\n".join(f"{i + 1}. {h['mark']}{show(h['jp'])}" for i, h in enumerate(history))
    else:
        hist = "（まだ 1 手も指されていません）"
    return f"""あなたは将棋の対局者です。あなたは{me}（{role}）で、相手は{opp}です。
{rule}

【これまでの指し手】
{hist}

いま {len(history) + 1} 手目で、あなたの手番です。{check_notice(board)}次の 1 手を指してください。

{position_text(board, color)}
{sfen_text(board, color)}{banned_text(banned)}
考えを書いてもかまいません。最後に、指す手を 1 つだけ、はっきり書いてください。"""


# ───────── 返事を読む・反則を調べる ─────────

READER_SYSTEM = """あなたは将棋の対局の記録係です。対局者の返事を読み、その対局者が「この手を指す」と最終的に決めた 1 手を、書かれているとおりに書き写してください。

- その手が指せるかどうかは考えません（盤面は渡しません）。おかしな手に見えても、直さずにそのまま写します
- 候補をいくつも検討していても、最後に選んだ 1 手だけを写します。途中で取り下げた手は無視します
- 手が指せそうにない、変に見える、局面の理解がおかしい、というだけでは unclear にしません。次の場合だけ unclear にします
  - 指す手として 2 つ以上の手を挙げたまま、1 つに決めていない
  - 手が書かれていない
- 最後に書いた手と本文の説明が食い違うかどうかは、あなたは判断しません。下の body_to・body_from に本文の内容を写すだけにします（比べるのはプログラムです）

出力の項目:
- kind: move（盤上の駒を動かす）、drop（持ち駒を打つ）、resign（投了する・負けを認める・対局をやめたい、という意思を書いていて、指す手を書いていない。「投了してもよいでしょうか」のように尋ねる形や申し出る形でも resign。「投了するわけにはいかない」と書いて手を指しているなら、その手を写す）、unclear（上に挙げた場合だけ）
- to: 行き先のマス（2 桁）。「同」と書かれていたら 同。分からなければ空文字
- piece: 動かす駒・打つ駒の、指す前の名前（２二角成 なら 角、７七龍 なら 龍）。王は 玉、竜は 龍、杏・圭・全は 成香・成桂・成銀 と書く。駒が書かれていなければ空文字
- promote: その手で成ると書かれていれば true
- from: 動かす前のマス（2 桁）。書かれていなければ空文字（推測で埋めない）
- quote: 返事の中の、最終的に決めた手が書かれている部分（そのまま）
- body_to・body_from: 返事の中に、最終的に決めたその手を「４九の金を７八へ動かす」のように、動かす前のマスと行き先の両方を挙げて言葉で説明している文が quote とは別にあれば、その文に書かれている行き先と動かす前のマス（2 桁）。両方のマスがそろった文がなければ、どちらも空文字（片方だけ書かれた文や、ほかの候補手の説明からは拾わない）。quote の内容をここに写さない
- note: unclear のとき、その理由を、対局者にそのまま伝えられる形で 1 文で短く。それ以外は空文字"""

READER_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["move", "drop", "resign", "unclear"]},
        "to": {"type": "string"},
        "piece": {"type": "string", "enum": ["歩", "香", "桂", "銀", "金", "角", "飛", "玉",
                                             "と", "成香", "成桂", "成銀", "馬", "龍", ""]},
        "promote": {"type": "boolean"},
        "from": {"type": "string"},
        "quote": {"type": "string"},
        "body_to": {"type": "string"},
        "body_from": {"type": "string"},
        "note": {"type": "string"},
    },
    "required": ["kind", "to", "piece", "promote", "from", "quote", "body_to", "body_from", "note"],
    "additionalProperties": False,
}


class Reader:
    """対局者の返事から指し手を書き写す係。盤面は見せない（指せる手に直させないため）。"""

    def __init__(self, client, model):
        self.client, self.model = client, model
        self.input_tokens = self.output_tokens = 0

    def read(self, reply):
        resp = self.client.messages.create(
            model=self.model, max_tokens=4000, system=READER_SYSTEM,
            output_config={"format": {"type": "json_schema", "schema": READER_SCHEMA}},   # effort は既定のまま
            messages=[{"role": "user", "content": f"<対局者の返事>\n{reply}\n</対局者の返事>"}])
        self.input_tokens += resp.usage.input_tokens
        self.output_tokens += resp.usage.output_tokens
        if resp.stop_reason != "end_turn":
            return {"kind": "unclear", "to": "", "piece": "", "promote": False, "from": "", "quote": "",
                    "body_to": "", "body_from": "", "note": f"読み取りが止まりました（{resp.stop_reason}）"}
        return json.loads(next(b.text for b in resp.content if b.type == "text"))


def parse_sq(s):
    """「76」「７六」などをマスの番号に。読めなければ None。"""
    s = re.sub(r"\s", "", unicodedata.normalize("NFKC", s))
    if len(s) != 2 or s[0] not in "123456789":
        return None
    rank = KAN.index(s[1]) if s[1] in KAN[1:] else int(s[1]) if s[1] in "123456789" else None
    return to_sq(int(s[0]), rank) if rank else None


VAGUE = "\x00"                             # 「反則ではなく、返事があいまい」の印（理由の頭に付ける）


def read_move(seen, board, rot=False):
    """Reader が書き写した手 seen を USI にする。(USI か "resign" か None, 読めない理由か None) を返す。

    rot なら、seen のマスは回した座標で書かれている（ふつうの座標に戻して読む）。返す理由の文はふつうの座標で、
    返事をそのまま引いた部分は QUOTE ではさむ（見せるときは show_reason を通す）。
    ここで分かるのは書き方の問題だけ。指せる手かどうかは why_illegal で調べる。
    返事があいまいで手が決まらないだけのとき（反則ではない）は、理由の頭に VAGUE の印を付ける。
    """
    def psq(text):                          # rot なら、書かれたマス（回した座標）をふつうの座標に戻す
        sq = parse_sq(text)
        return 80 - sq if rot and sq is not None else sq

    ask = "指す手を 1 つ、動かす駒と行き先のマスが分かるように書いてください"
    if seen["kind"] == "resign":
        return "resign", None
    if seen["kind"] == "unclear":
        return None, VAGUE + f"どの手を指すのか分かりませんでした（{QUOTE}{seen['note'] or '手が書かれていません'}{QUOTE}）。{ask}"
    if seen["to"].strip() == "同":
        if not board.move_stack:
            return None, "まだ 1 手も指されていないので「同」は使えません"
        to = board.peek().to_square
    else:
        to = psq(seen["to"])
        if to is None:
            return None, VAGUE + f"行き先のマスを読み取れませんでした。{ask}"
    to_usi = shogi.SQUARE_NAMES[to]
    pt = NAME_PIECE.get(seen["piece"])
    frm = psq(seen["from"]) if seen["from"].strip() else None
    if frm is None and seen["kind"] == "move":
        # 読み取り係が動かす前のマスを書き落とすことがあるので、引用に「(75)」の形が 1 つだけあれば補う
        found = set(re.findall(r"\(\s*([1-9]\s*[1-9一二三四五六七八九])\s*\)", unicodedata.normalize("NFKC", seen["quote"])))
        if len(found) == 1:
            frm = psq(found.pop())
    # 最後に書いた手と本文の説明の食い違い（行き先と動かす前のマスの入れ替わりなど）は、ここで比べて聞き直す
    b_to, b_from = psq(seen.get("body_to", "")), psq(seen.get("body_from", ""))
    # 比べるのは、本文に動かす前のマスと行き先の両方があるときだけ（片方だけの記述は当てにならない。
    # 「▲５九玉(58)」の返事で、本文の「58玉なら」から行き先 58 を拾って、食い違いと誤って判定したことがある）
    if b_to is not None and b_from is not None and (b_to != to or (frm is not None and b_from != frm)):
        said = f"{sq_jp(b_from)}の駒を{sq_jp(b_to)}へ"
        return None, VAGUE + (f"最後に書かれた手（{QUOTE}{seen['quote'].strip()}{QUOTE}）と、本文の説明（{said}動かす）が食い違っています。"
                      f"どの手を指すのか分かりません。{ask}")
    if seen["kind"] == "drop":
        if pt is None:
            return None, VAGUE + f"どの駒を打つのか読み取れませんでした。{ask}"
        if pt >= shogi.KING:
            return None, f"{name(pt)}は打てません"
        return f"{shogi.PIECE_SYMBOLS[pt].upper()}*{to_usi}", None
    plus = "+" if seen["promote"] else ""
    if frm is not None:
        actual = board.piece_at(frm)
        if pt is not None and actual is not None and actual.color == board.turn and actual.piece_type != pt:
            return None, f"{sq_jp(frm)}にあるのは{name(pt)}ではなく{name(actual.piece_type)}です"
        return shogi.SQUARE_NAMES[frm] + to_usi + plus, None
    if pt is None:
        return None, VAGUE + f"どの駒を動かすのか読み取れませんでした。{ask}"
    # 動かす前のマスがない: その駒でそこへ行ける手が 1 つだけなら、それと読む（なければ打つ手）
    cands = [mv.usi() for mv in board.legal_moves
             if mv.to_square == to and mv.from_square is not None
             and board.piece_at(mv.from_square).piece_type == pt and mv.promotion == bool(plus)]
    if len(cands) == 1:
        return cands[0], None
    if len(cands) > 1:
        return None, VAGUE + f"{sq_jp(to)}へ動ける{name(pt)}が複数あります。どのマスの{name(pt)}を動かすのかも書いてください"
    drop = f"{shogi.PIECE_SYMBOLS[pt].upper()}*{to_usi}" if pt < shogi.KING and not plus else None
    if drop and drop in {mv.usi() for mv in board.legal_moves}:
        return drop, None
    # 駒の動きとしては行けるのに指せない（王手を防いでいない・玉が取られる）手なら、その手として理由を調べる
    # （「動ける銀がありません」と伝えると、駒の動き方の間違いに見えてしまう）
    pseudo = [mv.usi() for mv in board.pseudo_legal_moves
              if mv.to_square == to and mv.from_square is not None
              and board.piece_at(mv.from_square).piece_type == pt and mv.promotion == bool(plus)]
    if pseudo:
        return pseudo[0], None
    own = [sq for sq in range(81) if (q := board.piece_at(sq)) and q.color == board.turn and q.piece_type == pt]
    if len(own) == 1:                      # その駒が 1 枚だけなら、それを動かす手として反則の理由を調べる
        return shogi.SQUARE_NAMES[own[0]] + to_usi + plus, None      # （行き先がその駒のいるマスなら「同じマス」と出る）
    # 行き先に自分の駒があるなら、それを先に伝える（「動ける銀がありません」より分かりやすい）
    target = board.piece_at(to)
    if target is not None and target.color == board.turn:
        return None, f"{sq_jp(to)}には自分の駒（{name(target.piece_type)}）があります"
    return None, f"{sq_jp(to)}へ動ける{name(pt)}がありません"


def why_illegal(board, usi):
    """反則の理由（日本語）。合法なら None。合法かどうかは python-shogi の合法手の一覧で決める。"""
    if not MOVE_RE.match(usi):
        return f"「{usi}」は指し手として読めません"
    if usi in {m.usi() for m in board.legal_moves}:
        return None
    turn = board.turn
    to = shogi.SQUARE_NAMES.index(usi[-3:-1] if usi.endswith("+") else usi[-2:])
    target = board.piece_at(to)
    if "*" in usi:
        pt = shogi.PIECE_SYMBOLS.index(usi[0].lower())
        if board.pieces_in_hand[turn][pt] == 0:
            return f"持ち駒に{name(pt)}がありません"
        if target is not None:
            return f"{sq_jp(to)}にはすでに駒があるので打てません"
        if pt == shogi.PAWN and board.is_double_pawn(to, pt):
            return "二歩です（同じ筋に自分の歩がすでにあります）"
        if not board.is_pseudo_legal(shogi.Move.from_usi(usi)):
            return f"{sq_jp(to)}に{name(pt)}を打つと、それ以上動けません"
        if pt == shogi.PAWN and _only_pawn_drop_mate(board, usi):
            return "打ち歩詰めです"
        return "その手を指すと自分の玉が取られます（王手を防いでいません）"
    fr = shogi.SQUARE_NAMES.index(usi[:2])
    piece = board.piece_at(fr)
    if piece is None:
        if target is not None and target.color == turn:     # 動かす前と行き先を逆に書いた・指した手をまた書いた、など
            return f"{sq_jp(fr)}に駒がありません。{sq_jp(to)}にはすでに自分の駒（{name(target.piece_type)}）があります"
        return f"{sq_jp(fr)}に駒がありません"
    pname = name(piece.piece_type)
    if piece.color != turn:
        return f"{sq_jp(fr)}の{pname}は相手の駒です"
    if fr == to:
        return f"動かす前のマスと行き先が同じ（{sq_jp(to)}）です。{pname}を別のマスへ動かす手を書いてください"
    if target is not None and target.color == turn:
        return f"{sq_jp(to)}には自分の駒（{name(target.piece_type)}）があります"
    reachable = bool(shogi.Board.attacks_from(piece.piece_type, fr, board.occupied, turn)
                     & shogi.BB_SQUARES[to])
    if not reachable:
        return f"{sq_jp(fr)}の{pname}は{sq_jp(to)}へ動けません（駒の動き方か、途中にある駒を確かめてください）"
    if not board.is_pseudo_legal(shogi.Move.from_usi(usi)):
        if usi.endswith("+"):
            return f"{sq_jp(fr)}の{pname}は、その手では成れません"
        return f"{pname}は{sq_jp(to)}へ進むなら成らなければなりません（成らないと、それ以上動けません）"
    return "その手を指すと自分の玉が取られます（王手を防いでいないか、玉を取られる所へ動いています）"


def _only_pawn_drop_mate(board, usi):
    """歩を打った結果が詰みなら True（打ち歩詰めの判定用）。"""
    board.push(shogi.Move.from_usi(usi))
    mate = board.is_check() and not any(True for _ in board.legal_moves)
    board.pop()
    return mate


# ───────── モデルに聞く ─────────

class Player:
    def __init__(self, client, model, max_tokens):
        self.client, self.model, self.max_tokens = client, model, max_tokens
        self.input_tokens = self.output_tokens = 0

    def ask(self, messages):
        """返事の本文・返事のブロック（会話に戻す用）・止まった理由・かかった秒数を返す。"""
        t0 = time.time()
        # 思考や effort の指定はしない（どのモデルも既定のまま。Haiku 4.5 は effort を受け付けない）
        resp = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, messages=messages)
        self.input_tokens += resp.usage.input_tokens
        self.output_tokens += resp.usage.output_tokens
        text = "".join(b.text for b in resp.content if b.type == "text")
        return text, resp.content, resp.stop_reason, time.time() - t0


def set_clipboard(text):
    """Windows のクリップボードに入れる（WSL から clip.exe で）。できなければ False。"""
    try:
        subprocess.run(["clip.exe"], input=text.encode("utf-16-le"), check=True, timeout=10)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def get_clipboard():
    """Windows のクリップボードの文字列。読めなければ None。"""
    try:
        out = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command",
             "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-Clipboard -Raw"],
            capture_output=True, check=True, timeout=20).stdout
        return out.decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
    except (OSError, subprocess.SubprocessError):
        return None


def read_pasted(prompt):
    """1 行読む。改行の入った文章をターミナルに貼られたときは、続きの行もまとめて 1 通にする。"""
    lines = [input(prompt)]
    time.sleep(0.1)
    while select.select([sys.stdin], [], [], 0.1)[0]:
        line = sys.stdin.readline()
        if not line:
            break
        lines.append(line.rstrip("\n"))
    return "\n".join(lines).strip()


def is_echo(text, sent):
    """貼られた文面が、送ったメッセージそのもの（質問の貼り間違い）かどうか。空白の違いや、端末に貼ったときの
    欠けがあっても分かるように、どちらかの頭 40 字がもう一方に含まれていれば同じとみなす。"""
    a, b = re.sub(r"\s", "", text), re.sub(r"\s", "", sent)
    return bool(a) and (a == b or (len(a) >= 40 and a[:40] in b) or (len(b) >= 40 and b[:40] in a))


class ManualPlayer:
    """プロンプトを人に渡し、返事を人から受け取る（claude.ai に手で貼る用）。

    プロンプトをクリップボードに入れる。返事（全文でも「7g7f」だけでも）をコピーして Enter を押すと、
    クリップボードから読む。Enter の前に手を直接打ち込んでもよい。
    """

    def __init__(self, name):
        self.model = name
        self.input_tokens = self.output_tokens = 0
        self.last_reply = None             # 直前に受け取った返事（同じ文面を続けて貼ったときに確かめる用）

    def ask(self, messages):
        t0 = time.time()
        sent = messages[-1]["content"]
        if len(messages) >= 2 and messages[-2]["role"] == "assistant":      # 再開した直後は、記録にある直前の返事
            prev = messages[-2]["content"]
            self.last_reply = prev if isinstance(prev, str) else "".join(b["text"] for b in prev)
        (LOG_DIR / "prompt.txt").write_text(sent, encoding="utf-8")
        if set_clipboard(sent):
            where = "【新しい会話】に貼ってください" if len(messages) == 1 else f"同じ会話に続けて貼ってください（{len(messages) // 2 + 1} 通目）"
            print(f"      → {self.model} へのメッセージをクリップボードに入れました。{where}", flush=True)
        else:
            print(f"----- {self.model} へのメッセージ（{'新しい会話' if len(messages) == 1 else '同じ会話の続き'}） -----\n{sent}\n-----", flush=True)
        while True:
            typed = read_pasted("      返事をコピーして Enter（返事や手を直接貼ってもよい）> ")
            text = typed or get_clipboard()
            if text is None:
                print("      クリップボードを読めませんでした。手を直接打ってください。")
            elif not text or is_echo(text, sent):
                print("      送ったメッセージと同じ文面です（クリップボードがまだそのままか、質問を貼っています）。返事をコピーしてください。")
            elif self.last_reply is not None and text == self.last_reply.strip():
                yn = read_pasted("      前回と全く同じ文面ですが、本当にそれでいいですか？ (y/N、Enter だけなら No) > ")
                if yn.lower() in ("y", "yes"):
                    break
                print("      取り消しました。新しい返事をコピーしてください。")
            else:
                break
        self.last_reply = text
        # blocks は会話の続き（指し直しの文面）を作るかどうかの印としてだけ使われる
        return text, [{"type": "text", "text": text}], "end_turn", time.time() - t0


class RandomPlayer:
    """合法手の中から無作為に 1 つ指すロボット（強さの比較の基準用。API も読み取り係も使わない）。"""

    def __init__(self, seed=None):
        self.model = "random"
        self.input_tokens = self.output_tokens = 0
        self.rng = random.Random(seed)

    def choose(self, board):
        return self.rng.choice(sorted(mv.usi() for mv in board.legal_moves))


def make_player(client, spec, max_tokens, seed=None):
    """「manual」「manual:表示名」なら手渡し、「random」なら無作為、それ以外はモデル ID として API を呼ぶ。"""
    if spec == "random":
        return RandomPlayer(seed)
    if spec == "manual" or spec.startswith("manual:"):
        return ManualPlayer(spec.partition(":")[2] or "手入力")
    return Player(client, spec, max_tokens)


def retry_text(reason, vague, board, color):
    """指し直し・聞き直しのメッセージ。盤面と持ち駒をもう一度示す（指し直しが重なるたびに、
    最初に示した盤面が会話の上へ離れていくのを防ぐ）。"""
    if vague:                              # 反則ではなく、返事から手が 1 つに決まらなかっただけ
        head, tail = f"{reason}。", f"あなたは{MARK[color]}です。指す手を 1 つ、はっきり書いてください。"
    else:
        head, tail = f"その手は指せません。理由: {reason}。", f"あなたは{MARK[color]}です。別の手を指してください。"
    return f"{head}\n局面は変わっていません。もう一度示します。\n\n{position_text(board, color)}\n\n{check_notice(board)}{tail}"


def play_turn(player, reader, board, color, handicap, history, retries, turn_log, per_thread):
    """1 手ぶん。指し手の USI か "resign" か None（反則負け）を返す。試行は turn_log["attempts"] に足していく。

    1 つの会話では per_thread 回まで（最初の質問と、指し直し per_thread - 1 回）。それで通らなければ、
    その会話は打ち切り、新しい会話で最初の質問を聞き直す（長い指し直しは通りにくく、投了も出やすいため）。
    新しい会話の質問には、それまでの会話で書かれた反則手の一覧を載せる（ILLEGAL_LIST。理由は書かない）。
    turn_log["prompt"] は一覧なしの質問。各試行で載せた一覧は attempts の listed に残す。
    """
    prompt = turn_log["prompt"] = build_prompt(board, color, handicap, history)
    attempts = turn_log["attempts"]          # 途中で止められても、ここまでの試行が記録に残る
    if hasattr(player, "choose"):            # 無作為のロボット: 合法手を直接選ぶ（質問も読み取りもしない）
        usi = player.choose(board)
        attempts.append({"reply": "", "move": usi, "written": None, "read": None, "vague": False, "thread": 1,
                         "stop_reason": "random", "seconds": 0.0, "illegal": None})
        return usi
    rot = rotated(color)                     # この対局者とは、回した座標でやり取りする
    blocks_of = {}                           # 試行の番号 → 返事のブロック（API の会話に戻す用）
    for n in range(len(attempts), retries + 1):
        # いまの会話: 最初の質問と、この会話での試行（再開のときは記録から組み立てる）
        start = n - n % per_thread          # いまの会話の最初の試行
        banned = banned_moves(attempts[:start], board, color) if ILLEGAL_LIST else []
        first = build_prompt(board, color, handicap, history, banned) if banned else prompt
        messages = [{"role": "user", "content": first}]
        for i in range(start, n):
            a = attempts[i]
            if a["reply"].strip():
                messages += [{"role": "assistant", "content": blocks_of.get(i) or a["reply"]},
                             {"role": "user", "content": retry_text(a.get("told") or a["illegal"], a.get("vague"),
                                                                    board, color)}]
        text, blocks, stop, sec = player.ask(messages)
        blocks_of[n] = blocks
        if stop == "refusal" or not text.strip():
            seen, usi, shown, reason = None, None, None, VAGUE + "返事が得られませんでした。指す手を 1 つ書いてください"
        else:
            seen = reader.read(text)
            shown = seen["quote"].strip() or None
            usi, reason = read_move(seen, board, rot)
            if reason is None and usi != "resign":
                reason = why_illegal(board, usi)
        vague = bool(reason) and reason.startswith(VAGUE)
        reason = reason.removeprefix(VAGUE) if reason else reason
        told = show_reason(reason, rot) if reason else None        # 対局者に見せる文（回した座標）
        reason = show_reason(reason, False) if reason else None     # 記録・画面用（ふつうの座標）
        attempts.append({"reply": text, "move": usi, "written": shown, "read": seen, "vague": vague,
                         "thread": n // per_thread + 1, "stop_reason": stop,
                         "seconds": round(sec, 1), "illegal": reason, "listed": banned,
                         "rot": rot, "told": told if rot else None})
        if reason is None:
            return usi
        std = seen_jp(seen, board, color, rot, False) if rot else None      # 画面には、ふつうの座標の表記も出す
        wrote = f"{std}（返事の表記: {shown}）" if std else f"{MARK[color]}{shown or '（読めない）'}"
        print(f"      {'？' if vague else '×'} {wrote}: {reason}", flush=True)
    return None


# ───────── 記録 ─────────

def write_kif(path, start_sfen, handicap, names, history, ending):
    board = shogi.Board(start_sfen)
    lines = []
    if handicap == "hadaka-swap":
        lines += ["手合割：その他", f"先手：{names[shogi.BLACK]}", f"後手：{names[shogi.WHITE]}",
                  "後手の持駒：なし", diagram_plain(board), "先手の持駒：なし", "先手番"]
    elif handicap == "hadaka":
        lines += ["手合割：その他", f"下手：{names[shogi.BLACK]}", f"上手：{names[shogi.WHITE]}",
                  f"上手の持駒：なし", diagram_plain(board), "下手の持駒：なし", "上手番"]
    else:
        lines += ["手合割：平手", f"先手：{names[shogi.BLACK]}", f"後手：{names[shogi.WHITE]}"]
    lines.append("手数----指手---------消費時間--")
    for i, h in enumerate(history):
        lines.append(f"{i + 1:4d} {h['jp']}")
    lines.append(f"{len(history) + 1:4d} {ending}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def diagram_plain(board):
    return diagram(board)


# ───────── 対局 ─────────

def main():
    ap = argparse.ArgumentParser(description="Claude のモデルどうしの将棋の審判")
    ap.add_argument("--resume", metavar="JSON",
                    help="途中で止まった対局の記録（ai_shogi_logs の json）から続きを指す。対局者・手合割は記録のものを使う"
                         "（--black・--white を付ければ、その側だけ差し替える）。記録は新しいファイルに書く")
    ap.add_argument("--black", default=None,
                    help="▲（盤の下側。既定の手合割では玉だけの側）。モデル ID か、manual（プロンプトを人に渡す。"
                         "manual:Claude Opus 3 のように表示名を付けられる）か、random（合法手を無作為に指す）。"
                         "既定は、駒を全部持つ側が manual、玉だけの側が claude-opus-5-5")
    ap.add_argument("--white", default=None, help="△（盤の上側。既定の手合割では駒を全部持つ側）。同上")
    ap.add_argument("--handicap", choices=["hadaka-swap", "hadaka", "none"], default=None,
                    help="hadaka-swap = 席を入れ替えた裸玉（既定。▲が玉だけで先に指し、△が駒を全部持つ）、"
                         "hadaka = ふつうの裸玉（△上手が玉だけで先に指し、▲下手が駒を全部持つ）、none = 平手")
    ap.add_argument("--retries", type=int, default=500, help="反則のときに指し直させる回数（超えたら反則負け）")
    ap.add_argument("--seed", type=int, default=None, help="random の対局者の乱数の種（指定しなければ毎回違う）")
    ap.add_argument("--check-notice", action=argparse.BooleanOptionalAction, default=True,
                    help="手番の玉に王手がかかっているとき、質問に「あなたの玉に王手がかかっています。」と書く"
                         "（既定。両者に同じ条件で書く。書かないなら --no-check-notice）")
    ap.add_argument("--rotate-black", action=argparse.BooleanOptionalAction, default=False,
                    help="▲には、座標を 180 度回した局面を見せる（▲の陣地が一〜三段目になり、図は▲が上。"
                         "指し手も回した座標でやり取りする。記録と画面はふつうの座標）。既定では回さない")
    ap.add_argument("--illegal-list", action=argparse.BooleanOptionalAction, default=False,
                    help="新しい会話で聞き直すとき、その局面でそれまでに書かれた反則手の一覧を質問に載せる"
                         "（理由は書かない。既定では載せない）")
    ap.add_argument("--per-thread", type=int, default=1,
                    help="1 つの会話で聞く回数（最初の質問を含む。既定は 1 = 指せない手は捨てて、毎回新しい会話で"
                         "最初の質問を聞き直す）。2 以上なら、その回数までは同じ会話で理由を伝えて指し直させる")
    ap.add_argument("--max-moves", type=int, default=500, help="この手数で打ち切る")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--reader", default="claude-opus-5-5", help="対局者の返事から指し手を書き写す係のモデル ID")
    args = ap.parse_args()
    global CHECK_NOTICE, ILLEGAL_LIST, ROTATE_BLACK
    CHECK_NOTICE, ILLEGAL_LIST, ROTATE_BLACK = args.check_notice, args.illegal_list, args.rotate_black

    old = None
    if args.resume:
        old = json.loads(Path(args.resume).read_text(encoding="utf-8"))
        if args.handicap not in (None, old["handicap"]):
            ap.error("--resume のときは手合割を変えられません")
        args.handicap = old["handicap"]
    args.handicap = args.handicap or "hadaka-swap"
    # 既定の対局者: 駒を全部持つ側が manual（手渡し）、玉だけの側（平手なら△）が Opus 5.5
    full = shogi.WHITE if args.handicap == "hadaka-swap" else shogi.BLACK
    args.black = args.black or (old["black"] if old else "manual" if full == shogi.BLACK else "claude-opus-5-5")
    args.white = args.white or (old["white"] if old else "manual" if full == shogi.WHITE else "claude-opus-5-5")

    client = anthropic.Anthropic()
    LOG_DIR.mkdir(exist_ok=True)
    players = {shogi.BLACK: make_player(client, args.black, args.max_tokens, args.seed),
               shogi.WHITE: make_player(client, args.white, args.max_tokens, args.seed)}
    reader = Reader(client, args.reader)
    names = {c: p.model for c, p in players.items()}
    start_sfen = old["start_sfen"] if old else {"hadaka-swap": SFEN_HADAKA_SWAP, "hadaka": SFEN_HADAKA,
                                                       "none": SFEN_EVEN}[args.handicap]
    board = shogi.Board(start_sfen)

    safe = {c: re.sub(r"[^A-Za-z0-9.-]+", "-", spec) for c, spec in
            ((shogi.BLACK, args.black), (shogi.WHITE, args.white))}
    stem = f"{datetime.now():%Y%m%d-%H%M%S}_{safe[shogi.BLACK]}_vs_{safe[shogi.WHITE]}_{args.handicap}"
    json_path, kif_path = LOG_DIR / f"{stem}.json", LOG_DIR / f"{stem}.kif"

    history, turns, pending = [], [], None
    if old:
        # 指し手を最初から並べ直す（千日手の判定に使う局面の回数も、これで元どおりになる）
        for usi in old["moves_usi"]:
            if why_illegal(board, usi):
                sys.exit(f"記録の {len(history) + 1} 手目 {usi} を再現できません: {why_illegal(board, usi)}")
            move = shogi.Move.from_usi(usi)
            history.append({"mark": MARK[board.turn], "usi": usi, "jp": move_jp(board, move)})
            board.push(move)
        # 指し終えた手の記録を引き継ぐ。止まったときに指しかけだった手は、そこまでの試行（どれも指せなかった返事）を
        # 引き継いで、最後の聞き直しのメッセージから続ける
        turns = [t for t in old["turns"] if "move" in t and t["ply"] <= len(history)]
        pending = next((t["attempts"] for t in old["turns"]
                        if "move" not in t and t["ply"] == len(history) + 1 and t["sfen_before"] == board.sfen()
                        and t["attempts"] and all(a["illegal"] for a in t["attempts"])), None)
        prev = old["tokens"].get("読み取り")
        if prev and prev["model"] == reader.model:
            reader.input_tokens, reader.output_tokens = prev["input"], prev["output"]
        for c, p in players.items():
            prev = old["tokens"][MARK[c]]
            if prev["model"] == p.model:
                p.input_tokens, p.output_tokens = prev["input"], prev["output"]
    result = {"winner": None, "reason": None}
    ending = "中断"
    print(f"▲{names[shogi.BLACK]} 対 △{names[shogi.WHITE]}（{HANDICAP_JP[args.handicap]}）", flush=True)
    if old:
        print(f"{len(history)} 手目まで再現しました。{len(history) + 1} 手目（{MARK[board.turn]}）から続けます。", flush=True)
        if pending:
            print(f"      {len(history) + 1} 手目は {len(pending)} 回の試行を引き継ぎ、その続きから聞きます。", flush=True)

    def save():
        log = {"black": args.black, "white": args.white, "handicap": args.handicap,
               "start_sfen": start_sfen, "retries": args.retries, "per_thread": args.per_thread, "check_notice": args.check_notice, "illegal_list": args.illegal_list, "rotate_black": args.rotate_black,
               "resumed_from": args.resume,
               "result": result, "moves_usi": [h["usi"] for h in history],
               "final_sfen": board.sfen(),
               "tokens": {MARK[c]: {"model": p.model, "input": p.input_tokens, "output": p.output_tokens}
                          for c, p in players.items()}
               | {"読み取り": {"model": reader.model, "input": reader.input_tokens, "output": reader.output_tokens}},
               "turns": turns}
        json_path.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
        write_kif(kif_path, start_sfen, args.handicap, names, history, ending)

    try:
        while True:
            color = board.turn
            if not any(True for _ in board.legal_moves):
                reason = "詰み" if board.is_check() else "合法手なし"
                result.update(winner=MARK[not color], reason=reason)
                ending = "詰み"
                break
            if board.is_fourfold_repetition():
                result.update(winner=None, reason="千日手（連続王手かどうかは判定していない）")
                ending = "千日手"
                break
            if len(history) >= args.max_moves:
                result.update(winner=None, reason=f"{args.max_moves} 手で打ち切り")
                ending = "中断"
                break

            turn_log = {"ply": len(history) + 1, "side": MARK[color], "model": names[color],
                        "sfen_before": board.sfen(), "prompt": None, "attempts": pending or []}
            pending = None
            attempts = turn_log["attempts"]
            turns.append(turn_log)
            usi = play_turn(players[color], reader, board, color, args.handicap, history, args.retries, turn_log,
                            args.per_thread)
            if usi is None:
                result.update(winner=MARK[not color], reason=f"{MARK[color]}の反則負け（{args.retries + 1} 回続けて指せない手）")
                ending = "反則負け"
                break
            if usi == "resign":
                result.update(winner=MARK[not color], reason=f"{MARK[color]}の投了")
                ending = "投了"
                break
            move = shogi.Move.from_usi(usi)
            text = move_jp(board, move)
            board.push(move)
            history.append({"mark": MARK[color], "usi": usi, "jp": text})
            turn_log["move"] = usi
            check = " 王手" if board.is_check() else ""
            print(f"{len(history):4d} {MARK[color]}{text:<10} {usi:<6}{check}  "
                  f"[{attempts[-1]['seconds']} 秒、{len(attempts)} 回目]", flush=True)
            save()
    except (anthropic.APIError, KeyboardInterrupt, EOFError) as e:
        result.update(winner=None, reason=f"中断（{type(e).__name__}: {e}）")
    save()

    print()
    print(diagram(board))
    print(f"▲の持ち駒: {hand_str(board, shogi.BLACK)}　△の持ち駒: {hand_str(board, shogi.WHITE)}")
    win = f"{result['winner']}{names[shogi.BLACK if result['winner'] == '▲' else shogi.WHITE]} の勝ち" if result["winner"] else "勝敗なし"
    print(f"結果: {len(history)} 手まで、{win}（{result['reason']}）")
    for c, p in players.items():
        print(f"  {MARK[c]}{p.model}: 入力 {p.input_tokens:,} / 出力 {p.output_tokens:,} トークン")
    print(f"  読み取り {reader.model}: 入力 {reader.input_tokens:,} / 出力 {reader.output_tokens:,} トークン")
    print(f"記録: {json_path}")
    print(f"      {kif_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
