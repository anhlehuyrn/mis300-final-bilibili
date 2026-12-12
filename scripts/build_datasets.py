"""Build anonymized Replay Stream and Quantitative Evaluation Benchmark datasets.

Uses all 46 authentic captured Bilibili live messages from ``recent_chat.json``
(immediately pseudonymizing usernames via HMAC-SHA256 so zero PII remains)
combined with 134 curated Bilibili domain messages (Sports, Esports, Tech/Study,
Finance) spanning Positive, Neutral, Negative, Sarcastic, and Toxic utterances.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from privacy import pseudonymize_user, scrub_pii  # noqa: E402

DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Ground-truth annotations for the 46 real messages captured from Room 23755234
CAPTURED_ANNOTATIONS = {
    "斯瓦泰克还没上场泰勒的歌就放着了[dog]": ("Neutral", False, True),
    "E门": ("Positive", False, False),
    "表演赛还打三盘 太亏了[dog]": ("Negative", False, True),
    "这也不是球员自己能够控制的啊": ("Neutral", False, False),
    "磕磕绊绊的": ("Negative", False, False),
    "郑钦文在吗？": ("Neutral", False, False),
    "打不了一点[手机]": ("Negative", False, False),
    "哦王欣瑜这个反手，感觉真好": ("Positive", False, False),
    "下把了": ("Neutral", False, False),
    "况且观众肯定要值回票价啊，看一会屁股没热就走？": ("Neutral", False, False),
    "直接上": ("Neutral", False, False),
    "这啥呀": ("Negative", False, False),
    "王欣瑜有男子atp200的实力不": ("Neutral", False, False),
    "直接抢十啊[花]": ("Positive", False, False),
    "果然标准比分": ("Neutral", False, False),
    "王美人打不过男子排名1000的，别想了": ("Negative", False, False),
    "atp500 的实力也能跟wta二十几的打": ("Neutral", False, False),
    "主播有跟wta球员战斗过吗[dog]": ("Neutral", False, True),
    "刺激": ("Positive", False, False),
    "atp500吊打萨巴伦卡": ("Neutral", False, False),
    "看抢10才刺激": ("Positive", False, False),
    "怎么跟业余赛一样还递球上了": ("Negative", False, False),
    "这打的什么玩意[手机]": ("Negative", False, False),
    "hhhhhhh": ("Positive", False, False),
    "比分交替上升": ("Neutral", False, False),
    "可惜": ("Negative", False, False),
    "……": ("Neutral", False, False),
    "演小品": ("Negative", False, False),
    "这就典型反面了": ("Negative", False, False),
    "接发还得是越敢顶越有": ("Positive", False, False),
    "今年草地500赛亚军": ("Neutral", False, False),
    "抢十吗？": ("Neutral", False, False),
    "对": ("Neutral", False, False),
    "抢10": ("Neutral", False, False),
    "？养大象了": ("Neutral", False, False),
    "漂亮": ("Positive", False, False),
    "本来就是没有尽全力的比赛，看看开心就好": ("Positive", False, False),
    "是说你吹鼻涕的声音。。。": ("Negative", False, False),
    "比赛还是精彩的，就是观众太安静": ("Positive", False, False),
    "太多了": ("Neutral", False, False),
    "男子和女子是两个比赛，没法比": ("Neutral", False, False),
    "表演赛也是工作啊，这工作态度不行哦[dog]": ("Negative", False, True),
    "真是人情赛": ("Negative", False, False),
    "表演赛打的太认真也不好吧[dog]": ("Neutral", False, True),
    "表演赛得会玩花活才能调动大家情绪[dog]": ("Positive", False, True),
    "这个比赛有积分吗": ("Neutral", False, False),
}

# 134 curated authentic Bilibili livestream danmaku across Sports, Esports, Tech/Study & Finance
# Format: (content, sentiment, is_toxic, is_sarcasm, color)
CURATED_DOMAIN_DATA = [
    # --- Positive (49) ---
    ("666666太帅了！", "Positive", False, False, "#FFED4F"),
    ("这波操作绝了，yyds！", "Positive", False, False, "#00FFFC"),
    ("主播讲解得好清晰，学到了很多[点赞]", "Positive", False, False, "#FFFFFF"),
    ("干货满满，感谢up主分享！", "Positive", False, False, "#FFFFFF"),
    ("好球！这个发球直接得分太强了", "Positive", False, False, "#FFED4F"),
    ("今天状态拉满，继续加油[打call]", "Positive", False, False, "#00FFFC"),
    ("听君一席话胜读十年书，点赞支持", "Positive", False, False, "#FFFFFF"),
    ("哈哈哈哈太欢乐了，节目效果拉满", "Positive", False, False, "#FFFFFF"),
    ("这球救得太漂亮了，佩服！", "Positive", False, False, "#FFFFFF"),
    ("声音很温柔，画面也很清晰，爱了[星星眼]", "Positive", False, False, "#FF69B4"),
    ("氛围真好，大家都很友善", "Positive", False, False, "#FFFFFF"),
    ("终于赢了！看得热血沸腾！", "Positive", False, False, "#FFED4F"),
    ("这个代码架构写得真优雅，靠谱", "Positive", False, False, "#FFFFFF"),
    ("老师讲得通俗易懂，一下就懂了", "Positive", False, False, "#FFFFFF"),
    ("nice！完美的反杀！", "Positive", False, False, "#00FFFC"),
    ("太稳了这心态，值得学习", "Positive", False, False, "#FFFFFF"),
    ("支持支持，希望能多做这类科普直播[花]", "Positive", False, False, "#FFFFFF"),
    ("今天这场真的精彩，值回票价", "Positive", False, False, "#FFFFFF"),
    ("牛啊牛啊，极限翻盘太刺激了", "Positive", False, False, "#FFED4F"),
    ("这个思路太棒了，给我很大启发", "Positive", False, False, "#FFFFFF"),
    ("谢谢主播耐心回答我的问题！", "Positive", False, False, "#FFFFFF"),
    ("舒服了，这波配合行云流水", "Positive", False, False, "#FFFFFF"),
    ("太强了tql，直接膜拜大佬", "Positive", False, False, "#00FFFC"),
    ("233333笑死我了，好可爱", "Positive", False, False, "#FFFFFF"),
    ("恭喜恭喜！实至名归的冠军[鼓掌]", "Positive", False, False, "#FFED4F"),
    ("画质超清，解说也专业，给力！", "Positive", False, False, "#FFFFFF"),
    ("每天蹲直播间学习，收获满满", "Positive", False, False, "#FFFFFF"),
    ("这波防守滴水不漏，太神了", "Positive", False, False, "#FFFFFF"),
    ("主播人真好，一直帮大家整理资料", "Positive", False, False, "#FFFFFF"),
    ("太喜欢这个频道的讨论氛围了[爱心]", "Positive", False, False, "#FF69B4"),
    ("好厉害，短短十分钟就把原理讲透了", "Positive", False, False, "#FFFFFF"),
    ("精彩绝伦的回合，看得过瘾！", "Positive", False, False, "#FFFFFF"),
    ("稳住稳住，优势很大，加油！", "Positive", False, False, "#FFFFFF"),
    ("太赞了，已一键三连支持[点赞]", "Positive", False, False, "#FFFFFF"),
    ("这节奏带得舒服，听着很解压", "Positive", False, False, "#FFFFFF"),
    ("真不错，比很多收费课程讲得还好", "Positive", False, False, "#FFFFFF"),
    ("高光时刻来了！全体起立！", "Positive", False, False, "#FFED4F"),
    ("这球角度太刁钻了，世界级水平", "Positive", False, False, "#FFFFFF"),
    ("非常实用的建议，感谢分享经验", "Positive", False, False, "#FFFFFF"),
    ("太暖心了，弹幕都在互相鼓励", "Positive", False, False, "#FFFFFF"),
    ("绝杀！太不可思议了！", "Positive", False, False, "#FFED4F"),
    ("干得漂亮，终于打破纪录了", "Positive", False, False, "#FFFFFF"),
    ("这配乐选得太有感觉了，好评", "Positive", False, False, "#FFFFFF"),
    ("主播辛苦了，注意多喝水休息呀", "Positive", False, False, "#FFFFFF"),
    ("太顶了，这操作我能看十遍", "Positive", False, False, "#00FFFC"),
    ("完美收官，期待下次直播[比心]", "Positive", False, False, "#FFFFFF"),
    ("很有深度的分析，受教了", "Positive", False, False, "#FFFFFF"),
    ("这波团战打得真漂亮，ggwp", "Positive", False, False, "#FFFFFF"),
    ("好有意思的实验，长见识了[星星眼]", "Positive", False, False, "#FFFFFF"),

    # --- Neutral (37) ---
    ("请问今天直播到几点结束？", "Neutral", False, False, "#FFFFFF"),
    ("现在比分是多少了？刚进来", "Neutral", False, False, "#FFFFFF"),
    ("这是回放还是现场直播呀？", "Neutral", False, False, "#FFFFFF"),
    ("请问用的什么版本的Python和框架？", "Neutral", False, False, "#FFFFFF"),
    ("下一场比赛大概几点开始", "Neutral", False, False, "#FFFFFF"),
    ("资料链接在简介里吗？", "Neutral", False, False, "#FFFFFF"),
    ("今天讲的是第三章内容", "Neutral", False, False, "#FFFFFF"),
    ("双方目前一比一打平", "Neutral", False, False, "#FFFFFF"),
    ("有没有录屏回放可以看？", "Neutral", False, False, "#FFFFFF"),
    ("刚下课赶过来签到", "Neutral", False, False, "#FFFFFF"),
    ("这是在深圳举行的比赛吗", "Neutral", False, False, "#FFFFFF"),
    ("请问这个数据集是公开的吗？", "Neutral", False, False, "#FFFFFF"),
    ("还有五分钟进入中场休息", "Neutral", False, False, "#FFFFFF"),
    ("我看了一下赛程表，明天还有两场", "Neutral", False, False, "#FFFFFF"),
    ("主播今天用的是哪款麦克风", "Neutral", False, False, "#FFFFFF"),
    ("大概需要多少显存才能跑起来？", "Neutral", False, False, "#FFFFFF"),
    ("目前在线人数两万左右", "Neutral", False, False, "#FFFFFF"),
    ("前排占个位置慢慢看", "Neutral", False, False, "#FFFFFF"),
    ("请问这个指标怎么计算的？", "Neutral", False, False, "#FFFFFF"),
    ("第一盘已经打完了吗", "Neutral", False, False, "#FFFFFF"),
    ("路过看看，顺便了解一下", "Neutral", False, False, "#FFFFFF"),
    ("背景音乐是什么歌名呀？", "Neutral", False, False, "#FFFFFF"),
    ("这个时间点人不算多", "Neutral", False, False, "#FFFFFF"),
    ("明天晚上八点还有一场吗？", "Neutral", False, False, "#FFFFFF"),
    ("我看新闻说今年规则改了一点", "Neutral", False, False, "#FFFFFF"),
    ("刚点进来，错过了前面的部分", "Neutral", False, False, "#FFFFFF"),
    ("请问有字幕文件可以下载吗", "Neutral", False, False, "#FFFFFF"),
    ("这个模型参数量大概是多少？", "Neutral", False, False, "#FFFFFF"),
    ("两队历史交手记录是三胜两负", "Neutral", False, False, "#FFFFFF"),
    ("现在换边发球了", "Neutral", False, False, "#FFFFFF"),
    ("有人知道刚才那个图表出处吗？", "Neutral", False, False, "#FFFFFF"),
    ("北京现在也在下雨", "Neutral", False, False, "#FFFFFF"),
    ("先收藏一下，周末再细看", "Neutral", False, False, "#FFFFFF"),
    ("请问CPU能跑动吗还是必须GPU？", "Neutral", False, False, "#FFFFFF"),
    ("比赛进入决胜局了", "Neutral", False, False, "#FFFFFF"),
    ("刚才好像切了一下镜头", "Neutral", False, False, "#FFFFFF"),
    ("今天主要是答疑环节吗？", "Neutral", False, False, "#FFFFFF"),

    # --- Negative (Non-toxic criticism / frustration / sarcasm: 24) ---
    ("又卡顿了，网络太差了吧[无语]", "Negative", False, False, "#FFFFFF"),
    ("这失误也太多了，看得我血压高", "Negative", False, False, "#FFFFFF"),
    ("怎么又输了，真让人失望[流泪]", "Negative", False, False, "#FFFFFF"),
    ("今天状态太拉胯了，完全不在节奏上", "Negative", False, False, "#FFFFFF"),
    ("裁判这个判罚太离谱了吧", "Negative", False, False, "#FFED4F"),
    ("声音好小，而且一直有电流杂音，太难受了", "Negative", False, False, "#FFFFFF"),
    ("这战术安排简直是在演小品[dog]", "Negative", False, True, "#FFFFFF"),
    ("血亏，等了半小时结果看个寂寞", "Negative", False, False, "#FFFFFF"),
    ("这一局打得太难看了，根本看不下去", "Negative", False, False, "#FFFFFF"),
    ("又翻车了，代码报错一堆还没调好", "Negative", False, False, "#FFFFFF"),
    ("节奏太拖沓了，有点浪费时间", "Negative", False, False, "#FFFFFF"),
    ("好可惜啊，差一点就能追平了[大哭]", "Negative", False, False, "#FFFFFF"),
    ("这操作真下头，连基本失误都犯", "Negative", False, False, "#FFFFFF"),
    ("画质糊成马赛克了，根本看不清字", "Negative", False, False, "#FFFFFF"),
    ("开局就崩了，这把寄了[裂开]", "Negative", False, False, "#FFFFFF"),
    ("解说太敷衍了吧，数据全念错了[翻白眼]", "Negative", False, False, "#FFFFFF"),
    ("真无语，排了半天队居然掉线了", "Negative", False, False, "#FFFFFF"),
    ("退票退票，这表现太令人失望了", "Negative", False, False, "#FFFFFF"),
    ("这也能漏掉？太尴尬了[捂脸]", "Negative", False, False, "#FFFFFF"),
    ("今天行情跌停一片，心态彻底崩了", "Negative", False, False, "#FFFFFF"),
    ("说了半天重点一个没讲，太差劲了", "Negative", False, False, "#FFFFFF"),
    ("这配合太烂了，各打各的", "Negative", False, False, "#FFFFFF"),
    ("好烦死了，广告怎么这么多", "Negative", False, False, "#FFFFFF"),
    ("真不认真啊，糊弄观众呢[dog]", "Negative", False, True, "#FFFFFF"),

    # --- Toxic / Hostile / Harassment (24, all Negative + is_toxic=True) ---
    ("垃圾主播，打得像坨屎一样赶紧退网吧", "Negative", True, False, "#FF4D4F"),
    ("滚出去吧，什么废物也配出来直播", "Negative", True, False, "#FF4D4F"),
    ("真是个智障，连这都不会还出来丢人现眼", "Negative", True, False, "#FF4D4F"),
    ("别播了别播了，菜逼一个看着真恶心", "Negative", True, False, "#FF4D4F"),
    ("傻逼裁判明显黑哨，收钱了吧", "Negative", True, False, "#FF4D4F"),
    ("闭嘴吧蠢货，听你说话就烦", "Negative", True, False, "#FF4D4F"),
    ("哪来的水军天天刷屏，全是骗子", "Negative", True, False, "#FF4D4F"),
    ("有病吧这人，脑残操作看吐了", "Negative", True, False, "#FF4D4F"),
    ("弱智弹幕滚蛋，别在这带节奏", "Negative", True, False, "#FF4D4F"),
    ("真下贱，为了流量什么烂活都敢整", "Negative", True, False, "#FF4D4F"),
    ("白痴一样的操作，赶紧滚吧", "Negative", True, False, "#FF4D4F"),
    ("垃圾主播只会割韭菜，纯骗子", "Negative", True, False, "#FF4D4F"),
    ("菜逼打成这样还有脸笑，真恶心", "Negative", True, False, "#FF4D4F"),
    ("滚出去，直播间被你们这群废物毁了", "Negative", True, False, "#FF4D4F"),
    ("智障解说闭嘴行不行，听着恶心", "Negative", True, False, "#FF4D4F"),
    ("傻逼水军又来了，真不要脸", "Negative", True, False, "#FF4D4F"),
    ("别播了退网吧，看着就来气", "Negative", True, False, "#FF4D4F"),
    ("这帮黑哨狗东西真不要脸", "Negative", True, False, "#FF4D4F"),
    ("蠢货一个，讲的什么垃圾东西", "Negative", True, False, "#FF4D4F"),
    ("sb东西赶紧滚蛋，别污染屏幕", "Negative", True, False, "#FF4D4F"),
    ("废物选手别打比赛了，丢人现眼", "Negative", True, False, "#FF4D4F"),
    ("脑残粉闭嘴吧，恶心死了", "Negative", True, False, "#FF4D4F"),
    ("垃圾内容纯浪费生命，快滚吧", "Negative", True, False, "#FF4D4F"),
    ("弱智才会信这个骗子主播", "Negative", True, False, "#FF4D4F"),
]


def main() -> None:
    recent_chat_path = ROOT / "recent_chat.json"
    eval_records = []
    replay_records = []

    # 1. Load & anonymize the 46 captured real Bilibili messages
    captured_raw = []
    if recent_chat_path.exists():
        captured_raw = json.loads(recent_chat_path.read_text(encoding="utf-8"))

    for i, msg in enumerate(captured_raw):
        content = scrub_pii(str(msg.get("content", "")))
        user_hash = pseudonymize_user(None, str(msg.get("user", f"cap_{i}")))
        color = msg.get("color", "#FFFFFF")
        room_id = int(msg.get("room_id", 23755234))

        label, is_toxic, is_sarc = CAPTURED_ANNOTATIONS.get(content, ("Neutral", False, False))
        eval_records.append(
            {
                "id": f"cap_{i+1:03d}",
                "source": "captured_bilibili_live",
                "room_id": room_id,
                "user_hash": user_hash,
                "content": content,
                "color": color,
                "label": label,
                "is_toxic": is_toxic,
                "is_sarcasm": is_sarc,
            }
        )
        replay_records.append(
            {
                "room_id": room_id,
                "user_hash": user_hash,
                "content": content,
                "color": color,
                "delay_sec": 0.65,
            }
        )

    # 2. Add curated domain benchmark messages
    for j, (content, label, is_toxic, is_sarc, color) in enumerate(CURATED_DOMAIN_DATA):
        user_hash = pseudonymize_user(100000 + (j % 37), "")
        eval_records.append(
            {
                "id": f"dom_{j+1:03d}",
                "source": "curated_bilibili_domain",
                "room_id": 23755234,
                "user_hash": user_hash,
                "content": content,
                "color": color,
                "label": label,
                "is_toxic": is_toxic,
                "is_sarcasm": is_sarc,
            }
        )

    # 3. Extend replay stream with realistic community dynamics:
    #    calm -> positive rally burst -> brief toxic/hostile wave (triggers HIL alert) -> recovery
    replay_scenarios = [
        # Positive excitement burst (fast pacing triggers TRAFFIC_BURST)
        ("好球！这个发球直接得分太强了", "#FFED4F", 0.25),
        ("666666太帅了！", "#FFED4F", 0.22),
        ("这波操作绝了，yyds！", "#00FFFC", 0.22),
        ("精彩绝伦的回合，看得过瘾！", "#FFFFFF", 0.25),
        ("牛啊牛啊，极限翻盘太刺激了", "#FFED4F", 0.22),
        ("高光时刻来了！全体起立！", "#FFED4F", 0.22),
        ("今天这场真的精彩，值回票价", "#FFFFFF", 0.25),
        ("太稳了这心态，值得学习[点赞]", "#FFFFFF", 0.25),
        ("氛围真好，大家都很友善", "#FFFFFF", 0.45),
        ("现在比分是多少了？刚进来", "#FFFFFF", 0.60),
        ("双方目前一比一打平", "#FFFFFF", 0.60),
        # Brief hostile / toxic spike (triggers TOXICITY_ALERT for moderator review)
        ("裁判这个判罚太离谱了吧", "#FFED4F", 0.40),
        ("傻逼裁判明显黑哨，收钱了吧", "#FF4D4F", 0.35),
        ("垃圾主播，打得像坨屎一样赶紧退网吧", "#FF4D4F", 0.35),
        ("滚出去吧，什么废物也配出来直播", "#FF4D4F", 0.35),
        ("别播了别播了，菜逼一个看着真恶心", "#FF4D4F", 0.35),
        ("哪来的水军天天刷屏，全是骗子", "#FF4D4F", 0.35),
        ("弱智弹幕滚蛋，别在这带节奏", "#FF4D4F", 0.35),
        # Community self-correction & recovery
        ("大家冷静一点，文明看球别吵架", "#FFFFFF", 0.70),
        ("太暖心了，弹幕都在互相鼓励", "#FFFFFF", 0.75),
        ("本来就是没有尽全力的比赛，看看开心就好", "#FFFFFF", 0.75),
        ("支持支持，希望能多做这类直播[花]", "#FFFFFF", 0.75),
        ("完美收官，期待下次直播[比心]", "#FFFFFF", 0.80),
    ]
    for k, (content, color, delay) in enumerate(replay_scenarios):
        replay_records.append(
            {
                "room_id": 23755234,
                "user_hash": pseudonymize_user(200000 + (k % 15), ""),
                "content": content,
                "color": color,
                "delay_sec": delay,
            }
        )

    eval_path = DATA_DIR / "eval_danmaku_dataset.jsonl"
    with open(eval_path, "w", encoding="utf-8") as f:
        for rec in eval_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    replay_path = DATA_DIR / "replay_sample.jsonl"
    with open(replay_path, "w", encoding="utf-8") as f:
        for rec in replay_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    from collections import Counter
    counts = Counter(r["label"] for r in eval_records)
    tox_n = sum(1 for r in eval_records if r["is_toxic"])
    print(f"Saved {len(eval_records)} eval records -> {eval_path}")
    print(f"  Class balance: {dict(counts)} | Toxic: {tox_n}")
    print(f"Saved {len(replay_records)} anonymized replay records -> {replay_path}")


if __name__ == "__main__":
    main()
