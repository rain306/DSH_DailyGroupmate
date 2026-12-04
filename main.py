"""今日群友：按群友头像生成今日外貌，复用 openai_image 的生图工具。"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
from pathlib import Path
from datetime import datetime

import aiohttp

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import At, Image
from astrbot.core.message.message_event_result import MessageChain
from astrbot.api.star import Context, Star, register
from astrbot.core.star.star_tools import StarTools

CONFIG_PATH = "/AstrBot/data/config/openai_image_config.json"
PLUGIN_DIR = Path(__file__).resolve().parent
PLUGIN_POOLS = str(PLUGIN_DIR / "data" / "appearance_pools.json")
PLUGIN_VECTORS = str(PLUGIN_DIR / "data" / "appearance_vectors.json")
APPEARANCE_PATH = PLUGIN_POOLS
APPEARANCE_VECTORS_PATH = PLUGIN_VECTORS
SESSION_PATH = "/AstrBot/data/plugin_data/openai_image_session.json"
BACKEND_PATH = "/AstrBot/data/plugin_data/draw_backend.json"
RARITY_WEIGHT = {"N": 1.0, "R": 0.55, "SR": 0.22, "SSR": 0.06, "UR": 0.015}
EMB_CACHE = {}


def _load_json(path):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return {}


def _key(event):
    platform = event.get_platform_name()
    gid = event.get_group_id()
    if gid:
        return f"{platform}:group:{gid}"
    return f"{platform}:private:{event.get_sender_id()}"


def _cfg():
    return _load_json(CONFIG_PATH)


FIXED_HOLIDAYS = {
    (1, 1): ("元旦", ["新年", "节日", "冬天"]),
    (2, 14): ("情人节", ["节日", "约会", "浪漫"]),
    (5, 1): ("劳动节", ["节日", "假期", "户外"]),
    (6, 1): ("儿童节", ["节日", "可爱", "夏天"]),
    (10, 1): ("国庆", ["节日", "假期", "户外"]),
    (10, 31): ("万圣节", ["节日", "夜晚", "幻想"]),
    (11, 11): ("双十一", ["购物", "城市", "冬天"]),
    (12, 24): ("平安夜", ["圣诞", "节日", "冬天", "夜晚"]),
    (12, 25): ("圣诞节", ["圣诞", "节日", "冬天", "温暖"]),
    (12, 31): ("跨年夜", ["新年", "节日", "夜晚"]),
}
LUNAR_HOLIDAYS = {
    (1, 1): ("春节", ["春节", "新年", "节日", "冬天", "温暖"]),
    (5, 5): ("端午", ["节日", "夏天", "传统"]),
    (7, 7): ("七夕", ["节日", "约会", "浪漫", "夏天"]),
    (8, 15): ("中秋", ["节日", "秋天", "团圆"]),
}
SEASONAL_EXCLUSIONS = {
    "冬": ("短裤", "吊带", "背心", "凉鞋", "短袖"),
    "夏": ("羽绒", "毛衣", "高领", "围巾", "长靴", "大衣"),
}


def _today_context(now):
    tags = set()
    weekday = now.weekday()
    if weekday < 5:
        tags |= {"工作日", "上班", "通勤", "城市", "正式", "学生"}
        label = "工作日"
    else:
        tags |= {"周末", "宅家", "休闲", "户外", "懒散"}
        label = "周末"
    month = now.month
    season = "春" if month in (3, 4, 5) else "夏" if month in (6, 7, 8) else "秋" if month in (9, 10) else "冬"
    tags.add(season)
    holiday = ""
    htags = []
    fixed = FIXED_HOLIDAYS.get((month, now.day))
    if fixed:
        holiday, htags = fixed
    else:
        try:
            from lunardate import LunarDate
            l = LunarDate.from_solar_date(now.year, month, now.day)
            lunar = LUNAR_HOLIDAYS.get((l.month, l.day))
            if lunar:
                holiday, htags = lunar
        except Exception:
            pass
    if holiday:
        tags |= set(htags)
        label = holiday + "，" + label
    return label, season, tags, bool(holiday)



def _astrbot_defaults():
    """Read AstrBot's default provider and return key/base/model/proxy."""
    try:
        d = json.load(open("/AstrBot/data/cmd_config.json", encoding="utf-8-sig"))
        default_id = str(((d.get("agent_runner") or {}).get("config") or {}).get("model", {}).get("provider_id") or "")
        source_id = default_id.split("/", 1)[0] if "/" in default_id else default_id
        model = ""
        for p in d.get("provider") or []:
            if isinstance(p, dict) and p.get("id") == default_id:
                model = str(p.get("model") or "")
                break
        for src in d.get("provider_sources") or []:
            if isinstance(src, dict) and src.get("id") == source_id:
                keys = src.get("key") or []
                return {
                    "api_key": str(keys[0]) if keys else "",
                    "base_url": str(src.get("api_base") or ""),
                    "model": model,
                    "proxy": str(src.get("proxy") or ""),
                }
    except Exception:
        pass
    return {}

def _embedding_key():
    try:
        d = json.load(open("/AstrBot/data/cmd_config.json", encoding="utf-8-sig"))
        for p in d.get("provider") or []:
            if isinstance(p, dict) and p.get("id") == "dashscope_embedding":
                return str(p.get("embedding_api_key") or "")
    except Exception:
        pass
    return ""


async def _embed_text(text, cfg=None):
    cfg = cfg or {}
    defaults = _astrbot_defaults()
    key = str(cfg.get("api_key") or _embedding_key() or defaults.get("api_key") or "")
    if not key:
        return None
    if text in EMB_CACHE:
        return EMB_CACHE[text]
    model = str(cfg.get("model") or "qwen3.7-text-embedding-flash")
    endpoint = str(cfg.get("endpoint") or "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding")
    dimension = int(cfg.get("dimension") or 1024)
    timeout = int(cfg.get("timeout") or 8)
    try:
        payload = json.dumps({"model": model, "input": {"texts": [text]},
                              "parameters": {"dimension": dimension}}).encode()
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as s:
            async with s.post(endpoint, data=payload,
                              headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}) as r:
                d = await r.json(content_type=None)
        vec = (d.get("output") or {}).get("embeddings", [{}])[0].get("embedding")
        if vec:
            if len(EMB_CACHE) > 64:
                EMB_CACHE.clear()
            EMB_CACHE[text] = vec
        return vec
    except Exception:
        return None


def _cos(a, b):
    if not a or not b:
        return 0.0
    s = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return s / (na * nb + 1e-9)


def _load_appearance_vectors(path=APPEARANCE_VECTORS_PATH):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return {}


def _weighted_pick(items, ctx_tags, rng, holiday, season="", pool_vectors=None, ctx_vec=None, affinity=None, anti=None, prefer=None, avoid=None, species_vec=None, logic=None, cat_weight=1.0):
    logic = logic or {}
    exclusions = SEASONAL_EXCLUSIONS.get(season, ()) if logic.get("season_filter", True) else ()
    if exclusions:
        items = [
            it for it in items
            if not any(word in str(it.get("text") or "") for word in exclusions)
        ] or items
    mode = str(logic.get("mode") or "balanced")
    mode = {"均衡": "balanced", "标签优先": "tag_first", "稀有度优先": "rarity_first", "纯随机": "random"}.get(mode, mode)
    tag_boost = float(logic.get("tag_boost", 0.9) or 0.9)
    semantic_weight = float(logic.get("semantic_weight", 0.8) or 0.8)
    holiday_boost = float(logic.get("holiday_boost", 2.2) or 2.2)
    rarity_w = logic.get("rarity_weights") or RARITY_WEIGHT
    if not isinstance(rarity_w, dict):
        rarity_w = RARITY_WEIGHT
    scores = []
    for it in items:
        tags = set(it.get("tags") or [])
        score = float(it.get("w") or 1)
        score *= float(rarity_w.get(str(it.get("rarity") or "N").upper(), 1.0)) * float(cat_weight)
        score *= 1 + tag_boost * len(tags & ctx_tags)
        if affinity:
            score *= 1 + 0.55 * len(tags & set(affinity))
        if anti and (tags & set(anti)):
            score *= 0.35
        if holiday and ("节日" in tags or "圣诞" in tags or "春节" in tags or "新年" in tags or "中秋" in tags or "万圣节" in tags):
            score *= holiday_boost
        text = str(it.get("text") or "")
        if any(word in text for word in exclusions):
            score *= 0.12
        if species_vec and pool_vectors:
            vec = pool_vectors.get(text)
            if vec:
                score *= 1 + semantic_weight * max(0.0, _cos(species_vec, vec))
        if pool_vectors and ctx_vec:
            vec = pool_vectors.get(text)
            if vec:
                score *= 1 + semantic_weight * max(0.0, _cos(ctx_vec, vec))
        if mode == "random":
            score = 1.0 + 0.01 * len(tags)
        elif mode == "rarity_first":
            score = float(rarity_w.get(str(it.get("rarity") or "N").upper(), 1.0)) * float(cat_weight)
        scores.append(max(0.01, score))
    return rng.choices(items, weights=scores, k=1)[0]["text"]


async def build_appearance_prompt(qq, extra="", reroll=0, pools_path=PLUGIN_POOLS, vectors_path=PLUGIN_VECTORS, use_vectors=True, embedding_cfg=None, prompt_header="", prompt_tail="", custom_pools=None, logic=None, cat_weights=None):
    pools = json.load(open(pools_path, encoding="utf-8"))
    if isinstance(custom_pools, dict):
        for _k, _v in custom_pools.items():
            if isinstance(_v, list):
                pools.setdefault(_k, []).extend(_v)
    logic = logic or {}
    cat_weights = cat_weights or {}
    now = datetime.now()
    label, season, ctx, holiday = _today_context(now)
    seed = int(hashlib.sha256(f"{qq}:{now.strftime('%Y-%m-%d')}:{reroll}".encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    all_vecs = _load_appearance_vectors(vectors_path) if use_vectors else {}
    ctx_vec = await _embed_text(label + "，" + "，".join(sorted(ctx)), embedding_cfg) if use_vectors else None
    def pick(key, species_vec=None, wardrobe_items=()):
        weight = cat_weights.get(key)
        weight = 1.0 if weight in (None, "") else float(weight)
        if weight <= 0:
            return ""
        exclusions = SEASONAL_EXCLUSIONS.get(season, ()) if logic.get("season_filter", True) else ()
        suitable_wardrobe = [
            item for item in wardrobe_items
            if not any(word in item for word in exclusions)
        ]
        if suitable_wardrobe and rng.random() < 0.85:
            return rng.choice(suitable_wardrobe)
        pv = {x["text"]: x["vector"] for x in (all_vecs.get(key) or []) if x.get("vector")}
        return _weighted_pick(
            pools[key], ctx, rng, holiday, season, pv, ctx_vec,
            species_vec=species_vec, logic=logic, cat_weight=weight,
        )
    lineage = pick("species")
    species_item = next((x for x in pools.get("species") or [] if x.get("text") == lineage), {})
    species = lineage
    species_desc = str(species_item.get("desc") or "")
    species_rarity = str(species_item.get("rarity") or "N")
    variants = species_item.get("variants") or []
    if variants:
        variant = _weighted_pick(variants, set(), rng, holiday, season, logic=logic)
        v_item = next((x for x in variants if x.get("text") == variant), {})
        if variant and variant != lineage:
            species = lineage + "·" + variant
            species_desc = (species_desc + "；" + str(v_item.get("desc") or "")).strip("；")
            species_rarity = str(v_item.get("rarity") or species_rarity)
    no_hair = bool(v_item.get("hairless")) if variants else False
    no_eyes = bool(v_item.get("no_eyes")) if variants else False
    species_vec = await _embed_text(species_desc, embedding_cfg) if use_vectors and species_desc else None
    wardrobe = species_item.get("wardrobe") or {}

    def choose(key):
        return pick(key, species_vec, wardrobe.get(key) or ())

    appearance_groups = (
        (
            ("hair_style", "发型", "" if no_hair else pick("hair_style", species_vec)),
            ("hair_color", "发色", "" if no_hair else pick("hair_color", species_vec)),
        ),
        (("eye_color", "瞳色", "" if no_eyes else pick("eye_color", species_vec)),),
        (
            ("top", "上衣", choose("top")),
            ("bottom", "下装", choose("bottom")),
            ("outerwear", "外套", choose("outerwear")),
            ("footwear", "鞋袜", choose("footwear")),
        ),
        (
            ("accessory", "配饰", choose("accessory")),
            ("expression", "表情", pick("expression", species_vec)),
            ("pose", "动作", pick("pose", species_vec)),
            ("scene", "场景", choose("scene")),
        ),
        (("style", "画风", choose("style")),),
    )
    parts = [
        prompt_header or "保持头像人物的面部特征和辨识度，可以换发型和服装，但不要改变长相。",
        "今日设定：" + label + "。",
    ]

    def marked(key, text):
        item = next((item for item in pools.get(key, []) if item.get("text") == text), {})
        rarity = str(item.get("rarity") or "N")
        return text if rarity == "N" else f"{text}（{rarity}）"

    summary = ["今日设定：" + label]
    if species:
        parts.append(f"物种：{species}（{species_desc}）。" if species_desc else f"物种：{species}。")
        summary.append(f"物种：{species}（{species_rarity}）" + (f"｜{species_desc}" if species_desc else ""))
    for group in appearance_groups:
        fields = [(key, title, value) for key, title, value in group if value]
        if fields:
            parts.append("；".join(f"{title}：{value}" for _, title, value in fields) + "。")
            summary.append("；".join(f"{title}：{marked(key, value)}" for key, title, value in fields))
    parts.append("方形头像构图，二次元插画，完整的环境背景，不要纯白或透明背景，不要留白。")
    if prompt_tail:
        parts.append(prompt_tail)
    if extra:
        parts.append("额外要求：" + extra)
    return "".join(parts), "\n".join(summary)




@register("today", "local", "今日群友", "1.2.3")
class MoyuToday(Star):
    def __init__(self, context: Context, config=None):
        super().__init__(context, config)
        self.config = dict(config or {})
        self._last_tmp = None
        try:
            self.data_dir = Path(StarTools.get_data_dir())
        except Exception:
            self.data_dir = Path("/AstrBot/data/plugin_data/astrbot_plugin_today")
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def _session(self, event):
        return _load_json(SESSION_PATH).get(_key(event)) or {}

    async def _generate(self, event, prompt):
        tool = self.context.get_llm_tool_manager().get_func("generate_image_openai")
        if tool and getattr(tool, "handler", None) and not self.config.get("standalone", False):
            core = getattr(tool.handler, "__self__", None)
            try:
                result = await tool.handler(event, prompt, background="opaque")
                if core is not None:
                    self._last_tmp = core._last_images.pop(_key(event), None)
                return result
            except Exception as exc:
                logger.warning("[today] core tool failed: %s", exc)
        return await self._generate_direct(event, prompt)

    async def _generate_direct(self, event, prompt):
        cfg = _cfg()
        img = self.config.get("image_api") or {}
        out = self.config.get("image_output") or {}
        defaults = _astrbot_defaults()
        key = str(img.get("api_key") or self.config.get("api_key") or defaults.get("api_key") or cfg.get("api_key") or "")
        if not key:
            return "\u672a\u914d\u7f6e API Key\uff0c\u4e14\u751f\u56fe\u6838\u5fc3\u63d2\u4ef6\u4e0d\u53ef\u7528\u3002"
        base = str(img.get("base_url") or self.config.get("api_base") or defaults.get("base_url") or cfg.get("base_url") or "https://api.openai.com/v1").rstrip("/")
        proxy = img.get("proxy") or self.config.get("proxy") or defaults.get("proxy") or cfg.get("proxy") or None
        model = str(img.get("model") or self.config.get("model") or defaults.get("model") or cfg.get("model") or "gpt-image-2.6-flare")
        size = str(out.get("size") or img.get("size") or self.config.get("size") or cfg.get("default_size") or "1024x1024")
        quality = str(out.get("quality") or img.get("quality") or self.config.get("quality") or cfg.get("default_quality") or "medium")
        bg = str(out.get("background") or img.get("background") or self.config.get("background") or "opaque")
        timeout = int(img.get("timeout") or self.config.get("timeout") or cfg.get("timeout") or 300)
        avatar = getattr(self, "_avatar_url", "") or f"https://q1.qlogo.cn/g?b=qq&nk={event.get_sender_id()}&s=640"
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
                async with session.get(avatar, proxy=proxy) as r:
                    raw = await r.read()
                    if r.status != 200 or not raw:
                        return "\u5934\u50cf\u4e0b\u8f7d\u5931\u8d25\u3002"
                form = aiohttp.FormData()
                form.add_field("model", model)
                form.add_field("prompt", prompt)
                form.add_field("size", size)
                form.add_field("quality", quality)
                form.add_field("n", "1")
                form.add_field("background", bg)
                form.add_field("image[]", raw, filename="avatar.png", content_type="image/png")
                async with session.post(base + "/images/edits", data=form,
                                        headers={"Authorization": "Bearer " + key}, proxy=proxy) as resp:
                    data = await resp.json(content_type=None)
                    if resp.status != 200:
                        err = (data or {}).get("error") or {}
                        return "\u751f\u56fe\u5931\u8d25\uff1aHTTP %s %s" % (resp.status, str(err.get("message") or data)[:160])
                    items = (data or {}).get("data") or []
                    b64 = (items[0] or {}).get("b64_json") if items else None
                    if not b64:
                        return "\u751f\u56fe\u6ca1\u6709\u8fd4\u56de\u56fe\u7247\u6570\u636e\u3002"
                    raw = base64.b64decode(b64)
                    tmp = tempfile.NamedTemporaryFile(prefix="today_", suffix=".png", delete=False)
                    tmp.write(raw)
                    tmp.close()
                    self._last_tmp = tmp.name
                    await event.send(MessageChain([Image.fromFileSystem(tmp.name)]))
                    return "\u56fe\u7247\u5df2\u53d1\u9001"
        except Exception as exc:
            logger.warning("[today] direct generation failed: %s", exc)
            return "\u751f\u56fe\u8bf7\u6c42\u5931\u8d25\u3002"

    @filter.command("今日群友")
    async def group_avatar_img2img(self, event: AstrMessageEvent, text: str = ""):
        """@群友并用当前默认生图设置，把该群友头像做成图生图。用法：/今日群友 @某人 [额外描述]"""
        if not self.config.get("enable", True):
            yield event.plain_result("今日群友功能已关闭。")
            return
        backend = _load_json(BACKEND_PATH).get(_key(event)) or "gpt"
        if backend not in ("gpt", "openai"):
            yield event.plain_result("当前会话画图接口不是 GPT，先发 /画图接口 gpt 再用。")
            return

        qq = ""
        for comp in event.get_messages():
            if isinstance(comp, At):
                qq = str(getattr(comp, "qq", "") or "")
                if qq:
                    break
        if not qq:
            import re as _re
            m = _re.search(r"\b(\d{5,12})\b", text or "")
            if m:
                qq = m.group(1)
        if not qq and "@" in (text or ""):
            try:
                import re as _re
                name = _re.search(r"@([^\s(]+)", text).group(1)
                bot = getattr(event, "bot", None)
                gid = event.get_group_id()
                if bot is not None and gid:
                    resp = await bot.call_action("get_group_member_list", group_id=int(gid))
                    rows = resp.get("data") if isinstance(resp, dict) else resp
                    for row in rows or []:
                        if not isinstance(row, dict):
                            continue
                        if name in (str(row.get("card") or ""), str(row.get("nickname") or "")):
                            qq = str(row.get("user_id") or "")
                            break
            except Exception:
                pass
        if not qq:
            yield event.plain_result("要@一个群友，或者带上 QQ 号。用法：/群友头像 @某人 [额外描述]")
            return

        cache_dir = str(self.config.get("cache_dir") or (self.data_dir / "avatar_cache"))
        os.makedirs(cache_dir, exist_ok=True)
        gid = str(event.get_group_id() or "private")
        day = datetime.now().strftime("%Y-%m-%d")
        cache_img = os.path.join(cache_dir, f"{gid}_{qq}_{day}.png")
        cache_meta = os.path.join(cache_dir, f"{gid}_{qq}_{day}.json")
        reroll = bool(getattr(event, "_appearance_reroll", 0))
        if self.config.get("cache_enable", True) and not reroll and os.path.exists(cache_img) and os.path.exists(cache_meta):
            try:
                meta = json.load(open(cache_meta, encoding="utf-8"))
                await event.send(MessageChain([Image.fromFileSystem(cache_img)]))
                yield event.plain_result(meta.get("caption") or "")
                return
            except Exception:
                pass

        import re as _re2
        extra = (text or "").strip()
        extra = _re2.sub(r"^/?今日群友|^/?群友头像", "", extra).strip()
        extra = extra.replace("重抽", "").strip(" ，,。")
        extra = _re2.sub(r"@[^\s]+", "", extra)
        extra = _re2.sub(r"\(\d{5,12}\)", "", extra)
        extra = _re2.sub(r"\b\d{5,12}\b", "", extra)
        extra = extra.replace("()", "").strip(" ，,。")
        summary = ""
        pools_cfg = self.config.get("pools") or {}
        logic_cfg = self.config.get("logic") or {}
        emb_cfg = self.config.get("embedding_api") or {}
        custom = {}
        custom_cfg = pools_cfg.get("custom") or {}
        if isinstance(custom_cfg, dict):
            for _k, _rows in custom_cfg.items():
                if not isinstance(_rows, list):
                    continue
                _parsed = []
                for _line in _rows:
                    _parts = [x.strip() for x in str(_line).split("|")]
                    _text = _parts[0] if _parts else ""
                    if not _text:
                        continue
                    _tags = [x for x in (_parts[1].split(",") if len(_parts) > 1 else []) if x]
                    _rarity = (_parts[2].upper() if len(_parts) > 2 and _parts[2] else "N")
                    _parsed.append({"text": _text, "tags": _tags, "rarity": _rarity})
                if _parsed:
                    custom[_k] = _parsed
        try:
            prompt, summary = await build_appearance_prompt(
                qq, extra, getattr(event, "_appearance_reroll", 0),
                pools_cfg.get("pools_path") or PLUGIN_POOLS,
                pools_cfg.get("vectors_path") or PLUGIN_VECTORS,
                bool(pools_cfg.get("use_vectors", True)),
                emb_cfg, str(logic_cfg.get("prompt_header") or ""),
                str(logic_cfg.get("prompt_tail") or ""), custom,
                logic_cfg, pools_cfg.get("category_weights") or {},
            )
        except Exception as exc:
            logger.warning("[openai_image] 外貌池抽样失败: %s", exc)
            prompt = "保持头像人物的面部特征和辨识度，画成精致的二次元头像，方形构图。"
            if extra:
                prompt += "；额外要求：" + extra

        avatar = f"https://q1.qlogo.cn/g?b=qq&nk={qq}&s=640"
        comp = Image(file=avatar)
        chain = getattr(getattr(event, "message_obj", None), "message", None)
        if chain is None:
            yield event.plain_result("读不到当前消息结构，暂时画不了。")
            return
        chain.append(comp)
        event._skip_prompt_merge = True
        try:
            self._avatar_url = avatar
            result = await self._generate(event, prompt)
        finally:
            try:
                delattr(event, "_skip_prompt_merge")
            except Exception:
                pass
            try:
                chain.remove(comp)
            except Exception:
                pass
        if str(result).startswith("图片已发送"):
            cfg = dict(_cfg())
            cfg.update({k: v for k, v in self.config.items() if v not in (None, "")})
            sess = {}
            model = sess.get("model") or cfg.get("model") or "gpt-image-2.6-flare"
            size = sess.get("size") or cfg.get("default_size") or "1024x1024"
            quality = sess.get("quality") or cfg.get("default_quality") or "medium"
            fmt = sess.get("output_format") or "png"
            head = f"{model}｜{size}｜{quality}｜{fmt}"
            caption = head + ("\n" + summary if summary else "")
            try:
                os.makedirs(cache_dir, exist_ok=True)
                tmp = self._last_tmp
                if tmp and os.path.exists(tmp):
                    shutil.copyfile(tmp, cache_img)
                    json.dump({"caption": caption, "summary": summary, "prompt": prompt,
                               "ts": datetime.now().isoformat()},
                              open(cache_meta, "w", encoding="utf-8"), ensure_ascii=False)
            except Exception as exc:
                logger.warning("[openai_image] 缓存头像失败: %s", exc)
            yield event.plain_result(caption)
        else:
            yield event.plain_result(result)

    @filter.command("重抽今日群友")
    async def reroll_avatar(self, event: AstrMessageEvent, text: str = ""):
        """重抽一次今日外貌。用法：/重抽今日群友 @某人"""
        if not self.config.get("enable_reroll", True):
            yield event.plain_result("当前未开启重抽。发送 /今日群友 可查看今天的图片。")
            return
        event._appearance_reroll = random.randrange(1, 10 ** 9)
        try:
            async for r in self.group_avatar_img2img(event, text):
                yield r
        finally:
            try:
                delattr(event, "_appearance_reroll")
            except Exception:
                pass

    @filter.command("群友头像")
    async def group_avatar_alias(self, event: AstrMessageEvent, text: str = ""):
        """旧命令别名。"""
        async for r in self.group_avatar_img2img(event, text):
            yield r

