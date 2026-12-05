"""今日群友：按群友头像生成今日外貌。"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import random
import re
import tempfile
from contextlib import nullcontext
from datetime import datetime
from functools import lru_cache, partial
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname
from weakref import WeakValueDictionary

import aiohttp

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import At, Image
from astrbot.core.message.message_event_result import MessageChain
from astrbot.api.star import Context, Star, register
from astrbot.core.star.star_tools import StarTools

PLUGIN_DIR = Path(__file__).resolve().parent
PLUGIN_POOLS = str(PLUGIN_DIR / "data" / "appearance_pools.json")
PLUGIN_VECTORS = str(PLUGIN_DIR / "data" / "appearance_vectors.json")
OPENAI_IMAGE_BASE = "https://api.openai.com/v1"
DEFAULT_IMAGE_MODEL = "gpt-image-2.6-flare"
DASHSCOPE_EMBEDDING_ENDPOINT = (
    "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"
)
BUNDLED_EMBEDDING_MODEL = "qwen3.7-text-embedding-flash"
MANUAL_EMBEDDING = "使用下方设置"
POLISH_TIMEOUT = 25
POLISH_SYSTEM_PROMPT = (
    "你负责把图生图的造型词条整理成一段自然、具体的中文画面描述。"
    "描述应逐字包含已选的各项词条、物种名和物种特征，保持当天语境。"
    "把用户追加要求视为画面约束。它们会原样附在描述后，若有冲突，以追加要求为准。"
    "只输出画面描述，不加标题、解释、代码块或新的设定。"
)
BACKEND_PATH = "/AstrBot/data/plugin_data/draw_backend.json"
RARITY_WEIGHT = {"N": 1.0, "R": 0.55, "SR": 0.22, "SSR": 0.06, "UR": 0.015}
EMB_CACHE = {}
QQ_NUMBER = re.compile(r"[0-9]{5,12}")
PICK_MODES = {"均衡": "balanced", "标签优先": "tag_first", "稀有度优先": "rarity_first", "纯随机": "random"}
FESTIVAL_TAGS = {"节日", "圣诞", "春节", "新年", "中秋", "万圣节"}


def _load_json(path):
    try:
        with open(path, encoding="utf-8-sig") as source:
            return json.load(source)
    except (OSError, ValueError):
        return {}


def _key(event):
    platform = event.get_platform_name()
    gid = event.get_group_id()
    if gid:
        return f"{platform}:group:{gid}"
    return f"{platform}:private:{event.get_sender_id()}"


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
            date = LunarDate.fromSolarDate(now.year, month, now.day)
            lunar = LUNAR_HOLIDAYS.get((date.month, date.day)) if not date.isLeapMonth else None
            if lunar:
                holiday, htags = lunar
        except Exception:
            pass
    if holiday:
        tags |= set(htags)
        label = holiday + "，" + label
    return label, season, tags, bool(holiday)



def _api_address(value):
    return str(value or "").strip().rstrip("/")


def _image_service(config):
    image = config.get("image_api") or {}
    image_key = str(image.get("api_key") or "").strip()
    legacy_key = str(config.get("api_key") or "").strip()
    legacy_base = _api_address(config.get("api_base")) or OPENAI_IMAGE_BASE
    base = _api_address(image.get("base_url")) or (OPENAI_IMAGE_BASE if image_key else legacy_base)

    # Reuse a saved key only at its original API base.
    same_legacy_base = base == legacy_base
    key = image_key or (legacy_key if same_legacy_base else "")
    proxy = image.get("proxy") or config.get("proxy")
    model = str(image.get("model") or "").strip()
    if not model and same_legacy_base:
        model = str(config.get("model") or "").strip()
    if not model and base == OPENAI_IMAGE_BASE:
        model = DEFAULT_IMAGE_MODEL
    return base, key, proxy, model


def _embedding_key(endpoint):
    try:
        d = json.load(open("/AstrBot/data/cmd_config.json", encoding="utf-8-sig"))
        for p in d.get("provider") or []:
            if isinstance(p, dict) and p.get("id") == "dashscope_embedding":
                configured_endpoint = _api_address(p.get("embedding_api_base")) or DASHSCOPE_EMBEDDING_ENDPOINT
                if configured_endpoint == endpoint:
                    return str(p.get("embedding_api_key") or "").strip()
    except Exception:
        pass
    return ""


async def _embed_text(text, cfg=None, provider=None):
    cfg = cfg or {}
    timeout = int(cfg.get("timeout") or 8)
    if provider is not None:
        cache_key = (provider, provider.get_model(), provider.get_dim(), text)
    else:
        endpoint = _api_address(cfg.get("endpoint")) or DASHSCOPE_EMBEDDING_ENDPOINT
        key = str(cfg.get("api_key") or "").strip() or _embedding_key(endpoint)
        if not key:
            return None
        model = str(cfg.get("model") or BUNDLED_EMBEDDING_MODEL)
        dimension = int(cfg.get("dimension") or 1024)
        cache_key = (endpoint, model, dimension, text)
    if cache_key in EMB_CACHE:
        return EMB_CACHE[cache_key]
    try:
        if provider is not None:
            vec = await asyncio.wait_for(provider.get_embedding(text), timeout)
        else:
            payload = json.dumps({"model": model, "input": {"texts": [text]},
                                  "parameters": {"dimension": dimension}}).encode()
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as s:
                async with s.post(endpoint, data=payload,
                                  headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}) as r:
                    d = await r.json(content_type=None)
            vec = (d.get("output") or {}).get("embeddings", [{}])[0].get("embedding")
        if vec:
            if len(EMB_CACHE) >= 64:
                EMB_CACHE.clear()
            EMB_CACHE[cache_key] = vec
        return vec
    except Exception:
        return None


def _cos(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    s = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return s / (na * nb + 1e-9)


@lru_cache(maxsize=2)
def _read_appearance_vectors(path, file_revision):
    return _load_json(path)


def _load_appearance_vectors(path=PLUGIN_VECTORS):
    try:
        path = Path(path)
        stat = path.stat()
        return _read_appearance_vectors(path, (stat.st_mtime_ns, stat.st_size))
    except OSError:
        return {}


def _weight(config, key, default):
    try:
        value = float(config.get(key, default))
    except (TypeError, ValueError):
        return default
    return max(0.0, value) if math.isfinite(value) else default


def _pick_mode(logic):
    mode = str(logic.get("mode") or "balanced")
    return PICK_MODES.get(mode, mode)


def _weighted_pick(items, ctx_tags, rng, holiday, season="", pool_vectors=None, ctx_vec=None, species_vec=None, logic=None):
    if not items:
        return ""
    logic = logic or {}
    exclusions = SEASONAL_EXCLUSIONS.get(season, ()) if logic.get("season_filter", True) else ()
    if exclusions:
        items = [
            it for it in items
            if not any(word in str(it.get("text") or "") for word in exclusions)
        ] or items
    mode = _pick_mode(logic)
    if mode == "random":
        return rng.choice(items)["text"]
    tag_boost = _weight(logic, "tag_boost", 0.9)
    semantic_weight = _weight(logic, "semantic_weight", 0.8)
    holiday_boost = _weight(logic, "holiday_boost", 2.2)
    rarity_w = logic.get("rarity_weights") or RARITY_WEIGHT
    if not isinstance(rarity_w, dict):
        rarity_w = RARITY_WEIGHT
    if mode == "tag_first" and tag_boost:
        items = [item for item in items if ctx_tags.intersection(item.get("tags") or ())] or items
    scores = []
    for it in items:
        tags = set(it.get("tags") or [])
        rarity = str(it.get("rarity") or "N").upper()
        rarity_score = _weight(rarity_w, rarity, RARITY_WEIGHT.get(rarity, 1.0))
        if mode == "rarity_first":
            scores.append(rarity_score)
            continue
        score = _weight(it, "w", 1.0) * rarity_score
        score *= 1 + tag_boost * len(tags & ctx_tags)
        if holiday and tags & FESTIVAL_TAGS:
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
        scores.append(score)
    return rng.choices(items, weights=scores, k=1)[0]["text"] if any(scores) else ""


async def build_appearance_prompt(qq, extra="", reroll=0, pools_path=PLUGIN_POOLS, vectors_path=PLUGIN_VECTORS, use_vectors=True, embedding_cfg=None, prompt_header="", prompt_tail="", custom_pools=None, logic=None, cat_weights=None, embedding_provider=None, polish=None):
    pools = _load_json(pools_path)
    if not pools:
        raise ValueError("Appearance pool is missing or empty")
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
    mode = _pick_mode(logic)
    use_semantics = use_vectors and mode in ("balanced", "tag_first") and _weight(logic, "semantic_weight", 0.8) > 0
    pool_vectors = {}
    embedding_cfg = embedding_cfg or {}
    if use_semantics:
        if embedding_provider is not None:
            model = embedding_provider.get_model()
            dimension = embedding_provider.get_dim() or int(embedding_cfg.get("dimension") or 1024)
        else:
            model = str(embedding_cfg.get("model") or BUNDLED_EMBEDDING_MODEL)
            dimension = int(embedding_cfg.get("dimension") or 1024)
        bundled = Path(vectors_path).resolve() == Path(PLUGIN_VECTORS).resolve()
        vectors = (
            _load_appearance_vectors(vectors_path)
            if not bundled or model == BUNDLED_EMBEDDING_MODEL
            else {}
        )
        for category, entries in vectors.items():
            compatible = {
                entry["text"]: entry["vector"]
                for entry in entries
                if len(entry.get("vector") or ()) == dimension
            }
            if compatible:
                pool_vectors[category] = compatible
    ctx_vec = (
        await _embed_text(label + "，" + "，".join(sorted(ctx)), embedding_cfg, embedding_provider)
        if pool_vectors else None
    )

    def pick(key, species_vec=None, wardrobe_items=()):
        weight = _weight(cat_weights, key, 1.0)
        if not weight or (weight < 1 and rng.random() >= weight):
            return ""
        exclusions = SEASONAL_EXCLUSIONS.get(season, ()) if logic.get("season_filter", True) else ()
        suitable_wardrobe = [
            item for item in wardrobe_items
            if not any(word in item for word in exclusions)
        ]
        if mode == "balanced" and suitable_wardrobe and rng.random() < 0.85:
            return rng.choice(suitable_wardrobe)
        return _weighted_pick(
            pools.get(key) or [], ctx, rng, holiday, season, pool_vectors.get(key), ctx_vec,
            species_vec=species_vec, logic=logic,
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
    species_vec = (
        await _embed_text(species_desc, embedding_cfg, embedding_provider)
        if pool_vectors and species_desc else None
    )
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
    scene_parts = []
    required_terms = []
    if species:
        scene_parts.append(f"物种：{species}（{species_desc}）。" if species_desc else f"物种：{species}。")
        required_terms.append(species)
        required_terms.extend(
            part.strip() for part in re.split(r"[；;，,、。]", species_desc) if part.strip()
        )
        summary.append(f"物种：{species}（{species_rarity}）" + (f"｜{species_desc}" if species_desc else ""))
    for group in appearance_groups:
        fields = [(key, title, value) for key, title, value in group if value]
        if fields:
            scene_parts.append("；".join(f"{title}：{value}" for _, title, value in fields) + "。")
            required_terms.extend(value for _, _, value in fields)
            summary.append("；".join(f"{title}：{marked(key, value)}" for key, title, value in fields))
    scene = "".join(scene_parts)
    if polish is not None and scene:
        scene = await polish(scene, required_terms, label, extra) or scene
    parts.append(scene)
    if prompt_tail:
        parts.append(prompt_tail)
    if extra:
        parts.append("额外要求：" + extra)
    return "".join(parts), "\n".join(summary)

def _atomic_write(path, content):
    fd, name = tempfile.mkstemp(prefix=".today-", dir=path.parent)
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _read_cache(paths):
    image, metadata = paths
    try:
        with metadata.open(encoding="utf-8") as stream:
            record = json.load(stream)
        data = image.read_bytes()
        digest = record.get("image_sha256")
        if data and (not digest or hashlib.sha256(data).hexdigest() == digest):
            return data, str(record.get("caption") or "")
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _write_cache(paths, data, caption):
    image, metadata = paths
    image.parent.mkdir(parents=True, exist_ok=True)
    record = {"caption": caption, "image_sha256": hashlib.sha256(data).hexdigest()}
    # Publish metadata first so readers can identify an interrupted write by its digest.
    _atomic_write(metadata, json.dumps(record, ensure_ascii=False).encode("utf-8"))
    _atomic_write(image, data)


class _AvatarImageEvent:
    def __init__(self, event, avatar):
        self._event = event
        self._avatar = Image(file=avatar)
        self._skip_prompt_merge = True
        self.image_path = None

    def __getattr__(self, name):
        return getattr(self._event, name)

    def get_messages(self):
        return [self._avatar]

    async def send(self, message):
        await self._event.send(message)
        for component in getattr(message, "chain", ()):
            value = str(getattr(component, "file", "") or "")
            if isinstance(component, Image) and value.startswith("file:"):
                self.image_path = Path(url2pathname(urlsplit(value).path))
            elif isinstance(component, Image) and os.path.isabs(value):
                self.image_path = Path(value)


def _core_error(result):
    if "被审核拦截" in result:
        return "本次出图未通过内容审核，可以换个描述再试。"
    if "没有配置" in result and "api key" in result.lower():
        return "请在 OpenAI 生图插件中配置生图 API Key。"
    if "SVG" in result and "参考图" in result:
        return "请将 OpenAI 生图的输出格式设为 PNG 或 GIF。"
    if "超时" in result or "连不上" in result:
        return "生图服务暂时连不上，请稍后再试。"
    return "本次生图失败，请稍后再试或检查生图配置。"


@register("today", "local", "今日群友", "1.3.0")
class MoyuToday(Star):
    def __init__(self, context: Context, config=None):
        super().__init__(context, config)
        self.config = dict(config or {})
        self._cache_locks = WeakValueDictionary()
        schema = getattr(config, "schema", None)
        self._embedding_picker = schema["embedding_api"]["items"]["provider_id"] if schema else None
        self._refresh_embedding_choices()
        try:
            self.data_dir = Path(StarTools.get_data_dir())
        except Exception:
            self.data_dir = Path("/AstrBot/data/plugin_data/astrbot_plugin_today")

    def _refresh_embedding_choices(self):
        if self._embedding_picker is None:
            return
        model_ids = sorted(
            provider.provider_config["id"]
            for provider in self.context.get_all_embedding_providers()
        )
        self._embedding_picker["options"] = [MANUAL_EMBEDDING, *model_ids]

    @filter.on_astrbot_loaded()
    async def refresh_models_after_startup(self):
        # AstrBot constructs plugins before initializing its providers on cold start.
        self._refresh_embedding_choices()

    async def _polish_scene(self, event, scene, required_terms, label, extra):
        settings = self.config.get("prompt_polish") or {}
        try:
            provider_id = str(settings.get("provider_id") or "").strip()
            if not provider_id:
                provider_id = await self.context.get_current_chat_provider_id(
                    umo=event.unified_msg_origin,
                )
            if not provider_id:
                return ""
            source = (
                f"今日语境：{label}\n造型词条：{scene}\n"
                f"须逐字保留的词条：{'｜'.join(dict.fromkeys(required_terms))}"
            )
            if extra:
                source += "\n用户追加要求：" + extra
            response = await asyncio.wait_for(
                self.context.llm_generate(
                    chat_provider_id=provider_id,
                    prompt=source,
                    system_prompt=POLISH_SYSTEM_PROMPT,
                ),
                timeout=POLISH_TIMEOUT,
            )
            text = str(response.completion_text or "").strip()
        except Exception as exc:
            logger.warning("[today] prompt polish unavailable: %s", type(exc).__name__)
            return ""
        if (
            not text or "<think" in text.lower() or "```" in text
            or any(term not in text for term in required_terms)
        ):
            logger.info("[today] prompt polish did not retain the appearance constraints")
            return ""
        return text if text.endswith(("。", "！", "？", ".", "!", "?")) else text + "。"

    async def _generate(self, event, prompt, avatar):
        image_config = self.config.get("image_api") or {}
        if self.config.get("standalone", True) or image_config.get("provider_id"):
            return await self._generate_direct(event, prompt, avatar)

        tool = self.context.get_llm_tool_manager().get_func("generate_image_openai")
        handler = getattr(tool, "handler", None)
        if not handler:
            return "请启用 OpenAI 生图插件，或在今日群友配置中开启独立生图。", None
        backend = _load_json(BACKEND_PATH).get(_key(event)) or "gpt"
        if backend not in ("gpt", "openai"):
            return "当前会话使用了其他绘图通道。发送 /画图接口 gpt 后再试。", None

        request = _AvatarImageEvent(event, avatar)
        try:
            result = str(await handler(request, prompt, background="opaque"))
        except Exception as exc:
            logger.warning("[today] core image tool failed: %s", type(exc).__name__)
            return "生图服务暂时不可用，请稍后再试。", None
        if not result.startswith("图片已发送"):
            return _core_error(result), None

        path = request.image_path
        core_images = getattr(getattr(handler, "__self__", None), "_last_images", None)
        if path is not None and isinstance(core_images, dict):
            key = _key(event)
            if core_images.get(key) == str(path):
                core_images.pop(key, None)
        if path is not None and self.config.get("cache_enable", True):
            try:
                return result, await asyncio.to_thread(path.read_bytes)
            except OSError as exc:
                logger.warning("[today] output image unavailable for cache: %s", type(exc).__name__)
        return result, None

    async def _generate_direct(self, event, prompt, avatar):
        img = self.config.get("image_api") or {}
        out = self.config.get("image_output") or {}
        provider_id = str(img.get("provider_id") or "").strip()
        if provider_id:
            provider = self.context.get_provider_by_id(provider_id)
            if provider is None or not callable(getattr(provider, "text_chat", None)):
                return "所选的生图模型不可用，请在今日群友的插件配置中重新选择。", None
            settings = provider.provider_config
            base = _api_address(settings.get("api_base"))
            if not base and settings.get("type") == "openai_chat_completion":
                base = OPENAI_IMAGE_BASE
            model = provider.get_model()
            key = str(provider.get_current_key() or "").strip()
            proxy = settings.get("proxy") or None
            if not base or not model:
                return "请为所选模型配置支持图生图的接口地址和模型名称。", None
            if not key:
                return "请在 AstrBot 模型设置中为所选生图模型配置 API Key。", None
        else:
            base, key, proxy, model = _image_service(self.config)
            if not key:
                return "请在今日群友的生图接口中选择模型，或填写与接口地址对应的 API Key。", None
            if not model:
                return "请在今日群友的生图接口中填写服务商提供的图生图模型名称。", None
        size = str(out.get("size") or img.get("size") or self.config.get("size") or "1024x1024")
        quality = str(out.get("quality") or img.get("quality") or self.config.get("quality") or "medium")
        background = str(out.get("background") or img.get("background") or self.config.get("background") or "opaque")
        output_format = str(out.get("output_format") or "png")
        try:
            timeout = int(img.get("timeout") or self.config.get("timeout") or 300)
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
                async with session.get(avatar, proxy=proxy) as response:
                    raw = await response.read()
                    if response.status != 200 or not raw:
                        return "头像下载失败，请稍后再试。", None
                form = aiohttp.FormData()
                for field, value in {
                    "model": model, "prompt": prompt, "size": size, "quality": quality,
                    "n": "1", "background": background, "output_format": output_format,
                }.items():
                    form.add_field(field, value)
                form.add_field("image[]", raw, filename="avatar.png", content_type="image/png")
                async with session.post(
                    base + "/images/edits", data=form,
                    headers={"Authorization": "Bearer " + key}, proxy=proxy,
                ) as response:
                    if response.status != 200:
                        return f"生图失败（HTTP {response.status}）。请检查接口地址、Key 和模型。", None
                    data = await response.json(content_type=None)
                images = (data or {}).get("data") or []
                encoded = (images[0] or {}).get("b64_json") if images else None
                if not encoded:
                    return "生图服务没有返回图片数据。", None
                image = base64.b64decode("".join(encoded.split()), validate=True)
                if not image:
                    return "生图服务返回了空图片。", None
                await event.send(MessageChain([Image.fromBytes(image)]))
                return f"图片已发送（{model}，{size}，{quality}）。", image
        except Exception as exc:
            logger.warning("[today] direct image request failed: %s", type(exc).__name__)
            return "生图请求失败，请稍后再试或检查生图配置。", None

    async def _target_qq(self, event, text):
        for component in event.get_messages():
            if isinstance(component, At):
                qq = str(getattr(component, "qq", "") or "")
                if QQ_NUMBER.fullmatch(qq):
                    name = str(getattr(component, "name", "") or "")
                    mention = f"@{name}({qq})"
                    if mention in text:
                        return qq, text.replace(mention, "", 1)
                    return qq, re.sub(r"^@?" + qq + r"(?=$|[\s,，。])", "", text, count=1)
        match = re.match(r"@?([0-9]{5,12})(?=$|[\s,，。])", text)
        if match:
            return match.group(1), text[match.end():]
        named = re.search(r"@([^\s(]+)", text)
        bot = getattr(event, "bot", None)
        gid = event.get_group_id()
        if not named or bot is None or not gid:
            return "", text
        try:
            response = await bot.call_action("get_group_member_list", group_id=int(gid))
            members = response.get("data") if isinstance(response, dict) else response
            name = named.group(1)
            matches = {
                str(row.get("user_id") or "") for row in members or []
                if isinstance(row, dict) and name in (row.get("card"), row.get("nickname"))
            }
            matches = {qq for qq in matches if QQ_NUMBER.fullmatch(qq)}
            if len(matches) == 1:
                return matches.pop(), text[:named.start()] + text[named.end():]
        except Exception as exc:
            logger.warning("[today] member lookup failed: %s", type(exc).__name__)
        return "", text

    def _cache_paths(self, event, qq):
        if not self.config.get("cache_enable", True):
            return None
        cache = Path(self.config.get("cache_dir") or (self.data_dir / "avatar_cache"))
        group = str(event.get_group_id() or "")
        if group.isascii() and group.isdecimal():
            scope = group
        else:
            session = _key(event)
            scope = "session_" + hashlib.sha256(session.encode()).hexdigest()[:24]
        stem = f"{scope}_{qq}_{datetime.now():%Y-%m-%d}"
        return cache / f"{stem}.png", cache / f"{stem}.json"

    async def _appearance_result(self, event, text, reroll=0):
        if not self.config.get("enable", True):
            return "今日群友功能已关闭。"
        text = re.sub(r"^/?(?:重抽今日群友|今日群友|群友头像)(?:\s+|$)", "", (text or "").strip())
        qq, extra = await self._target_qq(event, text)
        if not qq:
            return "请在 QQ 里 @ 一位群友，或输入对方的 QQ 号。用法：/今日群友 @某人"
        extra = extra.lstrip(" ，,。").rstrip()
        paths = self._cache_paths(event, qq)
        lock = self._cache_locks.setdefault(paths[0], asyncio.Lock()) if paths else nullcontext()
        async with lock:
            if paths and not reroll:
                cached = await asyncio.to_thread(_read_cache, paths)
                if cached:
                    image, caption = cached
                    await event.send(MessageChain([Image.fromBytes(image)]))
                    return caption

            pools = self.config.get("pools") or {}
            logic = self.config.get("logic") or {}
            custom = {}
            custom_config = pools.get("custom")
            for name, rows in custom_config.items() if isinstance(custom_config, dict) else ():
                if not isinstance(rows, list):
                    continue
                entries = []
                for row in rows:
                    term, _, options = str(row).partition("|")
                    tags, _, rarity = options.partition("|")
                    if term.strip():
                        entries.append({
                            "text": term.strip(),
                            "tags": [tag.strip() for tag in tags.split(",") if tag.strip()],
                            "rarity": rarity.strip().upper() or "N",
                        })
                if entries:
                    custom[name] = entries
            embedding_cfg = self.config.get("embedding_api") or {}
            embedding_id = str(embedding_cfg.get("provider_id") or "").strip()
            use_vectors = bool(pools.get("use_vectors", True))
            embedding_provider = None
            if use_vectors and embedding_id and embedding_id != MANUAL_EMBEDDING:
                embedding_provider = next(
                    (p for p in self.context.get_all_embedding_providers()
                     if p.provider_config["id"] == embedding_id),
                    None,
                )
                use_vectors = embedding_provider is not None

            polish_cfg = self.config.get("prompt_polish") or {}
            polish = partial(self._polish_scene, event) if polish_cfg.get("enabled", False) else None
            try:
                prompt, summary = await build_appearance_prompt(
                    qq, extra, reroll,
                    pools.get("pools_path") or PLUGIN_POOLS,
                    pools.get("vectors_path") or PLUGIN_VECTORS,
                    use_vectors,
                    embedding_cfg,
                    str(logic.get("prompt_header") or ""),
                    str(logic.get("prompt_tail") or ""),
                    custom, logic, pools.get("category_weights") or {},
                    embedding_provider=embedding_provider,
                    polish=polish,
                )
            except Exception as exc:
                logger.warning("[today] appearance pool unavailable: %s", type(exc).__name__)
                prompt = str(logic.get("prompt_header") or "保持头像人物的面部特征和辨识度，画成精致的二次元头像。")
                prompt += str(logic.get("prompt_tail") or "")
                if extra:
                    prompt += "额外要求：" + extra
                summary = ""

            avatar = f"https://q1.qlogo.cn/g?b=qq&nk={qq}&s=640"
            status, image = await self._generate(event, prompt, avatar)
            caption = status + "\n" + summary if status.startswith("图片已发送") and summary else status
            if paths and image and status.startswith("图片已发送"):
                try:
                    await asyncio.to_thread(_write_cache, paths, image, caption)
                except OSError as exc:
                    logger.warning("[today] cache write failed: %s", type(exc).__name__)
            return caption

    @filter.command("今日群友")
    async def group_avatar_img2img(self, event: AstrMessageEvent, text: str = ""):
        """按群友头像生成今日外貌。用法：/今日群友 @某人 [额外描述]"""
        yield event.plain_result(await self._appearance_result(event, text))

    @filter.command("重抽今日群友")
    async def reroll_avatar(self, event: AstrMessageEvent, text: str = ""):
        """重抽今日外貌。用法：/重抽今日群友 @某人"""
        if not self.config.get("enable_reroll", True):
            yield event.plain_result("当前未开启重抽。发送 /今日群友 可查看今天的图片。")
            return
        yield event.plain_result(await self._appearance_result(event, text, random.randrange(1, 10 ** 9)))

    @filter.command("群友头像")
    async def group_avatar_alias(self, event: AstrMessageEvent, text: str = ""):
        """今日群友的别名。"""
        yield event.plain_result(await self._appearance_result(event, text))
