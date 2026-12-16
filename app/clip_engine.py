"""
Auto Photo Tagger - CLIP Custom Attribute Engine
Lightweight ONNX Runtime (Xenova/clip-vit-base-patch32) zero-shot attribute classifier
for detecting real-photo attributes (e.g. tight vs loose clothes) alongside WD v3.
"""

import json
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download

from tagger_engine import MODELS_BASE_DIR
from tag_library import LIBRARY_DIR

CUSTOM_ATTR_FILE = LIBRARY_DIR / "custom_attributes.json"
CLIP_REPO = "Xenova/clip-vit-base-patch32"
CLIP_DIR_NAME = "clip-vit-base-patch32"

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def default_custom_attributes() -> dict:
    return {
        "enabled": True,
        "threshold": 0.65,
        "groups": [
            {
                "name": "Clothing Fit",
                "enabled": True,
                "options": [
                    {"tag": "tight_clothes", "prompt": "a person wearing tight fitting clothes"},
                    {"tag": "loose_clothes", "prompt": "a person wearing loose baggy oversized clothes"},
                ],
            }
        ],
    }


def load_custom_attributes() -> dict:
    if CUSTOM_ATTR_FILE.exists():
        try:
            with open(CUSTOM_ATTR_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("groups"), list):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    data = default_custom_attributes()
    save_custom_attributes(data)
    return data


def save_custom_attributes(data: dict):
    CUSTOM_ATTR_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CUSTOM_ATTR_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


class ClipAttributeEngine:
    """Zero-shot ONNX CLIP classifier for user-defined attribute groups."""

    def __init__(self):
        self.vis_sess = None
        self.txt_sess = None
        self.tokenizer = None
        self._text_cache = {}  # tuple(prompts) -> normalized ndarray

    def is_loaded(self) -> bool:
        return self.vis_sess is not None and self.txt_sess is not None and self.tokenizer is not None

    def ensure_loaded(self, progress_callback=None):
        if self.is_loaded():
            return

        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = MODELS_BASE_DIR / CLIP_DIR_NAME
        model_dir.mkdir(parents=True, exist_ok=True)

        files = [
            ("tokenizer.json", "CLIP tokenizer"),
            ("onnx/vision_model_quantized.onnx", "CLIP vision model (~88MB)"),
            ("onnx/text_model_quantized.onnx", "CLIP text model (~64MB)"),
        ]
        paths = {}
        for fname, desc in files:
            target = model_dir / fname
            if not target.exists():
                if progress_callback:
                    progress_callback(f"Downloading {desc}...")
                paths[fname] = hf_hub_download(
                    repo_id=CLIP_REPO,
                    filename=fname,
                    local_dir=str(model_dir),
                )
            else:
                paths[fname] = str(target)

        if progress_callback:
            progress_callback("Initializing CLIP custom attribute engine...")

        self.tokenizer = Tokenizer.from_file(paths["tokenizer.json"])
        self.tokenizer.enable_truncation(max_length=77)
        self.tokenizer.enable_padding(length=77, pad_id=49407)

        # Quantized INT8 CLIP ONNX models use CPU-optimized ops (DirectML can crash on MatMulInteger)
        providers = ["CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.vis_sess = ort.InferenceSession(paths["onnx/vision_model_quantized.onnx"], sess_options=opts, providers=providers)
        self.txt_sess = ort.InferenceSession(paths["onnx/text_model_quantized.onnx"], sess_options=opts, providers=providers)
        self._text_cache.clear()

    def _encode_texts(self, prompts: list) -> np.ndarray:
        key = tuple(prompts)
        if key in self._text_cache:
            return self._text_cache[key]

        encoded = self.tokenizer.encode_batch(prompts)
        input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
        txt_inputs = {"input_ids": input_ids}
        if any(i.name == "attention_mask" for i in self.txt_sess.get_inputs()):
            txt_inputs["attention_mask"] = np.array([e.attention_mask for e in encoded], dtype=np.int64)

        embeds = self.txt_sess.run(None, txt_inputs)[0]
        embeds = embeds / np.linalg.norm(embeds, axis=-1, keepdims=True)
        self._text_cache[key] = embeds
        return embeds

    def _preprocess_image(self, image_path: str, rotation: int = 0) -> np.ndarray:
        with Image.open(image_path) as im:
            im = ImageOps.exif_transpose(im) or im
            if rotation % 360 != 0:
                im = im.rotate(-(rotation % 360), expand=True)
            im = im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            arr = (arr - CLIP_MEAN) / CLIP_STD
            return np.transpose(arr, (2, 0, 1))[None, ...]

    @staticmethod
    def _normalize_when_groups(raw_when) -> list:
        """
        Normalize 'when_tags' into a list of OR-groups (AND of OR-groups):
        - ["shirt", "sweater"] -> [["shirt", "sweater"]]
        - [["shirt", "sweater"], ["woman", "1girl"]] -> [["shirt", "sweater"], ["woman", "1girl"]]
        """
        if not raw_when:
            return []
        norm = lambda s: s.strip().lower().replace(" ", "_")
        if isinstance(raw_when, str):
            raw_when = [raw_when]
        # Flat list of strings -> single OR-group
        if all(isinstance(x, str) for x in raw_when):
            grp = [norm(x) for x in raw_when if x.strip()]
            return [grp] if grp else []
        # List of lists (or mixed) -> each element is an OR-group joined by AND
        groups = []
        for item in raw_when:
            if isinstance(item, (list, tuple)):
                grp = [norm(x) for x in item if isinstance(x, str) and x.strip()]
            elif isinstance(item, str) and item.strip():
                grp = [norm(x) for x in item.split(",") if x.strip()]
            else:
                grp = []
            if grp:
                groups.append(grp)
        return groups

    def predict_attributes_detailed(self, image_path: str, groups: list, threshold: float = 0.65, detected_tags: set = None, include_advanced: bool = True, rotation: int = 0) -> list:
        """
        Evaluate enabled attribute groups on image_path and return full per-group details:
        [{"name": str, "matched_triggers": list[str], "scores": [(tag, score), ...], "winner": (tag, score) | None}, ...]
        """
        norm_detected = {t.strip().lower().replace(" ", "_") for t in (detected_tags or set())} if detected_tags is not None else None
        img_embed = None
        evaluated = set()
        details = []

        while True:
            ran_any = False
            for idx, grp in enumerate(groups):
                if idx in evaluated or not grp.get("enabled", True) or not grp.get("options"):
                    continue
                if not include_advanced and grp.get("advanced", False):
                    continue
                if grp.get("skip_if_exists", True) and norm_detected is not None:
                    option_tags = {
                        o["tag"].strip().lower().replace(" ", "_")
                        for o in grp.get("options", [])
                        if isinstance(o, dict) and isinstance(o.get("tag"), str) and o["tag"].strip()
                    }
                    if any(t in norm_detected for t in option_tags):
                        continue
                exclude_tags = [w.strip().lower().replace(" ", "_") for w in grp.get("exclude_tags", []) if isinstance(w, str) and w.strip()]
                if exclude_tags and norm_detected is not None and any(w in norm_detected for w in exclude_tags):
                    continue
                when_groups = self._normalize_when_groups(grp.get("when_tags", []))
                matched = []
                if when_groups and norm_detected is not None:
                    all_satisfied = True
                    for or_group in when_groups:
                        hits = [w for w in or_group if w in norm_detected]
                        if not hits:
                            all_satisfied = False
                            break
                        for h in hits:
                            if h not in matched:
                                matched.append(h)
                    if not all_satisfied:
                        continue

                options = [o for o in grp.get("options", []) if isinstance(o, dict) and o.get("prompt")]
                if not options:
                    continue

                if img_embed is None:
                    self.ensure_loaded()
                    px = self._preprocess_image(image_path, rotation=rotation)
                    img_embed = self.vis_sess.run(None, {"pixel_values": px})[0]
                    img_embed = img_embed / np.linalg.norm(img_embed, axis=-1, keepdims=True)

                evaluated.add(idx)
                ran_any = True

                gate = grp.get("gate_check")
                gate_score = None
                if isinstance(gate, dict) and (gate.get("yes_prompt") or "").strip():
                    yes_p = gate["yes_prompt"].strip()
                    no_p = (gate.get("no_prompt") or "").strip() or "a general photo"
                    g_embeds = self._encode_texts([yes_p, no_p])
                    g_logits = (img_embed @ g_embeds.T)[0] * 100.0
                    g_exp = np.exp(g_logits - np.max(g_logits))
                    g_probs = g_exp / g_exp.sum()
                    gate_score = float(g_probs[0])
                    if gate_score < threshold:
                        details.append({
                            "name": grp.get("name", "Custom Attribute"),
                            "matched_triggers": matched,
                            "scores": [("gate_pass", gate_score), ("gate_fail", float(g_probs[1]))],
                            "winner": None,
                            "threshold": threshold,
                            "gate_failed": True,
                            "gate_score": gate_score,
                            "advanced": bool(grp.get("advanced", False)),
                        })
                        continue

                prompts = [o["prompt"] for o in options]
                single_mode = len(prompts) == 1
                if single_mode:
                    prompts.append("a general photo")

                text_embeds = self._encode_texts(prompts)
                logits = (img_embed @ text_embeds.T)[0] * 100.0
                exp = np.exp(logits - np.max(logits))
                probs = exp / exp.sum()

                opt_labels = [(o.get("tag") or "").strip() or "(no tag)" for o in options]
                if single_mode:
                    opt_scores = [(opt_labels[0], float(probs[0]))]
                else:
                    opt_scores = [(opt_labels[i], float(probs[i])) for i in range(len(options))]
                opt_scores_sorted = sorted(opt_scores, key=lambda x: x[1], reverse=True)
                best_tag, best_score = opt_scores_sorted[0]
                winner = (best_tag, best_score) if (best_tag != "(no tag)" and best_score >= threshold) else None

                replace_tags = [w.strip().lower().replace(" ", "_") for w in grp.get("replace_tags", []) if isinstance(w, str) and w.strip()]
                if winner is not None and norm_detected is not None:
                    for rt in replace_tags:
                        norm_detected.discard(rt)
                    norm_detected.add(best_tag.strip().lower().replace(" ", "_"))

                details.append({
                    "name": grp.get("name", "Custom Attribute"),
                    "matched_triggers": matched,
                    "scores": opt_scores_sorted,
                    "winner": winner,
                    "threshold": threshold,
                    "gate_score": gate_score,
                    "replace_tags": replace_tags if winner is not None else [],
                    "advanced": bool(grp.get("advanced", False)),
                })
            if not ran_any:
                break

        return details

    @staticmethod
    def explain_skipped_groups(groups: list, detected_tags: set, include_advanced: bool = True, ran_names: set = None) -> list:
        """Return [(group_name, reason), ...] for enabled groups that did not run."""
        ran = set(ran_names or set())
        norm_detected = {t.strip().lower().replace(" ", "_") for t in (detected_tags or set())}
        skipped = []
        for grp in groups:
            if not grp.get("enabled", True) or not grp.get("options"):
                continue
            name = grp.get("name", "Custom Attribute")
            if name in ran:
                continue
            if not include_advanced and grp.get("advanced", False):
                skipped.append((name, "Advanced is OFF"))
                continue
            if grp.get("skip_if_exists", True):
                opt_hits = [
                    o["tag"].strip().lower().replace(" ", "_")
                    for o in grp.get("options", [])
                    if isinstance(o, dict) and isinstance(o.get("tag"), str) and o["tag"].strip()
                    and o["tag"].strip().lower().replace(" ", "_") in norm_detected
                ]
                if opt_hits:
                    skipped.append((name, f"Already has output tag: {', '.join(opt_hits)}"))
                    continue
            excl = [w.strip().lower().replace(" ", "_") for w in grp.get("exclude_tags", []) if isinstance(w, str) and w.strip()]
            excl_hits = [w for w in excl if w in norm_detected]
            if excl_hits:
                skipped.append((name, f"Blocked by NOR: {', '.join(excl_hits)}"))
                continue
            when_groups = ClipAttributeEngine._normalize_when_groups(grp.get("when_tags", []))
            missing = []
            for or_group in when_groups:
                if not any(w in norm_detected for w in or_group):
                    preview = ", ".join(or_group[:5]) + ("..." if len(or_group) > 5 else "")
                    missing.append(f"({preview})")
            if missing:
                skipped.append((name, f"Missing trigger: {' AND '.join(missing)}"))
            else:
                skipped.append((name, "Did not run (CLIP disabled during scan or not rescanned)"))
        return skipped

    def predict_attributes(self, image_path: str, groups: list, threshold: float = 0.65, detected_tags: set = None) -> list:
        """
        Evaluate enabled attribute groups on image_path.
        Returns list of (tag, score) for winning attributes >= threshold.
        """
        details = self.predict_attributes_detailed(image_path, groups, threshold=threshold, detected_tags=detected_tags)
        return [d["winner"] for d in details if d["winner"] is not None]
