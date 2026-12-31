"""Offline local VLM visual crop verifier using cached SmolVLM-256M-Instruct."""

from __future__ import annotations

import copy
import logging
import os
import threading
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Visual-twin confusion sets where YOLO boxes frequently misclassify between visually similar produce/items.
VISUAL_CONFUSION_TWINS: dict[str, list[str]] = {
    "apple": ["apple", "radish", "pomegranate", "tomato", "red onion"],
    "radish": ["radish", "red onion", "apple", "beetroot"],
    "pomegranate": ["pomegranate", "apple", "radish", "strawberry", "tomato"],
    "tomato": ["tomato", "red bell pepper", "grapefruit", "beetroot", "radish", "orange"],
    "orange": ["orange", "grapefruit", "pomegranate", "cantaloupe", "lemon"],
    "lemon": ["lemon", "cantaloupe", "orange", "yellow bell pepper"],
    "watermelon": ["watermelon", "pomegranate", "red cabbage", "tomato"],
    "strawberry": ["strawberry", "tomato", "chili pepper", "radish", "pomegranate"],
    "cabbage": ["cabbage", "lettuce", "red cabbage", "cauliflower", "parsley", "raw chicken"],
    "broccoli": ["broccoli", "cauliflower", "lettuce", "parsley", "kale"],
    "cauliflower": ["cauliflower", "cabbage", "broccoli"],
    "green chilly": ["green chilly", "cilantro", "parsley", "lettuce", "kale", "chili pepper", "green bell pepper"],
    "green chili": ["green chili", "cilantro", "parsley", "lettuce", "kale", "chili pepper", "green bell pepper"],
    "green leaves": ["lettuce", "kale", "parsley", "spinach", "cabbage"],
    "cilantro": ["parsley", "cilantro", "lettuce", "kale"],
    "potato": ["potato", "beetroot", "onion", "parsnip", "turnip"],
    "yellow bell pepper": ["yellow bell pepper", "juice bottle", "lemon"],
    "red bell pepper": ["red bell pepper", "tomato", "chili pepper"],
    "green bell pepper": ["green bell pepper", "cucumber", "lime"],
    "capsicum": ["red bell pepper", "yellow bell pepper", "green bell pepper", "tomato", "juice bottle"],
    "cucumber": ["cucumber", "green bell pepper", "zucchini"],
    "egg": ["egg", "milk carton", "egg carton"],
    "bowl": ["bowl", "cantaloupe", "lettuce", "tomato"],
    "bottle": ["juice bottle", "milk bottle", "sauce bottle", "jar"],
    "jar": ["jar", "juice bottle", "sauce bottle"],
    "food container": ["food container", "cheese", "butter", "yogurt"],
    "mustard": ["juice bottle", "sauce bottle", "jar", "mustard bottle"],
}

SUPPORTED_CANONICAL_FOODS: set[str] = {
    "apple", "banana", "orange", "lemon", "lime", "grapefruit", "pomegranate", "cantaloupe",
    "melon", "watermelon", "pineapple", "pear", "peach", "plum", "grapes", "strawberry",
    "blueberry", "cherry", "kiwi", "avocado", "papaya", "guava", "mango", "coconut",
    "tomato", "cherry tomato", "capsicum", "red bell pepper", "green bell pepper", "yellow bell pepper",
    "chili pepper", "green chili", "cucumber", "zucchini", "eggplant", "corn", "pumpkin", "okra",
    "peas", "green beans", "broccoli", "cauliflower", "cabbage", "red cabbage", "brussels sprouts",
    "lettuce", "spinach", "kale", "parsley", "cilantro", "coriander leaves", "mint", "curry leaves",
    "green onion", "leek", "celery", "radish", "beetroot", "turnip", "parsnip", "carrot",
    "potato", "sweet potato", "onion", "red onion", "garlic", "ginger", "mushroom",
    "egg", "egg carton", "milk", "milk carton", "milk bottle", "yogurt", "butter", "cheese",
    "paneer", "tofu", "fresh cream", "raw chicken", "chicken", "raw meat", "meat", "fish", "shrimp",
    "bread", "juice bottle", "ketchup bottle", "sauce bottle", "jam jar", "jar", "food container", "bowl",
}

_CHECK_TEMPLATE_ITEM = "__ITEM__"


def _primary_name(item: dict[str, Any]) -> str:
    # Fusion annotations such as "strawberry (conflict: apple)" are metadata.
    label = str(item.get("raw_label") or item.get("name") or "")
    return label.split(" (conflict:", 1)[0].split("/", 1)[0].strip().lower()


class LocalVLMVerifier:
    """Thread-safe offline SmolVLM-256M visual crop disambiguator with KV-cache prefix reuse."""

    def __init__(
        self,
        *,
        model_dir: Path,
        enabled: bool = True,
        allow_cpu: bool = False,
        max_verifications: int = 14,
    ) -> None:
        self.model_dir = model_dir
        self.enabled = enabled
        self.allow_cpu = allow_cpu
        self.max_verifications = max_verifications

        self._lock = threading.Lock()
        self._processor: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._dtype: Any = None
        self._yes_id: int = -1
        self._no_id: int = -1
        self._prefix_str: str = ""
        self._suffix_tpl: str = ""
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._model is not None

    @property
    def model_name(self) -> str:
        return "SmolVLM-256M-Instruct"

    def _resolve_snapshot_dir(self) -> Path | None:
        if not self.model_dir.exists():
            return None
        if (self.model_dir / "config.json").is_file():
            return self.model_dir
        snaps = sorted((self.model_dir / "snapshots").glob("*"))
        for s in snaps:
            if (s / "config.json").is_file() and (
                (s / "model.safetensors").is_file() or (s / "pytorch_model.bin").is_file()
            ):
                return s
        return None

    def load_model(self) -> bool:
        """Load cached SmolVLM-256M strictly from local files when hardware permits."""
        if not self.enabled:
            return False
        if self.is_loaded:
            return True

        with self._lock:
            if self.is_loaded:
                return True
            snap = self._resolve_snapshot_dir()
            if snap is None:
                logger.info("Local SmolVLM snapshot not found under %s; visual crop disambiguator disabled.", self.model_dir)
                return False

            try:
                import torch
                from transformers import AutoModelForImageTextToText, AutoProcessor

                has_cuda = torch.cuda.is_available()
                if not has_cuda and not self.allow_cpu:
                    logger.info("CUDA unavailable and SMOLVLM_ALLOW_CPU=False; skipping SmolVLM load for fast CPU YOLO mode.")
                    return False

                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                self._device = "cuda" if has_cuda else "cpu"
                self._dtype = torch.float16 if has_cuda else torch.float32

                proc = AutoProcessor.from_pretrained(str(snap), local_files_only=True)
                if hasattr(proc, "image_processor") and hasattr(proc.image_processor, "do_image_splitting"):
                    proc.image_processor.do_image_splitting = True
                    proc.image_processor.size = {"longest_edge": 2048}

                model = AutoModelForImageTextToText.from_pretrained(
                    str(snap),
                    local_files_only=True,
                    dtype=self._dtype,
                ).to(self._device)
                model.eval()

                yes_tok = proc.tokenizer.encode("Yes", add_special_tokens=False)
                no_tok = proc.tokenizer.encode("No", add_special_tokens=False)
                if not yes_tok or not no_tok:
                    raise RuntimeError("Failed to resolve Yes/No token IDs for SmolVLM tokenizer.")

                tpl_msgs = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {
                                "type": "text",
                                "text": f"Look closely at the food in the center. Is it a {_CHECK_TEMPLATE_ITEM}? Answer Yes or No.",
                            },
                        ],
                    }
                ]
                full_tpl = proc.apply_chat_template(tpl_msgs, add_generation_prompt=True)
                prefix_str, suffix_tpl = full_tpl.split(_CHECK_TEMPLATE_ITEM)

                self._processor = proc
                self._model = model
                self._yes_id = yes_tok[0]
                self._no_id = no_tok[0]
                self._prefix_str = prefix_str
                self._suffix_tpl = suffix_tpl
                self._loaded = True
                logger.info("Loaded offline %s on %s", self.model_name, self._device)
                return True
            except (OSError, RuntimeError, ValueError, TypeError, ImportError) as exc:
                logger.warning("Failed to load local SmolVLM-256M (%s); continuing with YOLO+YOLOE only.", exc)
                self._loaded = False
                self._model = None
                return False

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
            self._loaded = False

    def score_candidates(
        self,
        pil_img: Image.Image,
        primary: str,
        candidates: list[str],
        *,
        force_check_twins: bool = False,
    ) -> dict[str, float]:
        """Score `[primary] + twins` using single-image KV-cache prefix reuse (`Yes/No` log-odds)."""
        if not self.is_loaded and not self.load_model():
            return {}

        import torch

        with self._lock:
            assert self._processor is not None and self._model is not None
            proc = self._processor
            vlm = self._model

            inp = proc(text=self._prefix_str, images=[pil_img], return_tensors="pt").to(
                self._device, dtype=self._dtype
            )
            sfx_p = proc.tokenizer(
                [f"{primary}{self._suffix_tpl}"], return_tensors="pt", add_special_tokens=False
            ).to(self._device)

            with torch.inference_mode():
                po = vlm(**inp, use_cache=True)
                kv_base = getattr(po, "cache", None)
                if kv_base is None:
                    kv_base = po.past_key_values
                kv1 = copy.deepcopy(kv_base)
                am1 = torch.cat([inp["attention_mask"], sfx_p["attention_mask"]], dim=1)
                out1 = vlm(input_ids=sfx_p["input_ids"], attention_mask=am1, cache=kv1, use_cache=False)
                cur_lo = float((out1.logits[0, -1, self._yes_id] - out1.logits[0, -1, self._no_id]).item())
                if cur_lo >= 2.2 and not force_check_twins:
                    return {primary: cur_lo}

                rest = [c for c in candidates if c != primary][:7]
                if not rest:
                    return {primary: cur_lo}

                proc.tokenizer.padding_side = "right"
                st = proc.tokenizer(
                    [f"{c}{self._suffix_tpl}" for c in rest],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to(self._device)
                batch_sz = len(rest)
                last_idx = st["attention_mask"].sum(dim=1) - 1
                kv2 = copy.deepcopy(kv_base)
                kv2.batch_repeat_interleave(batch_sz)
                am2 = torch.cat([inp["attention_mask"].expand(batch_sz, -1), st["attention_mask"]], dim=1)
                out2 = vlm(input_ids=st["input_ids"], attention_mask=am2, cache=kv2, use_cache=False)
                lg2 = out2.logits[torch.arange(batch_sz, device=self._device), last_idx, :]
                scores = {primary: cur_lo}
                for i, cand in enumerate(rest):
                    scores[cand] = float((lg2[i, self._yes_id] - lg2[i, self._no_id]).item())
                return scores

    def open_identify_constrained(
        self,
        pil_img: Image.Image,
        *,
        normalize_fn: Callable[[str], str],
    ) -> str:
        """Ask SmolVLM for a concise food label, accepting ONLY recognized culinary categories."""
        if not self.is_loaded and not self.load_model():
            return ""

        import torch

        with self._lock:
            assert self._processor is not None and self._model is not None
            proc = self._processor
            vlm = self._model
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Identify this single grocery food ingredient in 1-2 words only."},
                    ],
                }
            ]
            prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
            inp = proc(text=prompt, images=[pil_img], return_tensors="pt").to(self._device, dtype=self._dtype)
            with torch.inference_mode():
                out = vlm.generate(**inp, max_new_tokens=6, do_sample=False)
            raw_ans = (
                proc.batch_decode(out[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)[0]
                .strip()
                .rstrip(".,!")
                .lower()
            )
            if not raw_ans:
                return ""
            norm = normalize_fn(raw_ans)
            if raw_ans in SUPPORTED_CANONICAL_FOODS or norm in SUPPORTED_CANONICAL_FOODS:
                return raw_ans
            return ""

    def _crop_pil(self, image_bgr: np.ndarray, bbox: list[float], pad_frac: float) -> Image.Image | None:
        ih, iw = image_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        px = max(4.0, pad_frac * (x2 - x1))
        py = max(4.0, pad_frac * (y2 - y1))
        cx1 = max(0, int(x1 - px))
        cy1 = max(0, int(y1 - py))
        cx2 = min(iw, int(x2 + px))
        cy2 = min(ih, int(y2 + py))
        crop = image_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0 or min(crop.shape[:2]) < 12:
            return None
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    def verify_detections(
        self,
        image_bgr: np.ndarray,
        candidates: list[dict[str, Any]],
        *,
        normalize_fn: Callable[[str], str],
    ) -> list[dict[str, Any]]:
        """Verify high-risk/conflicted/low-conf YOLO boxes locally offline and handle unknown items."""
        if not self.enabled or not candidates:
            return candidates
        if not self.is_loaded and not self.load_model():
            return candidates

        # Prioritize genuine visual-twin risks, T3 produce/chicken, COCO containers, and conflicts.
        prio: list[tuple[float, int]] = []
        for i, item in enumerate(candidates):
            raw_base = _primary_name(item)
            canon = str(item.get("name", "")).strip().lower()
            conf = float(item.get("confidence", 0.0))
            tier = str(item.get("tier", ""))
            is_conflict = bool(item.get("conflict", False))
            bx = item["bbox"]
            bw = max(1.0, bx[2] - bx[0])
            bh = max(1.0, bx[3] - bx[1])

            # Keep high-confidence eggs from dedicated fridge models untouched unless from T4 cap-prone tier
            if raw_base == "egg" and tier != "T4" and conf >= 0.65:
                continue

            is_tall_tomato = canon == "tomato" and (bh / bw >= 1.15)
            is_t4_egg = raw_base == "egg" and tier == "T4"
            is_risk = (
                is_conflict
                or raw_base in VISUAL_CONFUSION_TWINS
                or canon in VISUAL_CONFUSION_TWINS
                or tier in {"T3", "COCO", "T2_rare", "T4_rare"}
                or conf < 0.62
                or bool(item.get("is_uncertain"))
            )
            if not is_risk:
                continue

            score = (
                (5.0 if tier in {"T3", "COCO"} and raw_base in {"green chilly", "cabbage", "green leaves", "bowl", "bottle"} else 0.0)
                + (4.5 if is_tall_tomato or is_t4_egg else 0.0)
                + (3.5 if raw_base in {"apple", "orange", "cabbage", "strawberry", "watermelon", "yellow bell pepper", "potato", "radish", "melon"} else 0.0)
                + (2.0 if is_conflict or raw_base == "tomato" else 0.0)
                + conf
            )
            prio.append((score, i))

        prio.sort(reverse=True)
        selected_indices: set[int] = set()
        cls_counts: dict[str, int] = defaultdict(int)
        for pscore, idx in prio:
            c = str(candidates[idx].get("name", "")).strip().lower()
            cap = 3 if c == "tomato" and pscore < 5.0 else 8
            if cls_counts[c] >= cap:
                continue
            selected_indices.add(idx)
            cls_counts[c] += 1
            if len(selected_indices) >= self.max_verifications:
                break

        for idx in sorted(selected_indices):
            item = candidates[idx]
            bx = item["bbox"]
            bw = max(1.0, bx[2] - bx[0])
            bh = max(1.0, bx[3] - bx[1])
            raw_base = _primary_name(item)
            canon = str(item.get("name", "")).strip().lower()
            tier = str(item.get("tier", ""))
            alts = [str(a).split("/")[0].strip().lower() for a in item.get("alts", ())]

            # Small T4 'egg' detections near shelves often localize a white carton/bottle cap: look downward to reveal the carton body.
            if raw_base == "egg" and tier == "T4" and max(bw, bh) < 75.0:
                ih, iw = image_bgr.shape[:2]
                cx1 = max(0, int(bx[0] - 0.65 * bw))
                cy1 = max(0, int(bx[1] - 0.25 * bh))
                cx2 = min(iw, int(bx[2] + 0.65 * bw))
                cy2 = min(ih, int(bx[3] + 2.20 * bh))
                crop_bgr = image_bgr[cy1:cy2, cx1:cx2]
                pil = (
                    Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
                    if crop_bgr.size > 0 and min(crop_bgr.shape[:2]) >= 12
                    else None
                )
            else:
                # Use tighter 2% pad on tall red tomatoes (so tomatoes above shelf edge don't contaminate bell pepper crops!)
                if canon == "tomato" and bh / bw >= 1.15:
                    pad_frac = 0.02
                elif raw_base in {"egg", "bottle", "jar", "cabbage"}:
                    pad_frac = 0.13
                else:
                    pad_frac = 0.05
                pil = self._crop_pil(image_bgr, bx, pad_frac)
            if pil is None:
                continue

            twins = list(VISUAL_CONFUSION_TWINS.get(raw_base, VISUAL_CONFUSION_TWINS.get(canon, [raw_base])))
            for a in alts:
                if a and a not in twins:
                    twins.append(a)
            if raw_base and raw_base not in twins:
                twins.insert(0, raw_base)

            force_twins = (
                bool(item.get("conflict", False))
                or raw_base in {"green chilly", "cabbage", "bowl", "bottle", "yellow bell pepper"}
                or raw_base in {"apple", "strawberry", "radish", "pomegranate"}
                or (canon == "tomato" and bh / bw >= 1.15)
                or (raw_base == "egg" and tier == "T4")
            )
            scores = self.score_candidates(pil, raw_base, twins, force_check_twins=force_twins)
            if not scores:
                continue

            cur_lo = scores.get(raw_base, 0.0)
            best_c = max(scores, key=lambda k: scores[k])
            best_lo = scores[best_c]
            # A "verified" crop may be a correction or a near tie. Only
            # explicit support for the existing name counts as agreement.
            runner = max((v for k, v in scores.items() if k != raw_base), default=-float("inf"))
            item["vlm_agrees"] = (
                best_c == raw_base
                and cur_lo >= 2.2
                and cur_lo - runner >= 1.0
                and normalize_fn(raw_base) == canon
            )

            # Bell pepper vs tomato specialized check when red_bell_pepper is strong (> +2.5) and margin tight or box tall/conflicted
            if (
                canon == "tomato"
                and scores.get("red bell pepper", -9.0) >= 2.5
                and (
                    cur_lo - scores["red bell pepper"] < 2.2
                    or bh / bw >= 1.15
                    or any("bell pepper" in a or "capsicum" in a for a in alts)
                )
            ):
                item["name"] = normalize_fn("red bell pepper")
                item["raw_label"] = f"red bell pepper (verified from {raw_base})"
                item["is_uncertain"] = True
                item["vlm_verified"] = True
                continue

            if cur_lo >= 1.8 and not force_twins:
                item["vlm_verified"] = True
                continue

            if (
                raw_base == "egg"
                and tier == "T4"
                and best_c in {"milk carton", "egg carton"}
                and best_lo >= cur_lo + 1.0
            ):
                item["name"] = normalize_fn(best_c)
                item["raw_label"] = f"{best_c} (verified from {raw_base})"
                item["is_uncertain"] = True
                item["vlm_verified"] = True
                continue

            if best_lo < -0.5:
                opened = self.open_identify_constrained(pil, normalize_fn=normalize_fn)
                if opened:
                    new_canon = normalize_fn(opened)
                    if new_canon != canon:
                        item["raw_label"] = f"{opened} (verified from {raw_base})"
                    item["name"] = new_canon
                    item["is_uncertain"] = True
                    item["vlm_verified"] = True
                elif float(item.get("confidence", 0.0)) < 0.50:
                    item["name"] = "unknown food"
                    item["raw_label"] = f"Unknown / Unrecognized Food (uncertain {raw_base})"
                    item["is_uncertain"] = True
                    item["mapping_status"] = "unknown_food"
            elif (
                best_c != raw_base
                and best_lo >= 1.2
                and (
                    cur_lo < 1.2
                    or best_lo >= cur_lo + 1.8
                    or (raw_base == "green chilly" and best_c in {"cilantro", "parsley", "lettuce", "kale"} and best_lo >= cur_lo + 0.5)
                )
            ):
                if not (raw_base in {"red cabbage", "cucumber", "egg"} and cur_lo >= 1.0):
                    item["name"] = normalize_fn(best_c)
                    item["raw_label"] = f"{best_c} (verified from {raw_base})"
                    item["is_uncertain"] = True
                    item["vlm_verified"] = True
            elif best_lo >= 1.2:
                item["vlm_verified"] = True

        return candidates

    def verify_single_crop(
        self,
        crop_bgr: np.ndarray,
        predicted_label: str,
        *,
        normalize_fn: Callable[[str], str],
    ) -> tuple[str, str, bool]:
        """Verify or reclassify a single cropped region (e.g., `/crop-detect`)."""
        if not self.enabled or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 16:
            return predicted_label, predicted_label, False
        if not self.is_loaded and not self.load_model():
            return predicted_label, predicted_label, False

        pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        pred_base = predicted_label.split("/")[0].strip().lower()
        twins = list(
            VISUAL_CONFUSION_TWINS.get(
                pred_base,
                ["tomato", "red bell pepper", "green bell pepper", "apple", "radish", "beetroot"],
            )
        )
        if pred_base == "broccoli":
            twins = [pred_base, "red bell pepper", "tomato", "yellow bell pepper"] + [
                t for t in twins if t not in {pred_base, "red bell pepper", "tomato", "yellow bell pepper"}
            ]
        elif pred_base not in twins:
            twins.insert(0, pred_base)

        scores = self.score_candidates(pil, pred_base, twins, force_check_twins=True)
        if not scores:
            return predicted_label, predicted_label, False

        cur_lo = scores.get(pred_base, 0.0)
        best_c = max(scores, key=lambda k: scores[k])
        if pred_base in {"tomato", "broccoli"} and scores.get("red bell pepper", -9.0) >= 2.5 and (
            pred_base == "broccoli" or cur_lo - scores["red bell pepper"] < 2.2
        ):
            return normalize_fn("red bell pepper"), "red bell pepper (verified crop)", True
        if best_c != pred_base and scores[best_c] >= 1.2 and (cur_lo < 1.0 or scores[best_c] >= cur_lo + 1.8):
            return normalize_fn(best_c), f"{best_c} (verified from {pred_base})", True
        if scores[best_c] < -0.5:
            opened = self.open_identify_constrained(pil, normalize_fn=normalize_fn)
            if opened:
                return normalize_fn(opened), f"{opened} (identified crop)", True
            return "unknown food", "Unknown / Unrecognized Food", True
        return predicted_label, predicted_label, False
