from dataclasses import dataclass
from typing import List, Optional
import math
from wordfreq import zipf_frequency


_LATIN = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") # латинские буквы
_EXTRAS = set("ёЁ") # явное добавление ё/Ё


def _class_of(ch: str) -> str:
    """Грубая классификация символа: цифра/латиница/кириллица/что то еще?."""
    if not ch:
        return "o"
    if ch.isdigit():
        return "d"
    if ch in _LATIN:
        return "lat"
    # Базовый кириллический блок + явное ё/Ё
    if "\u0400" <= ch <= "\u04FF" or ch in _EXTRAS:
        return "cyr"
    return "o"

@dataclass
class SegmentResult:
    text: str # восстановленный текст с пробелами
    space_positions: List[int]  # индексы, ПЕРЕД которыми вставлен пробел (0-based)
    tokens: List[str] # список токенов
    score: float # итоговая стоимость разбиения (чем меньше, тем лучше)


class WordSegmenter:
    def __init__(
        self,
        lang: str = "ru",
        max_token_len: int = 32, # максимальная длина токена
        unknown_penalty_per_char: float = 1.75, # штраф за неизвестный токен (за символ)
        digit_token_cost: float = 0.6,  # стоимость токена, состоящего из одних цифр
        hyphen_bonus: float = -0.25, # лёгкий бонус за наличие дефиса в токене
        boundary_bonus: float = 1.2,      # бонус за разрыв по границе классов (цифра/буква, лат/кир)
        short_token_penalty: float = 1.0, # штраф за односимвольные токены (кроме allowlist)
        allow_singletons: Optional[List[str]] = None,
        unit_bonus: float = 0.8,          # бонус за шаблон ЧИСЛО + ЕДИНИЦА
        case_insensitive: bool = True, # не учитывать регистр
    ):
        self.unit_bonus = unit_bonus
        self.lang = lang
        self.max_token_len = max_token_len
        self.unknown_penalty_per_char = unknown_penalty_per_char
        self.digit_token_cost = digit_token_cost
        self.hyphen_bonus = hyphen_bonus
        self.boundary_bonus = boundary_bonus
        self.short_token_penalty = short_token_penalty
        self.case_insensitive = case_insensitive

        # короткие служебные слова (предлоги, частицы и все такое)
        self.allow_singletons = set(
            (allow_singletons or ["в", "к", "с", "и", "а", "о", "у", "я", "по", "на", "из", "от", "до", "за", "но"])
        )
        # частые единицы после числа (что в теории может помочь сегментации)
        self.units = set(
            [
                "см", "мм", "м", "м2", "м3", "кв", "квм", "кв.метров",
                "л", "мл", "кг", "г", "шт",
                "дюймов", "дюйм",
                "ммр", "гб", "gb", "тб", "tb",
                "hz", "гц",
                "год", "лет", "месяцев", "мес",
                "ч", "час", "мин", "минут",
                "руб",
            ]
        )

    @staticmethod
    def _zipf_to_cost(z: float) -> float:
        return max(0.0, 7.0 - z) # приводим Zipf к стоимости (чем чаще слово, тем меньше стоимость)

    def _require_wordfreq(self):
        if zipf_frequency is None:
            raise RuntimeError(
                "wordfreq требуется для WordSegmenter. Установите: pip install wordfreq"
            )
    # стоимость нечислового токена
    def _word_cost(self, token: str) -> float: 
        self._require_wordfreq()
        if not token:
            return 1e9
        t = token.lower() if self.case_insensitive else token
        z = zipf_frequency(t, self.lang)  # 0.0 для OOV
        if z > 0:
            cost = self._zipf_to_cost(z)
        else:
            # неизвестные токены штрафуем по длине
            cost = self.unknown_penalty_per_char * len(token)

        # штраф за односимвольные токены (если не в списке)
        if len(token) == 1 and t not in self.allow_singletons:
            cost += self.short_token_penalty

        # лёгкий бонус за наличие дефиса
        if "-" in token:
            cost += self.hyphen_bonus

        return cost

    # стоимость токена, состоящего из одних цифр
    def _digit_cost(self, token: str) -> float:
        return self.digit_token_cost

    #основной метод сегментации
    def segment(self, text: str) -> SegmentResult:
        """Разбивает слитный текст на слова (дим.программирование + частотные стоимости)."""
        if not text:
            return SegmentResult(text="", space_positions=[], tokens=[], score=0.0)

        self._require_wordfreq()

        n = len(text)
        best_cost = [math.inf] * (n + 1)
        backptr = [-1] * (n + 1)
        tok_at: List[Optional[str]] = [None] * (n + 1)
        best_cost[0] = 0.0

        # предрасчёт подряд идущих цифр, токенизируем их целиком
        digit_runs = set()
        i = 0
        while i < n:
            if text[i].isdigit():
                j = i + 1
                while j < n and text[j].isdigit():
                    j += 1
                digit_runs.add((i, j))
                i = j
            else:
                i += 1

        for i in range(1, n + 1):
            start_lo = max(0, i - self.max_token_len)
            for j in range(start_lo, i):
                cand = text[j:i]

                # базовая стоимость токена
                if (j, i) in digit_runs:
                    tok_cost = self._digit_cost(cand)
                else:
                    tok_cost = self._word_cost(cand)

                # бонус за границу классов в позиции j (буква-цифра, латиница-кириллица)
                boundary_adj = 0.0
                if j > 0:
                    left_c = _class_of(text[j - 1])
                    right_c = _class_of(text[j])
                    if left_c != right_c:
                        boundary_adj -= self.boundary_bonus

                # число + единица измерения (…N[единица])
                if j > 0 and text[j - 1].isdigit() and cand.lower() in self.units:
                    boundary_adj -= self.unit_bonus

                total = best_cost[j] + tok_cost + boundary_adj
                if total < best_cost[i]:
                    best_cost[i] = total
                    backptr[i] = j
                    tok_at[i] = cand

        # восстановление
        if math.isinf(best_cost[n]):
            # fallback: путь не найден — вернуть всё одной "словоформой"
            return SegmentResult(text=text, space_positions=[], tokens=[text], score=float("inf"))

        out_tokens: List[str] = []
        k = n
        while k > 0 and backptr[k] != -1:
            out_tokens.append(tok_at[k])  # type: ignore[arg-type]
            k = backptr[k]
        out_tokens.reverse()

        # позиции пробелов (индексы в исходной строке, ПЕРЕД которыми ставим пробел)
        space_positions: List[int] = []
        acc = 0
        for t in out_tokens[:-1]:
            acc += len(t)
            space_positions.append(acc)

        return SegmentResult(" ".join(out_tokens), space_positions, out_tokens, best_cost[n])
