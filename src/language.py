"""제목 언어 판별과 ACS 언어 그룹 매핑.

제목 하나의 언어를 다음 순서로 정한다.
1) 한글·가나·한자·아랍 문자처럼 '알파벳(라틴 문자)이 아닌 글자'가 3자 이상이면
   가장 많이 나온 글자 종류(문자 체계)로 언어를 정한다.   예) 한글 → 한국어
2) 알파벳으로만 된 제목은 langdetect 라이브러리로 판별한 뒤 보정 규칙을 적용한다.
   (보정 규칙은 README의 "언어 판별 보정 규칙"에 정리되어 있다)
"""
import re
from pathlib import Path

import pandas as pd
from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 0

ROOT = Path(__file__).resolve().parent.parent      # 프로젝트 폴더
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
CACHE_PATH = PROCESSED_DIR / "title_lang_cache.csv"


# ======================================================================
# 1. 문자 체계로 판별 (한글, 가나, 한자, 아랍 문자 등)
# ======================================================================
# 모든 글자에는 유니코드 번호가 있다. 예) ord("가") == 0xAC00
# 번호가 어느 범위에 있는지로 글자 종류를 알 수 있다.  (이름, 시작 번호, 끝 번호)
SCRIPT_RANGES = [
    ("hangul", 0x1100, 0x11FF), ("hangul", 0x3130, 0x318F), ("hangul", 0xAC00, 0xD7AF),
    ("kana", 0x3040, 0x30FF), ("kana", 0x31F0, 0x31FF), ("kana", 0xFF66, 0xFF9F),
    ("han", 0x3400, 0x4DBF), ("han", 0x4E00, 0x9FFF), ("han", 0xF900, 0xFAFF),
    ("arabic", 0x0600, 0x06FF), ("arabic", 0x0750, 0x077F), ("arabic", 0xFB50, 0xFDFF),
    ("arabic", 0xFE70, 0xFEFF),
    ("cyrillic", 0x0400, 0x052F),
    ("greek", 0x0370, 0x03FF), ("hebrew", 0x0590, 0x05FF), ("armenian", 0x0530, 0x058F),
    ("georgian", 0x10A0, 0x10FF), ("ethiopic", 0x1200, 0x139F), ("thai", 0x0E00, 0x0E7F),
    ("lao", 0x0E80, 0x0EFF), ("khmer", 0x1780, 0x17FF), ("myanmar", 0x1000, 0x109F),
    ("devanagari", 0x0900, 0x097F), ("bengali", 0x0980, 0x09FF), ("gurmukhi", 0x0A00, 0x0A7F),
    ("gujarati", 0x0A80, 0x0AFF), ("oriya", 0x0B00, 0x0B7F), ("tamil", 0x0B80, 0x0BFF),
    ("telugu", 0x0C00, 0x0C7F), ("kannada", 0x0C80, 0x0CFF), ("malayalam", 0x0D00, 0x0D7F),
    ("sinhala", 0x0D80, 0x0DFF),
]

# 문자 체계 → 언어 코드
SCRIPT_TO_LANG = {
    "hangul": "ko", "kana": "ja", "han": "zh", "greek": "el", "hebrew": "he",
    "armenian": "hy", "georgian": "ka", "ethiopic": "am", "thai": "th", "lao": "lo",
    "khmer": "km", "myanmar": "my", "bengali": "bn", "gurmukhi": "pa", "gujarati": "gu",
    "oriya": "or", "tamil": "ta", "telugu": "te", "kannada": "kn", "malayalam": "ml",
    "sinhala": "si", "arabic": "ar", "cyrillic": "ru", "devanagari": "hi",
}

# 여러 언어가 같은 문자를 쓰는 경우 (예: 아랍 문자 = 아랍어·페르시아어·우르두어)
# → 이 문자 체계는 langdetect로 이 후보들 중 하나를 다시 고른다
SCRIPT_REFINE = {
    "arabic": ["ar", "fa", "ur"],
    "cyrillic": ["ru", "uk", "bg", "mk"],
    "devanagari": ["hi", "mr", "ne"],
}

MIN_SCRIPT_CHARS = 3  # 알파벳이 아닌 글자가 이 개수 이상이어야 문자 체계로 판정


def char_script(ch):
    """글자 하나의 문자 체계 이름. 알파벳 등은 'latin', 글자가 아니면(숫자·기호) ''."""
    if not ch.isalpha():
        return ""
    code = ord(ch)                       # 글자의 유니코드 번호
    for name, start, end in SCRIPT_RANGES:
        if start <= code <= end:
            return name
    return "latin"


def count_scripts(title):
    """제목 속 문자 체계별 글자 수.  예) {'hangul': 5, 'latin': 10}"""
    counts = {}
    for ch in title:
        script = char_script(ch)
        if script != "":
            counts[script] = counts.get(script, 0) + 1
    return counts


def detect_by_script(title):
    """알파벳이 아닌 글자가 충분히 있으면 문자 체계로 언어를 정한다. 아니면 None."""
    counts = count_scripts(title)

    # 알파벳(latin)을 뺀 나머지 글자만 모은다
    non_latin = {}
    for script, n in counts.items():
        if script != "latin":
            non_latin[script] = n

    if sum(non_latin.values()) < MIN_SCRIPT_CHARS:
        return None

    # 일본어 제목은 한자와 가나가 섞여 있으므로, 가나가 하나라도 있으면(한글은 없고) 일본어
    if non_latin.get("kana", 0) >= 1 and non_latin.get("hangul", 0) == 0:
        return "ja"

    # 가장 많이 나온 문자 체계 찾기
    best_script = ""
    best_count = 0
    for script, n in non_latin.items():
        if n > best_count:
            best_script = script
            best_count = n
    lang = SCRIPT_TO_LANG[best_script]

    # 같은 문자를 쓰는 언어가 여럿이면 langdetect로 세부 언어를 고른다
    if best_script in SCRIPT_REFINE:
        only_that_script = ""
        for ch in title:
            if char_script(ch) == best_script:
                only_that_script += ch
        try:
            for candidate in detect_langs(only_that_script):   # 확률이 높은 순서
                if candidate.lang in SCRIPT_REFINE[best_script]:
                    return candidate.lang
        except LangDetectException:      # langdetect가 판별에 실패한 경우
            pass
    return lang


# ======================================================================
# 2. 알파벳으로 된 제목 판별 (langdetect + 보정 규칙)
# ======================================================================
# 영어에서 아주 자주 쓰는 단어(기능어). 제목에 있으면 '영어라는 증거'로 본다.
ENGLISH_WORDS = set("""
a an the and or but of to in on at for with from by about into over after before
is are was were be been am do does did have has had will would can could should
i me my we our you your he his she her it its they them their this that these those
what who why how when where which not no yes all new best first last vs
just get got make made makes making like love go going gets ever never more most
""".split())

# 판별 결과로 인정할 알파벳 외국어와, 그 언어에서 자주 쓰는 단어(기능어)
FOREIGN_STOPWORDS = {
    "fr": set("le la les un une des du de et est en au aux pour avec dans sur pas que qui ce cette "
              "je tu il elle nous vous ils mon ma mes son sa ses leur à où être fait très".split()),
    "es": set("el la los las un una unos del de y en por para con que es se lo su sus mi "
              "como pero más muy cuando yo tú él ella nosotros al".split()),
    "pt": set("o a os as um uma do da dos das de e em no na nos nas por para com que é não "
              "meu minha você ele ela".split()),
    "it": set("il lo la gli le un una di del della e è in per con che non sono come mi ti".split()),
    "de": set("der die das ein eine und ist nicht mit von zu den dem des ich du wir auf für".split()),
    "nl": set("de het een en van is niet met op voor ik je wij dat".split()),
    "tl": set("ang ng mga sa si ni na at ay ko mo niya kami tayo".split()),
    "id": set("dan yang di ini itu dengan untuk dari ke tidak aku kamu saya ada".split()),
    "vi": set("và của là có không những một các cho với người".split()),
    "tr": set("ve bir bu için ile da de mi ne çok".split()),
    "pl": set("i w na z się nie jest to że do jak".split()),
    "ro": set("și în la cu pe nu este un o din".split()),
}
# 불어의 j'aime, qu'il, l'homme 에서 잘려 나온 조각도 불어 기능어로 본다
FOREIGN_STOPWORDS["fr"].update(["j", "qu", "l"])

# 영어에도 쓰이는 단어(is, no, in, a, die, son, me 등)는 외국어의 증거로 쓰지 않는다
AMBIGUOUS_WORDS = ENGLISH_WORDS | {"die", "den", "son", "man", "so", "mi", "ti", "tu", "con", "pas", "ma"}
for lang in FOREIGN_STOPWORDS:
    FOREIGN_STOPWORDS[lang] = FOREIGN_STOPWORDS[lang] - AMBIGUOUS_WORDS   # 집합 빼기

MIN_LETTERS = 10   # 글자가 이보다 적으면 판별 불가(unknown)
MIN_WORDS = 2      # 단어가 이보다 적으면 판별 불가(unknown)

# 정규표현식(정해진 모양의 글자를 찾는 도구)
# WORD_RE: '글자'가 연속된 부분(=단어)을 찾는다. 숫자, 밑줄(_), 문장부호, 이모지는 단어에서 빠진다.
WORD_RE = re.compile(r"[^\W\d_]+")
# URL_RE : http://... 또는 www.... 로 시작하는 주소를 찾는다.
URL_RE = re.compile(r"https?://\S+|www\.\S+")


def clean_latin_title(title):
    """URL·해시태그 기호·숫자·이모지·문장부호를 지우고, 단어만 공백으로 이어 소문자로 바꾼다.
    (전부 대문자인 제목은 langdetect가 잘못 판별하기 쉬워서 소문자로 통일)
    예) 'DIY PIZZA 🍕 2018!!' → 'diy pizza'"""
    text = URL_RE.sub(" ", title)          # URL을 공백으로 바꾼다
    words = WORD_RE.findall(text)          # 단어만 리스트로 뽑는다
    return " ".join(words).lower()


def langdetect_candidates(text):
    """langdetect가 추정한 후보 언어와 확률 목록 (확률이 높은 순).
    예) [('fr', 0.86), ('en', 0.14)]   판별에 실패하면 빈 리스트."""
    try:
        results = detect_langs(text)
    except LangDetectException:
        return []
    candidates = []
    for c in results:
        candidates.append((c.lang, c.prob))
    return candidates


def has_foreign_evidence(words, lang, prob):
    """제목을 외국어 lang으로 인정할 근거가 있는지 확인한다.
    인정 조건: 영어와 겹치지 않는 lang의 기능어가
      - 서로 다른 2개 이상 있거나,
      - 1개(2글자 이상)만 있으면, 악센트 문자(é, ñ, ã 등)가 있거나
        langdetect 확률이 0.9 이상이면서 영어 기능어가 없어야 한다.
    반환: (인정하는지 True/False, 찾은 기능어 개수)"""
    if lang not in FOREIGN_STOPWORDS:          # 기능어 목록이 없는 언어는 인정하지 않음
        return False, 0
    stopwords = FOREIGN_STOPWORDS[lang]

    # 제목에 나온 그 언어의 기능어 (집합이므로 중복 없이 셈)
    found = set()
    for w in words:
        if w in stopwords:
            found.add(w)

    # 악센트 문자(é, ñ 처럼 ASCII가 아닌 글자)가 있는지
    has_accent = False
    for w in words:
        for ch in w:
            if not ch.isascii():
                has_accent = True

    # 영어 기능어가 하나도 없는지
    no_english = True
    for w in words:
        if w in ENGLISH_WORDS:
            no_english = False

    if len(found) >= 2:
        return True, len(found)
    if len(found) == 1:
        only_word = list(found)[0]
        # 한 글자 단어(j, e, o)는 이니셜과 헷갈리므로 2글자 이상이어야 함
        if len(only_word) >= 2 and (has_accent or (prob >= 0.9 and no_english)):
            return True, 1
    return False, len(found)


def decide_latin(words, candidates):
    """langdetect 후보에 보정 규칙을 적용해 최종 언어를 고른다.
    ② 후보를 확률 순으로 보면서 영어가 먼저 나오면 영어
    ③ 외국어 후보는 그 언어의 기능어 근거가 있을 때만 인정
       (기능어 목록이 없는 et, so, cy, af, no 등은 대부분 영어 고유명사 제목을 잘못 판별한 것)
    ④ 영어 기능어가 외국어 기능어보다 많으면 영어
    ⑤ 인정되는 후보가 없으면 영어 (영어권 목록에서는 근거 없는 알파벳 제목은 영어일 가능성이 가장 높음)
    반환: (언어 코드, 판정 근거)"""
    n_english = 0
    for w in words:
        if w in ENGLISH_WORDS:
            n_english += 1

    for lang, prob in candidates:
        if lang == "en":
            return "en", "langdetect"
        ok, n_foreign = has_foreign_evidence(words, lang, prob)
        if ok:
            if n_english > n_foreign:
                return "en", "fix_more_english_words"
            return lang, "langdetect+stopwords"
    return "en", "fix_no_foreign_evidence"


def detect_latin(title):
    """알파벳 제목의 언어와 판정 근거를 돌려준다."""
    text = clean_latin_title(title)
    words = text.split()
    n_letters = len(text.replace(" ", ""))      # 공백을 뺀 글자 수
    if n_letters < MIN_LETTERS or len(words) < MIN_WORDS:
        return "unknown", "too_short"            # ① 너무 짧거나 숫자·이모지뿐인 제목
    candidates = langdetect_candidates(text)
    if len(candidates) == 0:
        return "unknown", "langdetect_error"
    return decide_latin(words, candidates)


def detect_title_language(title):
    """제목 하나의 (언어 코드, 판정 근거).   예) ('ko', 'script')"""
    title = str(title)
    lang = detect_by_script(title)
    if lang is not None:
        return lang, "script"
    return detect_latin(title)


# ======================================================================
# 3. 언어 코드 → ACS 언어 그룹
# ======================================================================
# 미국 인구 자료(ACS C16001)는 언어를 12개 그룹으로 묶어서 집계한다.
SPANISH = "Spanish"
FRENCH = "French, Haitian, or Cajun"
GERMANIC = "German or other West Germanic languages"
SLAVIC = "Russian, Polish, or other Slavic languages"
OTHER_INDO_EUROPEAN = "Other Indo-European languages"
KOREAN = "Korean"
CHINESE = "Chinese (incl. Mandarin, Cantonese)"
VIETNAMESE = "Vietnamese"
TAGALOG = "Tagalog (incl. Filipino)"
OTHER_ASIAN = "Other Asian and Pacific Island languages"
ARABIC = "Arabic"
OTHER = "Other and unspecified languages"

ACS_GROUPS = [SPANISH, FRENCH, GERMANIC, SLAVIC, OTHER_INDO_EUROPEAN, KOREAN,
              CHINESE, VIETNAMESE, TAGALOG, OTHER_ASIAN, ARABIC, OTHER]

# 그룹마다 들어가는 언어 코드 (ACS의 분류 방식을 따름)
# - 일본어·태국어·인도네시아어·드라비다어(타밀어 등) → 기타 아시아·태평양어
# - 이탈리아어·포르투갈어·북게르만어(스웨덴어 등)·힌디어·펀자브어·우르두어·페르시아어 → 기타 인도유럽어
# - 히브리어·터키어·헝가리어·스와힐리어·암하라어 등 → 기타 언어
GROUP_LANGS = {
    SPANISH: ["es"],
    FRENCH: ["fr", "ht"],
    GERMANIC: ["de", "nl", "af", "yi"],
    SLAVIC: ["ru", "uk", "bg", "mk", "pl", "cs", "sk", "hr", "sl", "sr"],
    OTHER_INDO_EUROPEAN: ["it", "pt", "ro", "ca", "el", "sq", "lt", "lv", "cy", "ga",
                          "sv", "da", "no", "hy",
                          "hi", "mr", "ne", "pa", "gu", "bn", "or", "si", "ur", "fa"],
    KOREAN: ["ko"],
    CHINESE: ["zh", "zh-cn", "zh-tw"],
    VIETNAMESE: ["vi"],
    TAGALOG: ["tl"],
    OTHER_ASIAN: ["ja", "th", "id", "lo", "km", "my", "ta", "te", "kn", "ml"],
    ARABIC: ["ar"],
    OTHER: ["he", "tr", "hu", "fi", "et", "sw", "so", "am", "ka"],
}

# 위 표를 뒤집어서 '언어 코드 → 그룹' 사전을 만든다.  예) LANG_TO_ACS["fr"] == FRENCH
LANG_TO_ACS = {}
for group, langs in GROUP_LANGS.items():
    for lang in langs:
        LANG_TO_ACS[lang] = group

# 언어 코드 → 한국어 이름 (그래프·데모용)
LANG_NAMES_KO = {
    "en": "영어", "fr": "불어", "es": "스페인어", "pt": "포르투갈어", "it": "이탈리아어",
    "de": "독일어", "nl": "네덜란드어", "tl": "타갈로그어", "id": "인도네시아어",
    "vi": "베트남어", "tr": "터키어", "pl": "폴란드어", "ro": "루마니아어",
    "ko": "한국어", "ja": "일본어", "zh": "중국어", "ar": "아랍어", "fa": "페르시아어",
    "ur": "우르두어", "ru": "러시아어", "uk": "우크라이나어", "bg": "불가리아어",
    "mk": "마케도니아어", "el": "그리스어", "he": "히브리어", "hy": "아르메니아어",
    "ka": "조지아어", "am": "암하라어", "th": "태국어", "lo": "라오어", "km": "크메르어",
    "my": "버마어", "hi": "힌디어", "mr": "마라티어", "ne": "네팔어", "bn": "벵골어",
    "pa": "펀자브어", "gu": "구자라트어", "or": "오리야어", "ta": "타밀어",
    "te": "텔루구어", "kn": "칸나다어", "ml": "말라얄람어", "si": "싱할라어",
    "unknown": "판별 불가",
}

# ACS 그룹 이름 → 한국어 이름
GROUP_NAMES_KO = {
    "English": "영어", SPANISH: "스페인어", FRENCH: "불어·아이티어",
    GERMANIC: "독일어 등 서게르만어",
    SLAVIC: "러시아어 등 슬라브어",
    OTHER_INDO_EUROPEAN: "기타 인도유럽어(힌디·펀자브·우르두 등)",
    KOREAN: "한국어", CHINESE: "중국어",
    VIETNAMESE: "베트남어", TAGALOG: "타갈로그어",
    OTHER_ASIAN: "기타 아시아·태평양어(일본·타밀 등)",
    ARABIC: "아랍어", OTHER: "기타 언어", "Unknown": "판별 불가",
}


def lang_to_group(lang):
    """언어 코드를 ACS 그룹 이름으로. 영어는 'English', 판별 불가는 'Unknown'."""
    if lang == "en":
        return "English"
    if lang == "unknown":
        return "Unknown"
    return LANG_TO_ACS.get(lang, OTHER)       # 표에 없는 언어는 '기타 언어'


def lang_display_name(lang):
    """언어 코드의 한국어 이름. 표에 없으면 코드를 그대로 돌려준다."""
    return LANG_NAMES_KO.get(lang, lang)


# ======================================================================
# 4. 데이터 전체에 적용
# ======================================================================
def detect_many(titles, use_cache=True):
    """여러 제목의 언어를 판별해 표(title, title_lang, lang_rule)로 돌려준다.
    langdetect가 느리기 때문에, 한 번 판별한 결과는 CSV 파일(캐시)에 저장해 두고 다음부터 재사용한다."""
    unique_titles = titles.astype(str).unique()     # 같은 제목은 한 번만 판별

    # 1) 저장해 둔 결과(캐시) 읽기
    if use_cache and CACHE_PATH.exists():
        cache = pd.read_csv(CACHE_PATH, encoding="utf-8-sig", keep_default_na=False)
    else:
        cache = pd.DataFrame(columns=["title", "title_lang", "lang_rule"])

    # 2) 캐시에 없는 제목만 새로 판별
    already_done = set(cache["title"])
    todo = []
    for t in unique_titles:
        if t not in already_done:
            todo.append(t)

    if len(todo) > 0:
        print(f"  언어 판별: 새 제목 {len(todo):,}개 (캐시 {len(unique_titles) - len(todo):,}개 재사용) "
              "— 몇 분 걸릴 수 있음")
        new_rows = []
        for t in todo:
            lang, rule = detect_title_language(t)
            new_rows.append({"title": t, "title_lang": lang, "lang_rule": rule})
        cache = pd.concat([cache, pd.DataFrame(new_rows)], ignore_index=True)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        cache.to_csv(CACHE_PATH, index=False, encoding="utf-8-sig")
    else:
        print(f"  언어 판별: 캐시에서 {len(unique_titles):,}개 제목 결과 사용")
    return cache


def video_titles(df):
    """영상마다 처음 트렌딩에 오른 날의 제목을 대표 제목으로 사용한다.
    (날짜순, 같은 날이면 조회수가 큰 순으로 정렬한 뒤 영상별 첫 행만 남김)"""
    first = df.sort_values(["trending_date", "views"], ascending=[True, False])
    first = first.drop_duplicates("video_id")
    return first[["video_id", "title", "channel_title", "category"]].reset_index(drop=True)


def add_language_columns(videos, use_cache=True):
    """영상 표에 다음 컬럼을 붙인다.
    - title_lang: 언어 코드,  lang_rule: 판정 근거,  lang_group: ACS 그룹
    - is_foreign: 영어가 아닌 언어로 판별됨 (판별 불가는 외국어로 세지 않음)
    - is_french : 불어로 판별됨 (캐나다 공용어이므로 따로 표시)"""
    cache = detect_many(videos["title"], use_cache)
    # 제목으로 결과를 찾아볼 수 있게 '제목 → 값' 대응표를 만든다
    lang_of_title = cache.set_index("title")["title_lang"]
    rule_of_title = cache.set_index("title")["lang_rule"]

    videos = videos.copy()
    titles = videos["title"].astype(str)
    videos["title_lang"] = titles.map(lang_of_title)
    videos["lang_rule"] = titles.map(rule_of_title)
    videos["lang_group"] = videos["title_lang"].map(lang_to_group)
    videos["is_foreign"] = ~videos["title_lang"].isin(["en", "unknown"])   # ~ 는 True/False 뒤집기
    videos["is_french"] = videos["title_lang"] == "fr"
    return videos


# ======================================================================
# 5. 판별 정확도 검증용 표본
# ======================================================================
def make_validation_sample(videos, country, n=100, seed=2024):
    """무작위 n개 영상의 판별 결과와 빈 manual_label 컬럼을 CSV로 저장한다.
    이미 손으로 라벨을 채운 파일이 있으면 덮어쓰지 않는다."""
    path = RESULTS_DIR / f"lang_sample_{country}.csv"
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
        if "manual_label" in old.columns:
            labels = old["manual_label"].astype(str).str.strip()
            if (labels != "").any():               # 하나라도 채워져 있으면
                print(f"  {path.name}: 이미 라벨이 채워져 있어 덮어쓰지 않음")
                return path

    sample = videos.sample(n=n, random_state=seed)
    sample = sample[["video_id", "title", "title_lang", "lang_group", "is_foreign"]].copy()
    sample["manual_label"] = ""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  정확도 검증 표본 저장 → results/{path.name} (manual_label을 직접 채우세요)")
    return path


def evaluate_accuracy(path):
    """manual_label을 채운 표본 파일로 정확도를 계산한다.
    manual_label에는 언어 코드(en, fr, ko, unknown 등)를 적는다.
    반환: 언어 코드 일치율, 외국어 여부 일치율, 외국어 판정의 정밀도·재현율 (라벨이 없으면 None)"""
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    df["manual_label"] = df["manual_label"].str.strip().str.lower()
    df = df[df["manual_label"] != ""]              # 라벨을 채운 행만
    if len(df) == 0:
        return None

    pred_foreign = ~df["title_lang"].isin(["en", "unknown"])     # 프로그램이 외국어라고 함
    true_foreign = ~df["manual_label"].isin(["en", "unknown"])   # 사람이 외국어라고 함
    both = int((pred_foreign & true_foreign).sum())              # 둘 다 외국어라고 함

    if pred_foreign.sum() > 0:
        precision = both / pred_foreign.sum()    # 외국어라고 한 것 중 맞은 비율
    else:
        precision = float("nan")
    if true_foreign.sum() > 0:
        recall = both / true_foreign.sum()       # 실제 외국어 중 찾아낸 비율
    else:
        recall = float("nan")

    return {
        "file": Path(path).name,
        "n_labeled": len(df),
        "lang_accuracy": float((df["title_lang"] == df["manual_label"]).mean()),
        "foreign_accuracy": float((pred_foreign == true_foreign).mean()),
        "foreign_precision": precision,
        "foreign_recall": recall,
    }


# 이 파일을 직접 실행하면 (python -m src.language) 예시 제목 몇 개를 판별해 본다
if __name__ == "__main__":
    examples = ["BTS (방탄소년단) 'FAKE LOVE' Official MV", "Nintendo Labo",
                "DIY DOUBLE DEEP FRIED PIZZA 🍕", "Et Si Harry Potter Avait Été à Serpentard ?",
                "Polar bear cub audio", "世界で一番切れるパスタの包丁を作りたい！",
                "Gerald Green Hits The Unbelievable Game Winner VS Suns！"]
    for t in examples:
        lang, rule = detect_title_language(t)
        print(f"{lang:8s} {rule:24s} {lang_to_group(lang):45s} {t}")
