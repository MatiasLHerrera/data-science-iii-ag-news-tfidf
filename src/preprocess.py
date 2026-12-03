"""Pipeline de limpieza y normalizacion de texto para AG News.

Pasos:
1. Se reparan los escapes del corpus original (barras invertidas).
2. Se eliminan tags HTML, URLs y correos electronicos con Regex.
3. Se normalizan las siglas de Estados Unidos (US / U.S. -> USA) antes de
   pasar a minusculas, para no perder la entidad.
4. Se conservan solo letras, digitos y apostrofes; se pasa a minusculas.
5. Se lematiza con SpaCy (``en_core_web_sm``), descartando puntuacion,
   espacios y tokens de un solo caracter.
6. Opcionalmente se eliminan stop-words, pero se preservan las negaciones
   (incluida la contraccion ``n't``) porque cambian el sentido de una noticia.
"""
from __future__ import annotations

import html
import re
from collections import Counter

import spacy

# Negaciones que NO se eliminan aunque SpaCy las marque como stop-word.
NEGATIONS = {
    "no", "not", "nor", "never", "none", "nobody", "nothing", "neither",
    "nowhere", "cannot", "n't", "without",
}

# Ruido propio de AG News: agencias, anotaciones bursatiles y entidades HTML
# mal formadas. Se eliminan antes de contar palabras y N-gramas.
NOISE_TOKENS = {
    "quot", "nbsp", "amp", "lt", "gt", "ap", "afp", "reuters", "reuter", "com", "hellip", "cp",
}

_NOISE_PATTERNS = [
    re.compile(r"\((?:ap|afp|reuters)\)", flags=re.IGNORECASE),
    re.compile(r"\b(?:ap|afp|reuters)\s*[-:]\s*", flags=re.IGNORECASE),
    re.compile(r"\([^()]{0,100}:\s*(?:quote|chart)(?:,\s*(?:profile|chart|research))*\)",
               flags=re.IGNORECASE),
    re.compile(r"\b(?:newsfactor|washington\s+post|york\s+investor)\b", flags=re.IGNORECASE),
    re.compile(r"\bcanadian\s+press\b", flags=re.IGNORECASE),
    re.compile(r"#\d+;"),          # entidades numericas sin "&"
]

_NLP = None

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_EMAIL_RE = re.compile(r"\S+@\S+")
# Solo mayusculas: "US"/"U.S." son el pais; "us" minuscula es pronombre.
_USA_RE = re.compile(r"\bU\.S\.A?\.?|\bUS\b")
_DOMAIN_RE = re.compile(r"\b(?:[a-z0-9-]+\.)+(?:com|org|net|gov|edu|co|uk|info|biz)\b",
                        flags=re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_NOISE_RE = re.compile(r"[^A-Za-z0-9'\s]")
_SPACES_RE = re.compile(r"\s+")


def get_nlp():
    """Carga (una sola vez) el modelo de SpaCy sin parser ni NER."""
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm", disable=["parser", "ner", "textcat"])
    return _NLP


def clean_text(text: str) -> str:
    """Limpieza Regex previa a la lematizacion."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = text.replace("\\", " ")          # escapes del CSV original
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _DOMAIN_RE.sub(" ", text)
    text = _USA_RE.sub(" USA ", text)
    for pattern in _NOISE_PATTERNS:
        text = pattern.sub(" ", text)
    text = _NOISE_RE.sub(" ", text)
    text = _SPACES_RE.sub(" ", text).strip().lower()
    return text


def _keep_token(token, remove_stopwords: bool, keep_negations: bool) -> bool:
    lower = token.lower_
    # "n't" no es alfanumerico, pero es una negacion y debe conservarse.
    if lower in NEGATIONS:
        return True
    if token.is_space or token.is_punct or not token.is_alpha:
        return False
    if lower in NOISE_TOKENS:
        return False
    if len(lower) < 2:
        return False
    if remove_stopwords and token.is_stop:
        if not (keep_negations and lower in NEGATIONS):
            return False
    return True


def preprocess_corpus(texts, remove_stopwords: bool = True, keep_negations: bool = True,
                      batch_size: int = 512, return_all_tokens: bool = False):
    """Lematiza una lista de documentos.

    Devuelve una lista de strings listos para el vectorizador. Si
    ``return_all_tokens`` es True, devuelve ademas un ``Counter`` con todas las
    palabras lematizadas (incluidas stop-words) para el diagnostico del EDA.
    """
    nlp = get_nlp()
    cleaned = [clean_text(t) for t in texts]
    docs_clean = []
    all_tokens = Counter()

    for doc in nlp.pipe(cleaned, batch_size=batch_size):
        tokens = []
        prev_all = prev_model = None
        for token in doc:
            if not _keep_token(token, remove_stopwords=False, keep_negations=keep_negations):
                continue
            lemma = token.lemma_.lower()
            if lemma in {"n't", "not", "cannot"}:
                lemma = "not"                # normaliza todas las negaciones
            if lemma != prev_all:            # colapsa repeticiones consecutivas
                if return_all_tokens:
                    all_tokens[lemma] += 1
                prev_all = lemma
            if _keep_token(token, remove_stopwords, keep_negations):
                if lemma != prev_model:
                    tokens.append(lemma)
                    prev_model = lemma
        docs_clean.append(" ".join(tokens))

    if return_all_tokens:
        return docs_clean, all_tokens
    return docs_clean


def preprocess_text(text: str, remove_stopwords: bool = True,
                    keep_negations: bool = True) -> str:
    """Version de una sola noticia, util para inferencia."""
    return preprocess_corpus([text], remove_stopwords=remove_stopwords,
                             keep_negations=keep_negations)[0]


if __name__ == "__main__":
    ejemplo = (
        "<p>Wall St. Bears Claw Back Into the Black (Reuters).</p> "
        "Short-sellers are NOT seeing red: https://example.com"
    )
    print(clean_text(ejemplo))
    print(preprocess_text(ejemplo))



