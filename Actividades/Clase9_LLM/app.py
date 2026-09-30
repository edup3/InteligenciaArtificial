"""
Laboratorio LLM — Streamlit
Ejecutar desde esta carpeta:

    pip install -r requirements.txt
    streamlit run app.py

API keys (sidebar): Groq para modelos GPT-OSS y Hugging Face para embeddings.
"""

from __future__ import annotations

import colorsys
import hashlib
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import tiktoken
from groq import Groq
from huggingface_hub import InferenceClient

st.set_page_config(
    page_title="Laboratorio LLM",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

GPT_GROQ_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]

EXTRA_GROQ_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct",
]

EMBEDDING_MODELS = {
    "MiniLM L6 (inglés, rápido)": "sentence-transformers/all-MiniLM-L6-v2",
    "MPNet Base (inglés, calidad)": "sentence-transformers/all-mpnet-base-v2",
    "BGE Small EN": "BAAI/bge-small-en-v1.5",
    "E5 Small multilingual": "intfloat/multilingual-e5-small",
    "MiniLM multilingual": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}

TOKENIZER_OPTIONS = {
    "tiktoken · cl100k_base (GPT-3.5 / GPT-4)": ("tiktoken", "cl100k_base"),
    "tiktoken · o200k_base (GPT-4o / GPT-4.1)": ("tiktoken", "o200k_base"),
    "tiktoken · p50k_base (Codex / Davinci)": ("tiktoken", "p50k_base"),
    "tiktoken · r50k_base (GPT-3)": ("tiktoken", "r50k_base"),
    "Hugging Face · GPT-2": ("hf", "gpt2"),
    "Hugging Face · BERT base uncased": ("hf", "bert-base-uncased"),
    "Hugging Face · RoBERTa base": ("hf", "roberta-base"),
    "Hugging Face · DistilBERT": ("hf", "distilbert-base-uncased"),
}


def token_color(token_id: int) -> str:
    digest = hashlib.md5(str(token_id).encode()).hexdigest()
    hue = int(digest[:2], 16) / 255.0
    sat = 0.55 + (int(digest[2:4], 16) / 255.0) * 0.25
    lig = 0.42 + (int(digest[4:6], 16) / 255.0) * 0.12
    r, g, b = colorsys.hls_to_rgb(hue, lig, sat)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def contrast_text(hex_color: str) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    return "#111111" if luminance > 0.62 else "#FFFFFF"


@st.cache_resource(show_spinner=False)
def get_tiktoken_encoding(name: str):
    return tiktoken.get_encoding(name)


@st.cache_resource(show_spinner=True)
def get_hf_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, use_fast=True)


def tokenize_text(kind: str, name: str, text: str) -> tuple[list[int], list[str]]:
    if kind == "tiktoken":
        enc = get_tiktoken_encoding(name)
        ids = enc.encode(text)
        pieces = [enc.decode_single_token_bytes(i).decode("utf-8", errors="replace") for i in ids]
        return ids, pieces

    tokenizer = get_hf_tokenizer(name)
    encoded = tokenizer(text, add_special_tokens=True, return_offsets_mapping=False)
    ids = list(encoded["input_ids"])
    pieces = tokenizer.convert_ids_to_tokens(ids)
    return ids, pieces


def tokens_to_html(ids: list[int], pieces: list[str]) -> str:
    chips = []
    for token_id, piece in zip(ids, pieces):
        visible = piece.replace(" ", "·").replace("\n", "↵").replace("Ġ", "·").replace("</w>", "")
        bg = token_color(token_id)
        fg = contrast_text(bg)
        chips.append(
            f'<span title="ID {token_id}" style="display:inline-block;margin:3px 4px;'
            f"padding:4px 8px;border-radius:8px;background:{bg};color:{fg};"
            f'font-family:ui-monospace,Consolas,monospace;font-size:0.92rem;">'
            f"{visible}<sup style='opacity:0.85;margin-left:4px;font-size:0.7rem'>{token_id}</sup></span>"
        )
    return (
        "<div style='line-height:2.2;background:#12141c;padding:14px 16px;"
        "border-radius:12px;border:1px solid #2a2e3d'>"
        + "".join(chips)
        + "</div>"
    )


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def to_vector(raw: Any) -> np.ndarray:
    arr = np.array(raw, dtype=np.float32)
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim == 2:
        return arr.mean(axis=0)
    if arr.ndim == 3:
        return arr.mean(axis=(0, 1))
    return arr.astype(np.float32)


def groq_client() -> Groq | None:
    key = st.session_state.get("groq_api_key", "").strip()
    if not key:
        return None
    return Groq(api_key=key)


def hf_client() -> InferenceClient | None:
    key = st.session_state.get("hf_api_key", "").strip()
    if not key:
        return None
    return InferenceClient(token=key, timeout=90)


def embed_sentence(text: str, model_id: str) -> np.ndarray:
    client = hf_client()
    if client is None:
        raise RuntimeError("Falta el token de Hugging Face.")
    raw = client.feature_extraction(text, model=model_id)
    return to_vector(raw)


def list_groq_models(client: Groq) -> list[str]:
    try:
        models = client.models.list()
        ids = sorted(m.id for m in models.data)
        preferred = [m for m in GPT_GROQ_MODELS if m in ids]
        extras = [m for m in EXTRA_GROQ_MODELS if m in ids]
        rest = [m for m in ids if m not in preferred + extras and "whisper" not in m.lower()]
        return preferred + extras + rest
    except Exception:
        return GPT_GROQ_MODELS + EXTRA_GROQ_MODELS


def sidebar_api() -> None:
    st.sidebar.markdown("## 🔑 APIs")
    st.sidebar.caption("La plataforma solo usa las claves en esta sesión. No se guardan en disco.")

    st.session_state.groq_api_key = st.sidebar.text_input(
        "Groq API key",
        value=st.session_state.get("groq_api_key", ""),
        type="password",
        placeholder="gsk_...",
        help="https://console.groq.com/keys — modelos GPT-OSS y generación.",
    )
    st.session_state.hf_api_key = st.sidebar.text_input(
        "Hugging Face token",
        value=st.session_state.get("hf_api_key", ""),
        type="password",
        placeholder="hf_...",
        help="https://huggingface.co/settings/tokens — embeddings (Inference API).",
    )

    col_a, col_b = st.sidebar.columns(2)
    with col_a:
        if st.button("Probar Groq", use_container_width=True):
            client = groq_client()
            if client is None:
                st.sidebar.error("Pega una key de Groq.")
            else:
                try:
                    names = list_groq_models(client)
                    st.sidebar.success(f"Groq OK · {len(names)} modelos")
                except Exception as exc:
                    st.sidebar.error(f"Groq: {exc}")
    with col_b:
        if st.button("Probar HF", use_container_width=True):
            client = hf_client()
            if client is None:
                st.sidebar.error("Pega un token de Hugging Face.")
            else:
                try:
                    vec = embed_sentence("hola", EMBEDDING_MODELS["MiniLM L6 (inglés, rápido)"])
                    st.sidebar.success(f"HF OK · dim {vec.size}")
                except Exception as exc:
                    st.sidebar.error(f"HF: {exc}")

    st.sidebar.divider()
    st.sidebar.markdown(
        """
**Qué hace cada API**
- **Groq:** chat y generación con GPT-OSS (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`).
- **Hugging Face:** embeddings para similitud de coseno.
- **Tokenización:** local (`tiktoken` + tokenizers de HF).
        """
    )


def page_header() -> None:
    st.markdown(
        """
        <div style="padding:8px 0 18px 0">
          <h1 style="margin:0;font-size:2.1rem">Laboratorio LLM</h1>
          <p style="margin:6px 0 0 0;opacity:0.8">
            Tokenización coloreada · embeddings · similitud de coseno · generación con GPT en Groq
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def tab_tokenization() -> None:
    st.subheader("Tokenización con ID y color")
    st.caption(
        "Cada token tiene un color derivado de su ID. El mismo ID siempre se pinta igual, "
        "así puedes comparar cómo parte el texto cada modelo."
    )

    col_cfg, col_text = st.columns([1, 2])
    with col_cfg:
        tok_label = st.selectbox("Modelo de tokenización", list(TOKENIZER_OPTIONS.keys()))
        kind, name = TOKENIZER_OPTIONS[tok_label]
        compare = st.checkbox("Comparar con un segundo modelo")
        tok_label_b = None
        if compare:
            tok_label_b = st.selectbox(
                "Segundo modelo",
                [k for k in TOKENIZER_OPTIONS if k != tok_label],
            )
    with col_text:
        text = st.text_area(
            "Texto",
            height=160,
            value="La inteligencia artificial aprende representaciones: tokens, embeddings y políticas de generación.",
        )

    if not text.strip():
        st.info("Escribe un texto para tokenizar.")
        return

    def render_one(label: str, kind_: str, name_: str) -> None:
        try:
            ids, pieces = tokenize_text(kind_, name_, text)
        except Exception as exc:
            st.error(f"No se pudo cargar {label}: {exc}")
            return
        st.markdown(f"**{label}** · `{len(ids)}` tokens")
        st.markdown(tokens_to_html(ids, pieces), unsafe_allow_html=True)
        df = pd.DataFrame(
            {
                "posición": list(range(len(ids))),
                "token": pieces,
                "token_id": ids,
                "color": [token_color(i) for i in ids],
            }
        )
        st.dataframe(df[["posición", "token", "token_id"]], use_container_width=True, hide_index=True)

    render_one(tok_label, kind, name)
    if compare and tok_label_b:
        st.divider()
        kind_b, name_b = TOKENIZER_OPTIONS[tok_label_b]
        render_one(tok_label_b, kind_b, name_b)


def tab_embeddings() -> None:
    st.subheader("Embeddings y similitud de coseno")
    st.caption(
        "Cada frase se convierte en un vector. La similitud de coseno vale 1 si apuntan igual, "
        "0 si son ortogonales y -1 si son opuestas."
    )

    if not st.session_state.get("hf_api_key", "").strip():
        st.warning("Pega un token de Hugging Face en la barra lateral para calcular embeddings.")
        return

    model_label = st.selectbox("Modelo de embedding", list(EMBEDDING_MODELS.keys()))
    model_id = EMBEDDING_MODELS[model_label]
    st.code(model_id, language="text")

    default = (
        "El gato se sentó en la alfombra.\n"
        "Un felino descansó sobre el tapete.\n"
        "La bolsa de valores subió tres puntos.\n"
        "Los mercados financieros cerraron al alza."
    )
    raw = st.text_area("Una frase por línea", value=default, height=180)
    phrases = [p.strip() for p in raw.splitlines() if p.strip()]

    if st.button("Calcular embeddings y similitud", type="primary"):
        if len(phrases) < 2:
            st.error("Necesitas al menos dos frases.")
            return
        vectors = []
        progress = st.progress(0.0, text="Consultando Hugging Face…")
        try:
            for i, phrase in enumerate(phrases):
                vectors.append(embed_sentence(phrase, model_id))
                progress.progress((i + 1) / len(phrases), text=f"Embedding {i + 1}/{len(phrases)}")
        except Exception as exc:
            progress.empty()
            st.error(f"Error de embeddings: {exc}")
            return
        progress.empty()

        mat = np.vstack(vectors)
        n = len(phrases)
        sim = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                sim[i, j] = cosine_similarity(mat[i], mat[j])

        labels = [f"{i + 1}. {p[:42]}{'…' if len(p) > 42 else ''}" for i, p in enumerate(phrases)]
        fig = px.imshow(
            sim,
            x=labels,
            y=labels,
            color_continuous_scale="Viridis",
            zmin=-1,
            zmax=1,
            aspect="auto",
            text_auto=".3f",
        )
        fig.update_layout(
            title=f"Similitud de coseno · {model_label}",
            height=max(420, 90 * n),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#E8E6F0",
        )
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            a = st.selectbox("Frase A", phrases, index=0, key="cos_a")
        with c2:
            b = st.selectbox("Frase B", phrases, index=min(1, len(phrases) - 1), key="cos_b")
        ia, ib = phrases.index(a), phrases.index(b)
        score = float(sim[ia, ib])
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=score,
                title={"text": "cos(A, B)"},
                gauge={
                    "axis": {"range": [-1, 1]},
                    "bar": {"color": "#A78BFA"},
                    "steps": [
                        {"range": [-1, 0], "color": "#3f2a2a"},
                        {"range": [0, 0.5], "color": "#2a3340"},
                        {"range": [0.5, 1], "color": "#243a32"},
                    ],
                },
            )
        )
        gauge.update_layout(height=260, paper_bgcolor="rgba(0,0,0,0)", font_color="#E8E6F0")
        st.plotly_chart(gauge, use_container_width=True)

        preview = pd.DataFrame(mat[:, : min(12, mat.shape[1])], index=labels)
        preview.columns = [f"d{i}" for i in range(preview.shape[1])]
        st.caption(f"Dimensión completa: {mat.shape[1]} · se muestran las primeras componentes")
        st.dataframe(preview, use_container_width=True)


def tab_generation() -> None:
    st.subheader("Generación de texto (GPT en Groq)")
    st.caption(
        "Los modelos GPT de Groq son open-weight de OpenAI: `openai/gpt-oss-20b` y `openai/gpt-oss-120b`. "
        "Ajusta temperatura, top-p, penalizaciones y tokens máximos."
    )

    client = groq_client()
    if client is None:
        st.warning("Pega una Groq API key en la barra lateral.")
        return

    available = list_groq_models(client)
    gpt_first = [m for m in available if m in GPT_GROQ_MODELS] or GPT_GROQ_MODELS
    rest = [m for m in available if m not in gpt_first]
    model = st.selectbox("Modelo", gpt_first + rest, index=0)

    col_p, col_h = st.columns([2, 1])
    with col_p:
        prompt = st.text_area(
            "Prompt",
            height=180,
            value="Explica en tres viñetas qué es un embedding y para qué sirve la similitud de coseno.",
        )
    with col_h:
        system = st.text_area(
            "System prompt",
            height=180,
            value="Eres un tutor de IA. Responde en español, con precisión y sin relleno.",
        )

    st.markdown("##### Parámetros de muestreo")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        temperature = st.slider("temperature", 0.0, 2.0, 0.7, 0.05)
    with p2:
        top_p = st.slider("top_p", 0.0, 1.0, 1.0, 0.01)
    with p3:
        max_tokens = st.slider("max_tokens", 16, 2048, 400, 16)
    with p4:
        seed = st.number_input("seed (opcional)", min_value=0, value=0, step=1)

    p5, p6, p7 = st.columns(3)
    with p5:
        frequency_penalty = st.slider("frequency_penalty", -2.0, 2.0, 0.0, 0.1)
    with p6:
        presence_penalty = st.slider("presence_penalty", -2.0, 2.0, 0.0, 0.1)
    with p7:
        stream = st.checkbox("Streaming", value=True)

    st.caption(
        "**temperature** controla aleatoriedad · **top_p** recorta el núcleo de probabilidad · "
        "**frequency_penalty** reduce repeticiones · **presence_penalty** empuja temas nuevos."
    )

    if st.button("Generar", type="primary"):
        if not prompt.strip():
            st.error("Escribe un prompt.")
            return
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "stream": stream,
        }
        if seed:
            kwargs["seed"] = int(seed)

        placeholder = st.empty()
        try:
            completion = client.chat.completions.create(**kwargs)
            if stream:
                chunks: list[str] = []
                for event in completion:
                    delta = event.choices[0].delta.content or ""
                    chunks.append(delta)
                    placeholder.markdown("".join(chunks))
                text = "".join(chunks)
            else:
                text = completion.choices[0].message.content or ""
                placeholder.markdown(text)

            usage = None if stream else getattr(completion, "usage", None)
            if usage is not None:
                st.caption(
                    f"Tokens prompt: {usage.prompt_tokens} · "
                    f"completados: {usage.completion_tokens} · total: {usage.total_tokens}"
                )
            st.session_state["last_generation"] = text
        except Exception as exc:
            st.error(f"Groq: {exc}")


def tab_compare_params() -> None:
    st.subheader("Comparar parámetros")
    st.caption("Misma prompt, dos configuraciones. Útil para ver el efecto de temperature y top_p.")

    client = groq_client()
    if client is None:
        st.warning("Pega una Groq API key en la barra lateral.")
        return

    model = st.selectbox("Modelo GPT Groq", GPT_GROQ_MODELS, key="cmp_model")
    prompt = st.text_area(
        "Prompt compartido",
        value="Escribe un microcuento de 4 líneas sobre un robot que colecciona tokens.",
        key="cmp_prompt",
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Configuración A**")
        t_a = st.slider("temperature A", 0.0, 2.0, 0.2, 0.05, key="ta")
        p_a = st.slider("top_p A", 0.05, 1.0, 0.9, 0.05, key="pa")
        m_a = st.slider("max_tokens A", 32, 512, 180, 16, key="ma")
    with right:
        st.markdown("**Configuración B**")
        t_b = st.slider("temperature B", 0.0, 2.0, 1.3, 0.05, key="tb")
        p_b = st.slider("top_p B", 0.05, 1.0, 0.95, 0.05, key="pb")
        m_b = st.slider("max_tokens B", 32, 512, 180, 16, key="mb")

    if st.button("Generar A y B", type="primary"):
        def run(temp: float, top_p: float, max_tok: int) -> str:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
                top_p=top_p,
                max_tokens=max_tok,
            )
            return resp.choices[0].message.content or ""

        with st.spinner("Llamando a Groq…"):
            try:
                out_a = run(t_a, p_a, m_a)
                out_b = run(t_b, p_b, m_b)
            except Exception as exc:
                st.error(f"Groq: {exc}")
                return
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"#### A · T={t_a} · p={p_a}")
            st.write(out_a)
        with c2:
            st.markdown(f"#### B · T={t_b} · p={p_b}")
            st.write(out_b)


def main() -> None:
    sidebar_api()
    page_header()
    tabs = st.tabs(
        [
            "1 · Tokenización",
            "2 · Embeddings y coseno",
            "3 · Generar texto",
            "4 · Comparar parámetros",
        ]
    )
    with tabs[0]:
        tab_tokenization()
    with tabs[1]:
        tab_embeddings()
    with tabs[2]:
        tab_generation()
    with tabs[3]:
        tab_compare_params()


if __name__ == "__main__":
    main()
