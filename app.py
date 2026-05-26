import streamlit as st
import os
import tempfile
from google.genai import Client
from google.genai.types import Content, Part

API_KEY = os.getenv("GOOGLE_API_KEY")

from search import obtener_contexto_formateado

@st.cache_data
def get_contexto(query):
    return obtener_contexto_formateado(query)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "input_key" not in st.session_state:
    st.session_state.input_key = 0
if "audio_key" not in st.session_state:
    st.session_state.audio_key = 0


def transcribir_audio(client, file_uri):
    response = client.models.generate_content(
        model="gemini-3-flash-live",
        contents=[
            Content(role="user", parts=[
                Part(text="Transcribe exactamente lo que se dice en este audio. Solo devuelve la transcripción, sin explicaciones ni traducciones adicionales."),
                Part(file_data={"file_uri": file_uri})
            ])
        ]
    )
    return response.text.strip()


def consultar_gemini(user_query):
    contexto = get_contexto(user_query)

    historial = ""
    for msg in st.session_state.chat_history[:-1]:
        rol = "Usuario" if msg["role"] == "user" else "Asistente"
        historial += f"{rol}: {msg['content']}\n"

    prompt_sistema = """Eres un asistente de matemáticas especializado en cálculo.
Responde ÚNICAMENTE basándote en el contexto proporcionado de los libros de cálculo.
Si la información no está en el contexto, responde que no tienes esa información en los libros.
NO inventes información. Sé preciso y cites dónde encontraste la respuesta si es posible."""

    prompt_final = f"""{prompt_sistema}

Historial de la conversación:
{historial}

Contexto de los libros de cálculo:
{contexto}

Pregunta actual del usuario: {user_query}

Respuesta:"""

    client = Client(api_key=API_KEY)
    with st.spinner("Buscando en libros y respondiendo..."):
        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=[Content(role="user", parts=[Part(text=prompt_final)])]
        )
    return response.text


def mostrar_chat():
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            content = msg.get("display_content", msg.get("content", ""))
            st.markdown(
                f"""
                <div style="display: flex; justify-content: flex-end; margin: 10px 0;">
                    <div style="background-color: #DCF8C6; padding: 12px 16px;
                        border-radius: 18px 18px 4px 18px; max-width: 70%;
                        color: black; font-size: 14px;">
                        {content}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div style="display: flex; justify-content: flex-start; margin: 10px 0;">
                    <div style="background-color: #F1F0F0; padding: 12px 16px;
                        border-radius: 18px 18px 18px 4px; max-width: 70%;
                        color: black; font-size: 14px;">
                        {msg["content"]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


def build_contents():
    contents = []
    for msg in st.session_state.chat_history:
        contents.append(Content(role=msg["role"], parts=[Part(text=msg["content"])]))
    return contents


def mostrar_respuesta(user_input, audio_data):
    if not API_KEY:
        st.error("⚠️ No tienes configurada la API key. Define la variable GOOGLE_API_KEY")
        return False

    try:
        client = Client(api_key=API_KEY)

        if audio_data is not None:
            with st.spinner("Subiendo audio..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{audio_data.type.split('/')[-1]}") as tmp:
                    tmp.write(audio_data.read())
                    tmp_path = tmp.name
                file_obj = client.files.upload(file=tmp_path)
                os.unlink(tmp_path)

            with st.spinner("Transcribiendo audio..."):
                transcripcion = transcribir_audio(client, file_obj.uri)

            if user_input.strip():
                text_content = f"{user_input.strip()}\n\n{transcripcion}"
                display = f"🎤 {user_input.strip()}<br><small><i>{transcripcion}</i></small>"
            else:
                text_content = transcripcion
                display = f"🎤 <i>{transcripcion}</i>"

            st.session_state.chat_history.append({
                "role": "user",
                "content": text_content,
                "display_content": display,
            })
        else:
            st.session_state.chat_history.append({"role": "user", "content": user_input})
            text_content = user_input

        response = consultar_gemini(text_content)

        st.session_state.chat_history.append({"role": "model", "content": response.text})
        return True

    except Exception as e:
        if st.session_state.chat_history and st.session_state.chat_history[-1]["role"] == "user":
            st.session_state.chat_history.pop()
        st.error(f"Error al consultar la API: {e}")
        return False


def main():
    st.title("Asistente de Cálculo")

    st.markdown("""
    <style>
        .chat-container {
            max-height: 500px;
            overflow-y: auto;
            padding-bottom: 20px;
        }
    </style>
    """, unsafe_allow_html=True)

    mostrar_chat()

    col_input, col_audio = st.columns([7, 1], vertical_alignment="bottom")
    user_input = col_input.text_input("", key=f"input_query_{st.session_state.input_key}")
    audio_data = col_audio.audio_input("", key=f"audio_input_{st.session_state.audio_key}")

    col_gap, col_button = st.columns([7.5, 2], vertical_alignment="bottom")
    is_button_active = col_button.button("Enviar", use_container_width=True)

    hay_audio = audio_data is not None
    hay_texto = bool(user_input.strip())

    if is_button_active and (hay_texto or hay_audio):
        success = mostrar_respuesta(user_input, audio_data if hay_audio else None)
        if success:
            st.session_state.input_key += 1
            st.session_state.audio_key += 1
            st.rerun()

    if is_button_active and not hay_texto and not hay_audio:
        st.warning("Por favor ingresa una pregunta o audio")


if __name__ == "__main__":
    main()
