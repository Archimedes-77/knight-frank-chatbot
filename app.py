import os
import tempfile
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from groq import Groq
from gtts import gTTS
import gradio as gr

# ── Load API key from .env ──────────────────────────────────────────────────
load_dotenv()
client = Groq()  # automatically reads GROQ_API_KEY from environment

# ── Knowledge base: scraped + static fallback ───────────────────────────────
def scrape_knight_frank():
    """Try to scrape Knight Frank Zambia's site for live property info."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get("https://www.knightfrank.com/zambia", headers=headers, timeout=10)
        soup = BeautifulSoup(r.text, "html.parser")
        text = soup.get_text(separator=" ", strip=True)
        return text[:3000]  # keep within token limits
    except Exception:
        return ""  # fall back to static KB silently

STATIC_KB = """
Knight Frank Zambia is a leading real estate agency operating in Lusaka and Kitwe.

Services offered:
- Residential sales and lettings (houses, apartments, townhouses)
- Commercial property sales and leasing (offices, retail, warehouses)
- Farms & estates (agricultural land, game farms)
- Property valuation and appraisal
- Property management
- Investment consultancy and advisory

Key locations served: Lusaka (Kabulonga, Roma, Ibex Hill, Thornpark, Woodlands,
Chalala, Chilenje, Sunningdale), Kitwe (Parklands, Riverside, Nkana East).

Contact: Knight Frank Zambia, Lusaka office — +260 211 254 076
Website: www.knightfrank.com/zambia
"""

SCRAPED = scrape_knight_frank()
KNIGHT_FRANK_KB = STATIC_KB + ("\n\nAdditional live info:\n" + SCRAPED if SCRAPED else "")

# ── Language config ──────────────────────────────────────────────────────────
LANGUAGE_OPTIONS = ["English", "French", "Bemba", "Nyanja"]

GTTS_LANG_MAP = {
    "English": "en",
    "French":  "fr",
    "Bemba":   "en",   # gTTS doesn't support Bemba — fallback to English audio
    "Nyanja":  "en",   # gTTS doesn't support Nyanja — fallback to English audio
}

# ── Core chatbot function ────────────────────────────────────────────────────
def chatbot(query: str, response_language: str = "English", enable_tts: bool = False):
    """Send query to Groq and return text answer + optional audio."""
    if not query or not query.strip():
        return "Please enter a question.", None

    system_prompt = (
        f"You are a professional Knight Frank Zambia real estate assistant. "
        f"Only use the information provided below to answer questions. "
        f"If the answer is not in the information, say you don't have that detail "
        f"and suggest the user contact Knight Frank Zambia directly. "
        f"Always respond in {response_language}.\n\n"
        f"--- KNOWLEDGE BASE ---\n{KNIGHT_FRANK_KB}"
    )

    try:
        completion = client.chat.completions.create(
            messages=[
                {"role": "system",  "content": system_prompt},
                {"role": "user",    "content": query.strip()},
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.5,
            max_tokens=600,
        )
        answer = completion.choices[0].message.content

    except Exception as e:
        return f"Error contacting AI service: {str(e)}", None

    # ── Optional text-to-speech ──────────────────────────────────────────────
    audio_path = None
    if enable_tts:
        try:
            lang_code = GTTS_LANG_MAP.get(response_language, "en")
            tts = gTTS(text=answer, lang=lang_code)
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            tts.save(tmp.name)
            audio_path = tmp.name
        except Exception:
            pass  # TTS failure shouldn't break the text answer

    return answer, audio_path

# ── Gradio UI ────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="Knight Frank Zambia Chatbot",
    theme=gr.themes.Base(
        primary_hue="red",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Inter"),
    ),
    css="""
        .gradio-container { max-width: 760px !important; margin: auto; }
        #title { text-align: center; padding: 1rem 0 0.25rem; }
        #subtitle { text-align: center; color: #888; margin-bottom: 1.5rem; }
    """
) as demo:

    gr.Markdown("# 🏡 Knight Frank Zambia", elem_id="title")
    gr.Markdown("Ask anything about properties, services or market info.", elem_id="subtitle")

    with gr.Row():
        lang = gr.Dropdown(
            choices=LANGUAGE_OPTIONS,
            value="English",
            label="Response Language",
            scale=1,
        )
        tts_toggle = gr.Checkbox(
            label="🔊 Read answer aloud",
            value=False,
            scale=1,
        )

    query_box = gr.Textbox(
        label="Your question",
        placeholder="What farms are available near Lusaka?",
        lines=2,
    )

    ask_btn = gr.Button("Ask", variant="primary")

    answer_box = gr.Textbox(
        label="Answer",
        lines=6,
        interactive=False,
    )

    audio_out = gr.Audio(
        label="Audio Answer",
        type="filepath",
        visible=True,
    )

    # ── Example questions ────────────────────────────────────────────────────
    gr.Examples(
        examples=[
            ["What residential areas do you cover in Lusaka?", "English", False],
            ["Do you manage commercial properties in Kitwe?", "English", False],
            ["Ni masamu mani ya Knight Frank?", "Nyanja", False],
            ["Quels services offrez-vous?", "French", False],
        ],
        inputs=[query_box, lang, tts_toggle],
        label="Example Questions",
    )

    ask_btn.click(
        fn=chatbot,
        inputs=[query_box, lang, tts_toggle],
        outputs=[answer_box, audio_out],
    )

    query_box.submit(
        fn=chatbot,
        inputs=[query_box, lang, tts_toggle],
        outputs=[answer_box, audio_out],
    )

# ── Launch ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        debug=True,
    )