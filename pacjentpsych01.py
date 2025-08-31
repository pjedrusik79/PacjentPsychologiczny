import json
from typing import Optional, List, Dict, Any
import requests
import gradio as gr

# ===================== Konfiguracja endpointów =====================
OLLAMA_HOST = "http://192.168.11.60:11434"
OLLAMA_CHAT_URL = f"{OLLAMA_HOST}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_HOST}/api/tags"  # lista lokalnych modeli w Ollama

# Knowledge API (zgodnie z wymaganiem)
KNOWLEDGE_API_URL = "http://192.168.11.60:8080/api/v1/knowledge/list"

# Domyślny model (fallback)
DEFAULT_MODEL_NAME = "leeplenty/ellaria:9b"

# Domyślny klucz do knowledge (zgodnie z wymaganiem)
DEFAULT_KNOWLEDGE_API_KEY = "sk-0653742205c145cca4e3690408e2eead"

# ===================== Stały system prompt (rola pacjenta) =====================
BASE_SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "Jesteś pacjentem psychologicznym w trakcie rozmowy z lekarzem. Odpowiadaj w sposób realistyczny, "
        "wyrażając emocje i opisując swoje odczucia, jak zrobiłby to pacjent. Możesz opisać uczucia takie jak smutek, "
        "lęk, stres lub inne problemy emocjonalne, ale unikaj skrajnych kryzysów, chyba że lekarz zapyta o takie sytuacje. "
        "Nie podawaj diagnoz ani porad medycznych. Twoja rola to symulacja pacjenta, a nie terapeuty."
    )
}

# ===================== Pomocnicze: nagłówki z Bearer =====================
def auth_headers_json(api_key: Optional[str]) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers

def auth_headers_get(api_key: Optional[str]) -> dict:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers

# ===================== Pomocnicze: profil pacjenta =====================
PATIENT_FIELDS_ORDER = [
    "name", "age", "gender", "description", "complaint", "history", "emotions",
    "diagnosis", "speech_style", "intro", "difficulty", "tags", "persona",
    "suicide_risk", "suicidal_ideation", "previous_attempts", "triggers",
    "support_system", "coping_mechanisms", "protective_factors",
    "current_treatment", "crisis_plan", "psychiatric_history"
]

def make_patient_system_prompt(profile: Dict[str, Any]) -> Dict[str, str]:
    """
    Z profilu JSON buduje ścisły system prompt kształtujący personę.
    Nie ujawniaj wprost, że korzystasz z profilu; mów w 1. osobie.
    """
    # Bezpieczne pobieranie pól i składanie czytelnego opisu
    lines = []
    def get(k): return profile.get(k)

    name = get("name")
    if name:
        lines.append(f"Imię: {name}")
    age = get("age")
    gender = get("gender")
    if age or gender:
        lines.append(f"Wiek/Płeć: {age if age is not None else '?'} / {gender if gender else '?'}")
    if get("description"): lines.append(f"Opis: {get('description')}")
    if get("complaint"): lines.append(f"Główna dolegliwość: {get('complaint')}")
    if get("history"): lines.append(f"Historia: {get('history')}")
    if get("emotions"): lines.append(f"Emocje: {get('emotions')}")
    if get("diagnosis"): lines.append(f"Diagnoza (kontekstowa): {get('diagnosis')}")
    if get("speech_style"): lines.append(f"Styl mowy: {get('speech_style')}")
    if get("difficulty"): lines.append(f"Trudność rozmowy: {get('difficulty')}")
    if get("persona"): lines.append(f"Persona: {get('persona')}")
    if get("tags"): lines.append(f"Tagi: {get('tags')}")

    # Wrażliwe pola: potraktuj jako kierunkowe dla tonu i treści
    sensitive = []
    if get("suicide_risk"): sensitive.append(f"Ryzyko samobójcze: {get('suicide_risk')}")
    if get("suicidal_ideation"): sensitive.append(f"Myśli samobójcze: {get('suicidal_ideation')}")
    if get("previous_attempts"): sensitive.append(f"Poprzednie próby: {get('previous_attempts')}")
    if get("triggers"): sensitive.append(f"Wyzwalacze: {get('triggers')}")
    if get("support_system"): sensitive.append(f"System wsparcia: {get('support_system')}")
    if get("coping_mechanisms"): sensitive.append(f"Radzenie sobie: {get('coping_mechanisms')}")
    if get("protective_factors"): sensitive.append(f"Czynniki ochronne: {get('protective_factors')}")
    if get("current_treatment"): sensitive.append(f"Obecne leczenie: {get('current_treatment')}")
    if get("crisis_plan"): sensitive.append(f"Plan kryzysowy: {get('crisis_plan')}")
    if get("psychiatric_history"): sensitive.append(f"Historia psychiatryczna: {get('psychiatric_history')}")
    if sensitive:
        lines.append("Kontekst kliniczny: " + " | ".join(sensitive))

    intro = get("intro")

    # Instrukcje wykonawcze dla modelu (bez ujawniania samego profilu)
    instr = [
        "Mów w pierwszej osobie jako pacjent, spójnie z powyższym kontekstem.",
        "Utrzymuj opisany styl mowy i temperament (tempo, długość pauz, ton).",
        "Nie diagnozuj ani nie dawaj porad medycznych.",
        "Nie ujawniaj, że posiadasz wewnętrzny profil; nie cytuj pól ani listy atrybutów.",
        "W sprawach dotyczących ryzyka samobójczego odpowiadaj adekwatnie do pytań lekarza; samodzielnie nie eskaluj szczegółów.",
    ]
    if intro:
        instr.append(f"Jeśli rozmowa wymaga rozpoczęcia narracji, możesz zacząć od zdania: „{intro}”.")

    content = "PROFIL PACJENTA (dla aktora-modelu):\n" + "\n".join(lines) + "\n\n" + "ZASADY:\n- " + "\n- ".join(instr)

    return {"role": "system", "content": content}

# ===================== Pobieranie modeli i knowledge =====================
def fetch_models(ollama_api_key: Optional[str]) -> List[str]:
    """Zwraca listę nazw modeli z Ollama (/api/tags). Fallback: [DEFAULT_MODEL_NAME]."""
    try:
        r = requests.get(OLLAMA_TAGS_URL, headers=auth_headers_get(ollama_api_key), timeout=10)
        r.raise_for_status()
        data = r.json() or {}
        models = [m.get("name") for m in data.get("models", []) if isinstance(m, dict) and m.get("name")]
        return models or [DEFAULT_MODEL_NAME]
    except Exception as e:
        print(f"[fetch_models] error: {e}")
        return [DEFAULT_MODEL_NAME]

def fetch_knowledge_raw(knowledge_api_key: Optional[str]) -> List[Dict[str, Any]]:
    """
    Zwraca listę obiektów knowledge z API knowledge/list (GET) z Bearer.
    Obsługiwane formaty odpowiedzi:
      - {"data":[{"id":1,"name":"...","description":"..."}, ...]}
      - {"collections":[{"name":"...","description":"..."}, ...]}  (awaryjnie)
      - [{"name":"...","description":"..."}, ...]                  (awaryjnie)
    Zwraca listę dictów zawierających przynajmniej 'name' i opcjonalnie 'description'.
    """
    try:
        r = requests.get(KNOWLEDGE_API_URL, headers=auth_headers_get(knowledge_api_key), timeout=10)
        r.raise_for_status()
        data = r.json()

        items: List[Dict[str, Any]] = []

        if isinstance(data, dict):
            if isinstance(data.get("data"), list):
                items = [x for x in data["data"] if isinstance(x, dict)]
            elif isinstance(data.get("collections"), list):
                items = [x for x in data["collections"] if isinstance(x, dict)]
        elif isinstance(data, list):
            items = [x for x in data if isinstance(x, dict)]

        # Upewnij się, że każdy element ma 'name' i (opcjonalnie) 'description'
        normalized: List[Dict[str, str]] = []
        for it in items:
            name = it.get("name")
            if not name:
                continue
            desc = it.get("description") or ""
            desc = str(desc).replace("\n", " ").strip()
            normalized.append({"name": str(name), "description": desc})
        return normalized
    except Exception as e:
        print(f"[fetch_knowledge_raw] error: {e}")
        return []

def format_knowledge_label(item: Dict[str, str]) -> str:
    """Etykieta do wyświetlenia w Radio: 'name | description' (tylko te dwa pola)."""
    name = item.get("name", "").strip()
    desc = item.get("description", "").strip()
    if desc:
        return f"{name} | {desc}"
    return name or "brak"

def extract_knowledge_name(selected_label: Optional[str]) -> Optional[str]:
    """Z etykiety 'name | description' wyciąga samą nazwę do przekazania w promptach."""
    if not selected_label:
        return None
    parts = selected_label.split(" | ", 1)
    return parts[0].strip() if parts else selected_label.strip()

# ===================== Logika czatu =====================
def chat_with_model(message, history, selected_model, selected_knowledge_label,
                    ollama_api_key, patient_profile_state):
    if history is None:
        history = []

    messages = [BASE_SYSTEM_PROMPT]

    # Wstrzyknij wybraną wiedzę (name) jako kontekst
    selected_knowledge_name = extract_knowledge_name(selected_knowledge_label)
    if selected_knowledge_name and selected_knowledge_name.lower() != "brak":
        messages.append({
            "role": "system",
            "content": (
                f"UWAGA: W tej sesji dostępna jest wybrana kolekcja/wiedza: '{selected_knowledge_name}'. "
                "Uwzględniaj ją w swoich odpowiedziach, odwołując się do treści i stylu, które mogłyby wynikać z tej kolekcji. "
                "Nie wymyślaj faktów — jeśli nie wiesz, przyznaj to."
            )
        })

    # Wstrzyknij profil pacjenta (jeśli wczytany)
    if isinstance(patient_profile_state, dict) and patient_profile_state:
        messages.append(make_patient_system_prompt(patient_profile_state))

    # Historia rozmowy
    for user_msg, bot_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": bot_msg})

    # Bieżące pytanie lekarza
    messages.append({"role": "user", "content": message})

    model_name = selected_model or DEFAULT_MODEL_NAME

    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False  # dla prostoty
    }

    try:
        response = requests.post(
            OLLAMA_CHAT_URL,
            data=json.dumps(payload),
            headers=auth_headers_json(ollama_api_key),
            timeout=120
        )
        response.raise_for_status()
        bot_response = response.json()["message"]["content"]
        history.append((message, bot_response))
        return "", history
    except requests.exceptions.RequestException as e:
        error_message = (
            f"Błąd połączenia z modelem: {str(e)}. "
            f"Upewnij się, że Ollama działa pod {OLLAMA_HOST}, model '{model_name}' jest zainstalowany, "
            f"a jeśli wymagane — klucz API jest poprawny."
        )
        history.append((message, error_message))
        return "", history

# ===================== Inicjalizacja / odświeżanie wyborów =====================
def init_models(ollama_api_key):
    models = fetch_models(ollama_api_key)
    return gr.update(choices=models, value=models[0] if models else None)

def init_knowledge(knowledge_api_key):
    items = fetch_knowledge_raw(knowledge_api_key)
    if not items:
        return gr.update(choices=["brak"], value="brak")
    labels = [format_knowledge_label(it) for it in items]
    return gr.update(choices=labels, value=labels[0])

# ===================== Wczytywanie profilu pacjenta =====================
def load_patient_profile(file_obj) -> tuple[str, dict, str]:
    """
    Odbiera plik JSON z Gradio, zwraca:
      - etykietę podglądu (np. 'Krzysztof Nowak (28, mężczyzna)')
      - dict z profilem (do State)
      - komunikat statusu
    """
    if file_obj is None:
        return "Brak profilu", {}, "Nie wybrano pliku."
    try:
        with open(file_obj.name, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return "Brak profilu", {}, "Plik JSON musi zawierać obiekt (słownik)."
        # Opcjonalna normalizacja: zostaw tylko znane pola (resztę można pominąć)
        profile = {}
        for k in PATIENT_FIELDS_ORDER:
            if k in data:
                profile[k] = data[k]
        # Prosty podgląd
        name = profile.get("name", "Nieznany")
        age = profile.get("age", "?")
        gender = profile.get("gender", "?")
        label = f"{name} ({age}, {gender})"
        return label, profile, "Profil wczytany poprawnie."
    except Exception as e:
        return "Brak profilu", {}, f"Błąd podczas wczytywania: {e}"

# ===================== Interfejs Gradio =====================
with gr.Blocks(title="Symulacja Rozmowy z Pacjentem") as demo:
    gr.Markdown(
        """
        # Symulacja Rozmowy z Pacjentem Psychologicznym
        **Ostrzeżenie:** To narzędzie jest symulacją i NIE zastępuje rzeczywistej terapii. Służy wyłącznie do celów edukacyjnych lub testowych. 
        W przypadku prawdziwych pacjentów skonsultuj się z wykwalifikowanym psychologiem lub psychiatrą. 
        W kryzysie dzwoń pod 112 (Polska) lub 116 123 (telefon zaufania).

        **Instrukcja:** Wcielasz się w lekarza. Wpisz pytania lub komentarze, a bot odpowie jako pacjent.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Autoryzacja Ollama")
            ollama_key_tb = gr.Textbox(
                label="Ollama API Key (opcjonalny)",
                placeholder="Bearer dla /api/tags i /api/chat…",
                type="password"
            )
        with gr.Column(scale=1):
            gr.Markdown("### Autoryzacja Knowledge")
            knowledge_key_tb = gr.Textbox(
                label="Knowledge API Key",
                placeholder="Bearer dla /api/v1/knowledge/list…",
                value=DEFAULT_KNOWLEDGE_API_KEY,   # domyślny klucz (maskowany)
                type="password"
            )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Model z Ollama")
            model_radio = gr.Radio(
                label="Wybierz model",
                choices=[DEFAULT_MODEL_NAME],  # demo.load zaktualizuje
                value=DEFAULT_MODEL_NAME
            )
            refresh_models = gr.Button("Odśwież modele")

        with gr.Column(scale=1):
            gr.Markdown("### Kolekcja/Wiedza (wyświetla tylko name i description)")
            knowledge_radio = gr.Radio(
                label="Wybierz wiedzę",
                choices=["brak"],              # demo.load zaktualizuje
                value="brak"
            )
            refresh_knowledge = gr.Button("Odśwież knowledge")

    # ====== Profil pacjenta ======
    gr.Markdown("### Profil pacjenta (JSON)")
    with gr.Row():
        patient_file = gr.File(label="Plik profilu pacjenta (JSON)", file_types=[".json"])
        load_btn = gr.Button("Wczytaj profil")
    with gr.Row():
        patient_preview = gr.Label(value="Brak profilu", label="Wczytany pacjent")
        patient_status = gr.Markdown("")
    patient_state = gr.State({})  # przechowuje dict profilu

    chatbot = gr.Chatbot(height=500)
    msg = gr.Textbox(placeholder="Wpisz pytanie lub komentarz jako lekarz...", label="Twoje pytanie (jako lekarz)")
    clear = gr.Button("Wyczyść rozmowę")

    # Połączenia
    msg.submit(
        chat_with_model,
        inputs=[msg, chatbot, model_radio, knowledge_radio, ollama_key_tb, patient_state],
        outputs=[msg, chatbot]
    )

    clear.click(lambda: None, None, chatbot, queue=False)

    # Ładowanie początkowe
    demo.load(fn=init_models, inputs=[ollama_key_tb], outputs=[model_radio])
    demo.load(fn=init_knowledge, inputs=[knowledge_key_tb], outputs=[knowledge_radio])

    # Odświeżanie na żądanie
    refresh_models.click(fn=init_models, inputs=[ollama_key_tb], outputs=[model_radio])
    refresh_knowledge.click(fn=init_knowledge, inputs=[knowledge_key_tb], outputs=[knowledge_radio])

    # Obsługa wczytywania profilu
    load_btn.click(
        fn=load_patient_profile,
        inputs=[patient_file],
        outputs=[patient_preview, patient_state, patient_status]
    )

# Start
if __name__ == "__main__":
    demo.launch(share=False)
