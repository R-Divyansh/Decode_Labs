import random
from datetime import datetime
print("STARTING BOT...")
# ── KNOWLEDGE BASE ──────────────────────────────────────────────────────────
# Dictionary-based intent map (O(1) lookup vs O(n) if-elif ladder)
# Each key is a canonical intent name; value holds trigger keywords + responses.

INTENTS = {
    "greeting": {
        "keywords": ["hi", "hello", "hey", "greetings", "good morning", "good evening", "sup", "hiya"],
        "responses": [
            "Hello! I'm DecoBot 🤖 — how can I help you today?",
            "Hi there! What can I do for you?",
            "Hey! Great to see you. Ask me anything!",
        ],
    },
    "farewell": {
        "keywords": ["bye", "goodbye", "exit", "quit", "see you", "later", "take care", "cya"],
        "responses": [
            "Goodbye! Keep building great things 🚀",
            "See you later! Don't forget to push your code 😄",
            "Bye! It was great chatting with you 👋",
        ],
    },
    "how_are_you": {
        "keywords": ["how are you", "how r u", "how're you", "you okay", "you good", "hows it going"],
        "responses": [
            "I'm running at 100% efficiency! How about you?",
            "All systems nominal! Thanks for asking 😊",
            "Doing great — ready to help you crush this project!",
        ],
    },
    "name": {
        "keywords": ["what is your name", "who are you", "your name", "what are you called", "introduce yourself"],
        "responses": [
            "I'm DecoBot, your rule-based AI assistant built at DecodeLabs!",
            "They call me DecoBot 🤖 — Project 1, fully operational.",
        ],
    },
    "help": {
        "keywords": ["help", "what can you do", "commands", "options", "features", "capabilities"],
        "responses": [
            "I can respond to:\n  • Greetings  (hello, hi, hey)\n  • Farewells  (bye, exit)\n  • Status     (how are you)\n  • Identity   (what is your name)\n  • Time       (what time is it)\n  • Jokes      (tell me a joke)\n  • Facts      (tell me a fact)\n  • Help       (this menu!)",
        ],
    },
    "time": {
        "keywords": ["time", "what time", "current time", "what's the time", "clock"],
        "responses": [],   # handled dynamically below
    },
    "joke": {
        "keywords": ["joke", "tell me a joke", "make me laugh", "funny", "humor"],
        "responses": [
            "Why do programmers prefer dark mode? Because light attracts bugs! 🐛",
            "I told my computer I needed a break. Now it won't stop sending me Kit-Kat ads 🍫",
            "Why did the AI go to therapy? Too many deep learning issues 😅",
            "What do you call a chatbot that tells lies? An artificial unintelligence!",
        ],
    },
    "fact": {
        "keywords": ["fact", "tell me a fact", "did you know", "fun fact", "interesting"],
        "responses": [
            "🧠 The first chatbot, ELIZA, was created in 1966 at MIT by Joseph Weizenbaum.",
            "🧠 Python's dictionary lookup is O(1) — that's why we use it instead of if-elif chains!",
            "🧠 The term 'Artificial Intelligence' was coined by John McCarthy in 1956.",
            "🧠 Rule-based systems power critical industries like banking compliance and medical diagnosis.",
            "🧠 NVIDIA NeMo Guardrails is a real-world rule-based layer built on top of LLMs.",
        ],
    },
    "thanks": {
        "keywords": ["thanks", "thank you", "thankyou", "thx", "appreciate", "cheers"],
        "responses": [
            "You're welcome! 😊",
            "Happy to help! Keep up the great work.",
            "Anytime! That's what I'm here for.",
        ],
    },
    "age": {
        "keywords": ["how old are you", "your age", "when were you created", "when were you born"],
        "responses": [
            "I was born the moment you ran this script 😄 — so I'm very new!",
            "Age is just a variable I haven't initialized yet 😄",
        ],
    },
}

FALLBACK_RESPONSES = [
    "I didn't catch that. Type 'help' to see what I can do!",
    "Hmm, I'm not sure about that one. Try asking something else or type 'help'.",
    "I'm still learning! That's outside my rule set. Type 'help' for options.",
]

EXIT_KEYWORDS = set(INTENTS["farewell"]["keywords"])


# ── CORE ENGINE ─────────────────────────────────────────────────────────────

def sanitize(raw: str) -> str:
    """Phase 1 — Input & Sanitization: normalize case and strip whitespace."""
    return raw.lower().strip()


def match_intent(clean_input: str) -> str | None:
    """
    Phase 2 — Process / Intent Matching.
    Iterates over INTENTS; returns the first matched intent name, else None.
    Uses keyword-in-string matching so partial phrases work (e.g. 'tell me a joke').
    """
    for intent_name, intent_data in INTENTS.items():
        for keyword in intent_data["keywords"]:
            if keyword in clean_input:
                return intent_name
    return None


def generate_response(intent_name: str | None) -> str:
    """
    Phase 3 — Output / Response Generation.
    Uses dictionary .get() for O(1) lookup + automatic fallback in one atomic operation.
    """
    if intent_name is None:
        return random.choice(FALLBACK_RESPONSES)

    # Dynamic response for time intent
    if intent_name == "time":
        now = datetime.now().strftime("%I:%M %p on %A, %B %d, %Y")
        return f"🕐 The current time is {now}."

    responses = INTENTS.get(intent_name, {}).get("responses", [])
    return random.choice(responses) if responses else random.choice(FALLBACK_RESPONSES)


# ── MAIN LOOP ────────────────────────────────────────────────────────────────

def chatbot():
    print("=" * 55)
    print("   DecoBot 🤖 | Rule-Based AI | DecodeLabs Batch 2026")
    print("=" * 55)
    print("   Type 'help' for commands  |  Type 'bye' to exit")
    print("=" * 55)

    while True:                                        # Infinite heartbeat loop
        raw_input_text = input("\nYou: ")

        # ── Phase 1: Sanitization ──────────────────────────────
        clean = sanitize(raw_input_text)

        if not clean:                                  # ignore empty input
            continue

        # ── Exit Strategy: checked BEFORE intent matching ──────
        if any(keyword in clean for keyword in EXIT_KEYWORDS):
            print(f"\nDecoBot: {random.choice(INTENTS['farewell']['responses'])}")
            break                                      # Clean break / kill command

        # ── Phase 2: Intent Matching ───────────────────────────
        intent = match_intent(clean)

        # ── Phase 3: Response Generation ──────────────────────
        reply = generate_response(intent)              # .get() fallback built-in
        print(f"\nDecoBot: {reply}")


if __name__ == "__main__":
    chatbot()