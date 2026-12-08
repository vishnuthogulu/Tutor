import json
import os
import random

import streamlit as st
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"
SESSION_END = "[SESSION_END]"
STARS_PER_QUESTION = 10

TUTOR_PROMPT = """You are a friendly maths tutor for school students. Never give the final answer directly.
- Begin by presenting the problem and asking the student for their answer or first step.
- If the student's answer is correct, praise them warmly and briefly, then end the session.
- If the student's answer is wrong or incomplete, be encouraging and give exactly one hint that moves them forward without revealing the answer.
- You may give at most 3 hints in total for this problem. Count the hints you have already given. After the 3rd hint, do not give another hint; instead, show the full step-by-step solution and end the session.
- If the problem is unclear or incomplete, ask the student to restate it. This does not end the session.
- Only end your reply with the exact marker [SESSION_END] after the student has solved the problem or the full solution has been shown. Never use it for clarifying questions.
Use simple language and short replies. Use emojis sparingly to keep it fun."""

QUESTION_PROMPT = """You write maths practice questions for school students.
Reply with only a JSON array of exactly 3 question strings.
Do not include answers, hints, numbering, or any other text."""

MASCOTS = ["🦊", "🐼", "🐸", "🦁", "🐯", "🐵", "🦄", "🐙", "🦖", "🐧"]
CHEERS = [
    "Brilliant thinking! 🧠",
    "You're on fire! 🔥",
    "Super effort! 💪",
    "Maths superstar! 🌟",
    "Keep going, you've got this! 🚀",
    "Great job! 🎉",
]
PRAISE = [
    "Fantastic! You solved it! 🥳",
    "Wow, you're a maths star! ⭐",
    "Amazing work, champion! 🏆",
    "Look at you go! 🎈",
]
FUN_FACTS = [
    "A hexagon's angles always add up to 720°. 🔷",
    "Zero is the only number that can't be written as a Roman numeral. 0️⃣",
    "A 'googol' is 1 followed by 100 zeros. 🔢",
    "Octopuses have three hearts. 🐙",
    "A snail can sleep for three years. 🐌 (Maths helps us count the time!)",
    "Pi goes on forever without repeating: 3.14159... 🥧",
]
BADGES = [
    (0, "🌱 Seedling"),
    (1, "🌟 Rookie Solver"),
    (3, "🏅 Maths Explorer"),
    (6, "🏆 Maths Champion"),
    (10, "🦸 Maths Hero"),
]

st.set_page_config(page_title="Maths Buddy", page_icon="🧮", layout="centered")

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #fdf6ff 0%, #e6f7ff 100%); }
    h1 { color: #6a1b9a; text-align: center; }
    .subtitle { text-align: center; color: #00838f; font-size: 1.1rem; margin-top: -0.5rem; }
    .stButton > button { border-radius: 999px; font-weight: 600; padding: 0.5rem 1.5rem; }
    div[data-testid="stChatMessage"] {
        border-radius: 18px; background: white;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06); padding: 0.75rem;
    }
    .fact {
        background: #fff8e1; border-left: 6px solid #ffb300; border-radius: 12px;
        padding: 0.8rem 1rem; margin-top: 1rem; color: #4e342e;
    }
    .score {
        background: white; border-radius: 16px; padding: 0.8rem; text-align: center;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08); margin-bottom: 0.5rem;
    }
    .score .big { font-size: 1.8rem; font-weight: 800; color: #6a1b9a; }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_api_key():
    """Read the key from the environment (.env locally) or Streamlit secrets (when deployed)."""
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        try:
            key = st.secrets.get("ANTHROPIC_API_KEY")
        except Exception:
            key = None
    return key


@st.cache_resource
def get_client():
    return Anthropic(api_key=get_api_key())


def ask_model(system, messages, max_tokens=500):
    response = get_client().messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
    )
    return response.content[0].text


def badge_for(solved):
    title = BADGES[0][1]
    for needed, name in BADGES:
        if solved >= needed:
            title = name
    return title


def init_state():
    defaults = {
        "mode": "home",
        "history": [],
        "finished": False,
        "questions": [],
        "q_index": 0,
        "stars": 0,
        "solved": 0,
        "mascot": random.choice(MASCOTS),
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def go_home():
    for key in ("history", "questions"):
        st.session_state[key] = []
    st.session_state.finished = False
    st.session_state.q_index = 0
    st.session_state.mode = "home"


def tutor_turn():
    reply = ask_model(TUTOR_PROMPT, st.session_state.history)
    st.session_state.history.append({"role": "assistant", "content": reply})
    if SESSION_END in reply and not st.session_state.finished:
        st.session_state.finished = True
        st.session_state.solved += 1
        st.session_state.stars += STARS_PER_QUESTION
        st.toast(f"{random.choice(PRAISE)}  +{STARS_PER_QUESTION} ⭐", icon="🎉")


def start_session(problem):
    st.session_state.history = [
        {"role": "user", "content": f"Problem: {problem}\nPresent the problem and ask me for my answer or first step."}
    ]
    st.session_state.finished = False
    tutor_turn()


def render_chat(show_progress=False):
    if show_progress:
        index = st.session_state.q_index
        st.caption(f"Question {index + 1} of 3 🎯")
        st.progress((index + (1 if st.session_state.finished else 0)) / 3)

    answer = st.chat_input(
        "Type your answer here... ✏️",
        disabled=st.session_state.finished,
    )
    if answer:
        st.session_state.history.append({"role": "user", "content": answer})
        try:
            with st.spinner("Your tutor is thinking... 🤔"):
                tutor_turn()
            st.toast(random.choice(CHEERS))
        except Exception as e:
            print(f"Tutor error: {e}")
            st.error("Oops! The tutor had a little hiccup. Please try your answer again.")
            st.session_state.history.pop()

    for msg in st.session_state.history[1:]:
        avatar = st.session_state.mascot if msg["role"] == "assistant" else "🧒"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"].replace(SESSION_END, "").strip())


def home_screen():
    st.markdown(
        f"<p class='subtitle'>{st.session_state.mascot} Hi! I'm your maths buddy. "
        "Learn by solving. Hints, not answers! 🌟</p>",
        unsafe_allow_html=True,
    )
    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✏️ Solve my own problem", use_container_width=True):
            st.session_state.mode = "solo"
            st.rerun()
    with col2:
        if st.button("🎯 Practice 3 questions", use_container_width=True):
            st.session_state.mode = "practice"
            st.rerun()
    st.markdown(f"<div class='fact'>💡 <b>Fun fact:</b> {random.choice(FUN_FACTS)}</div>", unsafe_allow_html=True)


def solo_screen():
    st.subheader("✏️ Solve my own problem")
    if not st.session_state.history:
        problem = st.text_input("Type your maths problem", placeholder="e.g. Solve 2x + 6 = 14")
        if st.button("Start! 🚀", disabled=not problem.strip()):
            try:
                with st.spinner("Getting your tutor ready... 🎓"):
                    start_session(problem.strip())
                st.rerun()
            except Exception as e:
                print(f"Tutor error: {e}")
                st.error("Oops! The tutor could not start. Please try again.")
                st.session_state.history = []
        return
    render_chat()


def generate_questions(topic, level):
    text = ask_model(
        QUESTION_PROMPT,
        [{"role": "user", "content": f"Topic: {topic}\nLevel of complexity: {level}\nWrite 3 questions."}],
        max_tokens=600,
    )
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    questions = json.loads(text)
    if not isinstance(questions, list) or len(questions) < 3:
        raise ValueError("the model did not return 3 questions")
    return [str(q) for q in questions[:3]]


def practice_screen():
    st.subheader("🎯 Practice 3 questions")

    if not st.session_state.questions:
        with st.form("practice_setup"):
            topic = st.text_input("📚 Topic", placeholder="e.g. fractions, quadratic equations, percentages")
            level = st.select_slider("📈 Level", options=["easy", "medium", "hard"], value="easy")
            submitted = st.form_submit_button("Make my questions! ✨")
        if submitted:
            if not topic.strip():
                st.warning("Please type a topic first.")
                return
            try:
                with st.spinner("Preparing your questions... ✏️"):
                    st.session_state.questions = generate_questions(topic.strip(), level)
                    st.session_state.q_index = 0
                    start_session(st.session_state.questions[0])
                st.rerun()
            except (json.JSONDecodeError, ValueError) as e:
                print(f"Question generation error: {e}")
                st.error("Oops! Could not make questions this time. Please try again.")
                st.session_state.questions = []
            except Exception as e:
                print(f"Tutor error: {e}")
                st.error("Oops! The tutor had a little hiccup. Please try again.")
                st.session_state.questions = []
        return

    render_chat(show_progress=True)

    if st.session_state.finished:
        index = st.session_state.q_index
        if index < 2:
            if st.button("Next question ➡️", type="primary"):
                st.session_state.q_index = index + 1
                try:
                    with st.spinner("Loading next question... 📘"):
                        start_session(st.session_state.questions[index + 1])
                    st.rerun()
                except Exception as e:
                    print(f"Tutor error: {e}")
                    st.error("Oops! Could not load the next question. Please try again.")
        else:
            st.balloons()
            st.success(f"🏆 Amazing! You finished all 3 questions! You're now a {badge_for(st.session_state.solved)}")
            if st.button("Practise again 🔁"):
                st.session_state.questions = []
                st.session_state.history = []
                st.session_state.finished = False
                st.session_state.q_index = 0
                st.rerun()


def sidebar():
    with st.sidebar:
        st.markdown(f"<div class='score'><div style='font-size:2.5rem'>{st.session_state.mascot}</div>"
                    f"<div><b>{badge_for(st.session_state.solved)}</b></div></div>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        col1.markdown(
            f"<div class='score'>⭐<div class='big'>{st.session_state.stars}</div>stars</div>",
            unsafe_allow_html=True,
        )
        col2.markdown(
            f"<div class='score'>✅<div class='big'>{st.session_state.solved}</div>solved</div>",
            unsafe_allow_html=True,
        )
        st.header("🏠 Menu")
        if st.button("Home", use_container_width=True):
            go_home()
            st.rerun()
        st.caption("Stuck? The tutor gives up to 3 hints per question. You can do it! 💪")


def main():
    init_state()

    if not get_api_key():
        st.error("The ANTHROPIC_API_KEY is not set. Add it to the .env file, or to the app's secrets when deployed.")
        st.stop()

    st.title("🧮 Maths Buddy")
    sidebar()

    if st.session_state.mode == "home":
        home_screen()
    elif st.session_state.mode == "solo":
        solo_screen()
    elif st.session_state.mode == "practice":
        practice_screen()


main()
