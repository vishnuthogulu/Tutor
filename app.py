import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import streamlit as st
import streamlit.components.v1 as components
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"
CRITIC_MODEL = "claude-sonnet-5-5"  # solver, answer judge and reply checker: correctness matters most here
MAX_HINTS = 3
STARS_PER_QUESTION = 10

TUTOR_PROMPT = """You are a friendly maths tutor for school students. Never give the final answer directly, unless you are told to show the full solution.
- Each message tells you the student's latest answer and what to do next. Follow it exactly.
- When asked for a hint, give exactly one hint that moves the student forward without revealing the answer or its result.
- When asked to show the full solution, give one method only, in at most six short lines, ending with the answer.
- When asked to congratulate, praise the student warmly and briefly.
Use simple language and short replies. Use emojis sparingly to keep it fun."""

QUESTION_PROMPT = """You write maths practice questions for school students.
Reply with only a JSON array of exactly 3 question strings.
Do not include answers, hints, numbering, or any other text."""

CRITIC_PROMPT = """You check a maths tutor's reply for mathematical errors. You get verified facts, the conversation so far, and the tutor's new reply.
Check every calculation and claim in the reply, and make sure it agrees with the verified facts. Ignore tone and style.
If the facts say the full solution is not allowed, also reject any reply that states the final answer or its exact result.
Reply with only JSON: {"ok": true} if the reply is correct, or {"ok": false, "issue": "<one short sentence describing the error>"}."""

SOLVE_PROMPT = """You solve maths problems. Reply with only JSON: {"answer": "<the final answer only>"}."""

REPORT_MESSAGE = ("I think your last reply contains a mistake. Re-check the maths carefully "
                  "and give a corrected reply, following the same rules.")

JUDGE_PROMPT = """You compare a student's answer with the correct answer to a maths problem. Accept equivalent forms, such as 0.5 and 1/2. Reply with only JSON: {"correct": true} or {"correct": false}."""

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


def ask_model(system, messages, max_tokens=500, model=MODEL):
    response = get_client().messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
    )
    return response.content[0].text


def parse_json(text):
    """Read the JSON object from a reply, even if the model wrote some text around it."""
    candidates = re.findall(r"\{[^{}]*\}", text)
    for candidate in reversed(candidates):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def solve_problem(problem, attempts=2):
    """Solve the problem without the tutor, so the correct answer is known in code."""
    for _ in range(attempts):
        data = parse_json(ask_model(SOLVE_PROMPT, [{"role": "user", "content": problem}],
                                    max_tokens=200, model=CRITIC_MODEL))
        if isinstance(data, dict) and str(data.get("answer", "")).strip():
            return str(data["answer"]).strip()
    return None


NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def single_number(text):
    """Return the value if the text holds exactly one number, otherwise None."""
    found = NUMBER.findall(text.replace(",", ""))
    if len(found) != 1:
        return None
    try:
        return Fraction(found[0])
    except (ValueError, ZeroDivisionError):
        return None


@st.cache_data(show_spinner=False)
def judge_equivalent(expected, student):
    """Model judge for answers that aren't plain numbers. Cached so the same answer always gets the same verdict."""
    data = parse_json(ask_model(JUDGE_PROMPT,
                                [{"role": "user", "content": f"Correct answer: {expected}\nStudent answer: {student}"}],
                                max_tokens=50, model=CRITIC_MODEL))
    return isinstance(data, dict) and data.get("correct") is True


def answers_match(expected, student):
    """Numbers are compared in code. Only non-numeric answers go to the judge, and its verdicts are cached."""
    e, s = single_number(expected), single_number(student)
    if e is not None and s is not None:
        return e == s
    if e is not None and single_number(student) is None and not re.search(r"[A-Za-z]", student):
        return False  # a bare non-number such as "?" or "--" is not an answer
    if expected.strip().lower() == student.strip().lower():
        return True
    return judge_equivalent(expected, student.strip())


def reveals_answer(problem, expected, reply):
    """Code check: does the reply contain the correct answer as a standalone value?"""
    pattern = rf"(?<![\w.]){re.escape(expected)}(?!\w|\.\d)"
    return re.search(pattern, reply) is not None and re.search(pattern, problem) is None


def check_reply(facts, messages, reply):
    """Ask the critic model whether the tutor's new reply is mathematically correct."""
    transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
    prompt = (f"Verified facts:\n{facts}\n\nConversation so far:\n{transcript}\n\n"
              f"Tutor's new reply to check:\n{reply.strip()}")
    data = parse_json(ask_model(CRITIC_PROMPT, [{"role": "user", "content": prompt}],
                                max_tokens=200, model=CRITIC_MODEL))
    if isinstance(data, dict) and "ok" in data:
        return data
    return {"ok": True}  # unreadable checker output should not block the student


def get_checked_reply(problem, expected, facts, messages, reveal_allowed, check=True, max_attempts=3):
    """Return (reply, verified). Regenerate with feedback if the code or the checker finds a problem."""
    attempt_messages = list(messages)
    reply = ""
    for attempt in range(1, max_attempts + 1):
        reply = ask_model(TUTOR_PROMPT, attempt_messages)
        if not reveal_allowed and reveals_answer(problem, expected, reply):
            verdict = {"ok": False, "issue": "the reply states the final answer, which is not allowed yet."}
        elif check:
            verdict = check_reply(facts, messages, reply)
        else:
            verdict = {"ok": True}
        if verdict["ok"]:
            return reply, True
        issue = verdict.get("issue", "the maths is incorrect")
        print(f"Checker rejected attempt {attempt}: {issue}")
        attempt_messages = attempt_messages + [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": f"Your reply has an error: {issue} Write a corrected reply "
                                        "that follows the same rules. Do not mention this check."},
        ]
    return reply, False


def make_facts(problem, expected, status, reveal):
    return (f"Problem: {problem}\nCorrect answer (verified): {expected}\n{status}\n"
            f"Full solution allowed: {'yes' if reveal else 'no'}.")


def badge_for(solved):
    title = BADGES[0][1]
    for needed, name in BADGES:
        if solved >= needed:
            title = name
    return title


def init_state():
    defaults = {
        "mode": "home",
        "history": [],       # what the model sees
        "display": [],       # what the student sees
        "tutor": None,       # verified answer, hint count and facts for the current problem
        "finished": False,
        "questions": [],
        "answers": [],       # verified answers for the practice questions
        "asked": [],         # questions generated this session, used to avoid repeats
        "q_index": 0,
        "stars": 0,
        "solved": 0,
        "mascot": random.choice(MASCOTS),
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def go_home():
    st.session_state.history = []
    st.session_state.display = []
    st.session_state.tutor = None
    st.session_state.questions = []
    st.session_state.answers = []
    st.session_state.finished = False
    st.session_state.q_index = 0
    st.session_state.mode = "home"


def snapshot():
    ss = st.session_state
    return {"history": list(ss.history), "display": list(ss.display),
            "tutor": dict(ss.tutor) if ss.tutor else None, "finished": ss.finished,
            "solved": ss.solved, "stars": ss.stars}


def restore(snap):
    for key, value in snap.items():
        st.session_state[key] = value


def tutor_turn(check=True):
    t = st.session_state.tutor
    reply, verified = get_checked_reply(t["problem"], t["expected"], t["facts"],
                                        st.session_state.history, t["reveal_allowed"], check=check)
    st.session_state.history.append({"role": "assistant", "content": reply})
    st.session_state.display.append({"role": "assistant", "content": reply.strip(), "verified": verified})


def solve_many(problems):
    """Solve several problems at once, so later practice questions are ready in time."""
    get_client()  # create the cached client in the main thread first
    with ThreadPoolExecutor(max_workers=len(problems)) as pool:
        return list(pool.map(solve_problem, problems))


def start_session(problem, expected=None):
    if expected is None:
        expected = solve_problem(problem)
    if expected is None:
        raise RuntimeError("could not verify the answer")
    st.session_state.tutor = {
        "problem": problem,
        "expected": expected,
        "hints_used": 0,
        "facts": make_facts(problem, expected, "No student answer yet.", False),
        "reveal_allowed": False,
    }
    st.session_state.history = [
        {"role": "user", "content": f"Problem: {problem}\nPresent the problem and ask me for my answer or first step."}
    ]
    st.session_state.display = []
    st.session_state.finished = False
    tutor_turn(check=False)  # the opening message only presents the problem, so skip the checker


def handle_answer(answer):
    t = st.session_state.tutor
    st.session_state.display.append({"role": "user", "content": answer})

    # The code decides whether the answer is right and how many hints remain.
    is_correct = answers_match(t["expected"], answer)
    print(f"GRADING problem={t['problem']!r} expected={t['expected']!r} student={answer!r} correct={is_correct}")
    if is_correct:
        status = f"Student's latest answer ({answer}) is CORRECT."
        t["reveal_allowed"] = True
        control = f"My answer is {answer}. It is correct. Congratulate me briefly."
        st.session_state.finished = True
        st.session_state.solved += 1
        st.session_state.stars += STARS_PER_QUESTION
        st.toast(f"{random.choice(PRAISE)}  +{STARS_PER_QUESTION} ⭐", icon="🎉")
    elif t["hints_used"] < MAX_HINTS:
        t["hints_used"] += 1
        status = f"Student's latest answer ({answer}) is WRONG."
        control = (f"My answer is {answer}. It is wrong. Give hint {t['hints_used']} of {MAX_HINTS}, "
                   "without revealing the answer or the result.")
    else:
        status = f"Student's latest answer ({answer}) is WRONG."
        t["reveal_allowed"] = True
        control = f"My answer is {answer}. It is wrong, and no hints remain. Show the full solution."
        st.session_state.finished = True

    t["facts"] = make_facts(t["problem"], t["expected"], status, t["reveal_allowed"])
    st.session_state.history.append({"role": "user", "content": control})
    tutor_turn()


def focus_answer_box(nonce):
    """Put the cursor in the answer bar after each tutor turn. The nonce forces the script to re-run."""
    components.html(
        f"""<script>
        // turn {nonce}
        let tries = 0;
        const timer = setInterval(() => {{
            const box = window.parent.document.querySelector('[data-testid="stChatInput"] textarea');
            if (box) {{ box.focus(); clearInterval(timer); }}
            if (++tries > 50) clearInterval(timer);
        }}, 100);
        </script>""",
        height=0,
    )


def render_chat(show_progress=False):
    if show_progress:
        index = st.session_state.q_index
        st.caption(f"Question {index + 1} of 3 🎯")
        st.progress((index + (1 if st.session_state.finished else 0)) / 3)

    answer = st.chat_input(
        "Type your answer here... ✏️",
        disabled=st.session_state.finished,
    )
    if not st.session_state.finished:
        focus_answer_box(len(st.session_state.display))
    if answer and answer.strip():
        snap = snapshot()
        try:
            with st.spinner("Your tutor is thinking... 🤔"):
                handle_answer(answer.strip())
            if not st.session_state.finished:
                st.toast(random.choice(CHEERS))
        except Exception as e:
            print(f"Tutor error: {e}")
            restore(snap)
            st.error("Oops! The tutor had a little hiccup. Please try your answer again.")

    for msg in st.session_state.display:
        avatar = st.session_state.mascot if msg["role"] == "assistant" else "🧒"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg.get("verified") is False:
                st.caption("⚠ The automatic checker could not confirm this reply.")

    last = st.session_state.display[-1] if st.session_state.display else None
    if not st.session_state.finished and last and last["role"] == "assistant":
        if st.button("🤔 This looks wrong", key="report_button"):
            snap = snapshot()
            try:
                with st.spinner("Checking that again... 🔍"):
                    st.session_state.history.append({"role": "user", "content": REPORT_MESSAGE})
                    tutor_turn()
            except Exception as e:
                print(f"Tutor error: {e}")
                restore(snap)
                st.error("Oops! The tutor could not re-check that. Please try again.")
            else:
                st.rerun()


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
    if not st.session_state.display:
        problem = st.text_input("Type your maths problem", placeholder="e.g. Solve 2x + 6 = 14")
        if st.button("Start! 🚀", disabled=not problem.strip()):
            snap = snapshot()
            try:
                with st.spinner("Getting your tutor ready... 🎓"):
                    start_session(problem.strip())
                st.rerun()
            except Exception as e:
                print(f"Tutor error: {e}")
                st.error("Oops! The tutor could not start. Please try again.")
                restore(snap)
        return
    render_chat()


def generate_questions(topic, level):
    avoid = "\n".join(f"- {q}" for q in st.session_state.asked[-10:]) or "(none yet)"
    seed = random.randint(10, 999)
    text = ask_model(
        QUESTION_PROMPT,
        [{"role": "user", "content":
          f"Topic: {topic}\nLevel of complexity: {level}\n"
          "Write 3 questions. Vary the numbers and wording; do not default to the simplest textbook example. "
          f"Variety seed: {seed}.\n"
          f"Do not repeat or closely resemble these earlier questions:\n{avoid}"}],
        max_tokens=600,
    )
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    questions = json.loads(text)
    if not isinstance(questions, list) or len(questions) < 3:
        raise ValueError("the model did not return 3 questions")
    new_questions = [str(q) for q in questions[:3]]
    st.session_state.asked.extend(new_questions)
    return new_questions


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
                    st.session_state.answers = solve_many(st.session_state.questions)
                    st.session_state.q_index = 0
                    start_session(st.session_state.questions[0], st.session_state.answers[0])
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
                        start_session(st.session_state.questions[index + 1], st.session_state.answers[index + 1])
                    st.rerun()
                except Exception as e:
                    print(f"Tutor error: {e}")
                    st.error("Oops! Could not load the next question. Please try again.")
        else:
            st.balloons()
            st.success(f"🏆 Amazing! You finished all 3 questions! You're now a {badge_for(st.session_state.solved)}")
            if st.button("Practise again 🔁"):
                st.session_state.questions = []
                st.session_state.answers = []
                st.session_state.history = []
                st.session_state.display = []
                st.session_state.tutor = None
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
