import json
import os
import random
import re
from fractions import Fraction

from dotenv import load_dotenv
from anthropic import Anthropic
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

load_dotenv()
console = Console()

MODEL = "claude-haiku-4-5-20251001"
CRITIC_MODEL = "claude-sonnet-5-5"  # solver, answer judge and reply checker: correctness matters most here
SESSION_END = "[SESSION_END]"  # kept only so it can be stripped if a model emits it
MAX_HINTS = 3
asked_questions = []  # questions generated this session, used to avoid repeats

TUTOR_PROMPT = """You are a maths tutor. Never give the final answer directly, unless you are told to show the solution.
- Each message tells you the student's latest answer and what to do next. Follow it exactly.
- When asked for a hint, give exactly one hint that moves the student forward without revealing the answer.
- When asked to show the solution, give one method only, in at most six short lines, ending with the answer.
Keep every reply short."""

QUESTION_PROMPT = """You write maths practice questions. Reply with only a JSON array of exactly 3 question strings.
Do not include answers, hints, numbering, or any other text."""

CRITIC_PROMPT = """You check a maths tutor's reply for mathematical errors. You get verified facts, the conversation so far, and the tutor's new reply.
Check every calculation and claim in the reply, and make sure it agrees with the verified facts. Ignore tone and style.
If the facts say the full solution is not allowed, also reject any reply that states the final answer or its exact result.
Reply with only JSON: {"ok": true} if the reply is correct, or {"ok": false, "issue": "<one short sentence describing the error>"}."""

SOLVE_PROMPT = """You solve maths problems. Reply with only JSON: {"answer": "<the final answer only>"}."""

JUDGE_PROMPT = """You compare a student's answer with the correct answer to a maths problem. Accept equivalent forms, such as 0.5 and 1/2. Reply with only JSON: {"correct": true} or {"correct": false}."""


def ask_model(system, messages, max_tokens=500, model=MODEL):
    with console.status("[bold cyan]Tutor is thinking...[/]", spinner="dots"):
        response = client.messages.create(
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


def answers_match(expected, student):
    """Compare numerically in code; fall back to a model judge for text or expressions."""
    try:
        return Fraction(expected.replace(",", "")) == Fraction(student.replace(",", "").strip())
    except (ValueError, ZeroDivisionError):
        pass
    if expected.strip().lower() == student.strip().lower():
        return True
    data = parse_json(ask_model(JUDGE_PROMPT,
                                [{"role": "user", "content": f"Correct answer: {expected}\nStudent answer: {student}"}],
                                max_tokens=50, model=CRITIC_MODEL))
    return isinstance(data, dict) and data.get("correct") is True


def show_menu():
    table = Table(box=box.ROUNDED, show_header=False, border_style="blue", padding=(0, 2))
    table.add_column("Key", style="bold yellow", justify="center")
    table.add_column("Option", style="white")
    table.add_row("1", "✏️   Solve my own problem")
    table.add_row("2", "🎯  Practice: 3 questions by topic & level")
    table.add_row("q", "🚪  Quit")
    console.print(table)


def show_banner():
    title = Text("🧮  Maths Tutor", style="bold white", justify="center")
    subtitle = Text("Learn by solving. Hints, not answers.", style="italic cyan", justify="center")
    console.print(Panel(Text.assemble(title, "\n", subtitle), box=box.DOUBLE, border_style="cyan", padding=(1, 4)))


def show_tutor_reply(reply, verified):
    clean = reply.replace(SESSION_END, "").strip()
    console.print(Panel(Markdown(clean), title="[bold cyan]🎓 Tutor[/]",
                        title_align="left", border_style="cyan", padding=(1, 2)))
    if not verified:
        console.print("[yellow]⚠ The automatic checker could not confirm this reply. Type 'report' if it looks wrong.[/]")


def reveals_answer(problem, expected, reply):
    """Code check: does the reply contain the correct answer as a standalone value?"""
    pattern = rf"(?<![\w.]){re.escape(expected)}(?!\w|\.\d)"
    return re.search(pattern, reply) is not None and re.search(pattern, problem) is None


def check_reply(facts, messages, reply):
    """Ask the critic model whether the tutor's new reply is mathematically correct."""
    transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
    clean = reply.replace(SESSION_END, "").strip()
    prompt = (f"Verified facts:\n{facts}\n\nConversation so far:\n{transcript}\n\n"
              f"Tutor's new reply to check:\n{clean}")
    data = parse_json(ask_model(CRITIC_PROMPT, [{"role": "user", "content": prompt}],
                                max_tokens=200, model=CRITIC_MODEL))
    if isinstance(data, dict) and "ok" in data:
        return data
    return {"ok": True}  # unreadable checker output should not block the student


def get_checked_reply(problem, expected, facts, messages, reveal_allowed, max_attempts=3):
    """Return (reply, verified). Regenerate with feedback if the code or the checker finds a problem."""
    attempt_messages = list(messages)
    reply = ""
    for attempt in range(1, max_attempts + 1):
        reply = ask_model(TUTOR_PROMPT, attempt_messages)
        if not reveal_allowed and reveals_answer(problem, expected, reply):
            verdict = {"ok": False, "issue": "the reply states the final answer, which is not allowed yet."}
        else:
            verdict = check_reply(facts, messages, reply)
        if verdict["ok"]:
            return reply, True
        issue = verdict.get("issue", "the maths is incorrect")
        console.print(f"[dim]  (attempt {attempt} rejected: {issue})[/]")  # debug output
        attempt_messages = attempt_messages + [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": f"Your reply has an error: {issue} Write a corrected reply "
                                        "that follows the same rules. Do not mention this check."},
        ]
    return reply, False


def run_tutoring(problem, label=None):
    """Tutor one problem. Returns True if the student chose to quit."""
    if label:
        console.print(Rule(f"[bold magenta]{label}[/]", style="magenta"))

    expected = solve_problem(problem)
    if expected is None:
        console.print("[bold red]Could not verify this problem's answer, so it was skipped.[/]\n")
        return False

    messages = [
        {"role": "user", "content": f"Problem: {problem}\nPresent the problem and ask me for my answer or first step."}
    ]
    facts = f"Problem: {problem}\nCorrect answer (verified): {expected}\nNo student answer yet.\nFull solution allowed: no."
    hints_used = 0
    finished = False
    reveal_allowed = False
    while True:
        reply, verified = get_checked_reply(problem, expected, facts, messages, reveal_allowed)
        messages.append({"role": "assistant", "content": reply})
        show_tutor_reply(reply, verified)
        if finished:
            console.print("[bold green]✔ Session complete.[/]\n")
            return False

        answer = Prompt.ask("[bold green]✍  Your answer[/] [dim](or 'quit', or 'report' if the tutor is wrong)[/]").strip()
        if answer.lower() in ("quit", "exit"):
            return True
        if answer.lower() == "report":
            messages.append({"role": "user", "content":
                             "I think your last reply contains a mistake. Re-check the maths carefully "
                             "and give a corrected reply, following the same rules."})
            continue

        # The code decides whether the answer is right and how many hints remain.
        if answers_match(expected, answer):
            facts = (f"Problem: {problem}\nCorrect answer (verified): {expected}\n"
                     f"Student's latest answer ({answer}) is CORRECT.\nFull solution allowed: yes.")
            messages.append({"role": "user", "content":
                             f"My answer is {answer}. It is correct. Congratulate me briefly."})
            reveal_allowed = True
            finished = True
        elif hints_used < MAX_HINTS:
            hints_used += 1
            facts = (f"Problem: {problem}\nCorrect answer (verified): {expected}\n"
                     f"Student's latest answer ({answer}) is WRONG.\nFull solution allowed: no.")
            messages.append({"role": "user", "content":
                             f"My answer is {answer}. It is wrong. Give hint {hints_used} of {MAX_HINTS}, "
                             "without revealing the answer or the result."})
        else:
            facts = (f"Problem: {problem}\nCorrect answer (verified): {expected}\n"
                     f"Student's latest answer ({answer}) is WRONG.\nFull solution allowed: yes.")
            messages.append({"role": "user", "content":
                             f"My answer is {answer}. It is wrong, and no hints remain. Show the full solution."})
            reveal_allowed = True
            finished = True


def generate_questions(topic, level):
    avoid = "\n".join(f"- {q}" for q in asked_questions[-10:]) or "(none yet)"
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
    asked_questions.extend(new_questions)
    return new_questions


def practice_mode():
    console.print(Rule("[bold blue]Practice Mode[/]", style="blue"))
    topic = Prompt.ask("📚 [bold]Topic[/] [dim](e.g. fractions, quadratic equations)[/]").strip()
    level = Prompt.ask("📈 [bold]Level[/]", choices=["easy", "medium", "hard"], default="easy")

    try:
        with console.status("[bold cyan]Preparing your questions...[/]", spinner="dots"):
            questions = generate_questions(topic, level)
    except (json.JSONDecodeError, ValueError) as e:
        console.print(f"[bold red]Could not generate questions ({e}). Please try again.[/]")
        return

    for i, question in enumerate(questions, 1):
        if run_tutoring(question, label=f"Question {i} of 3"):
            console.print("[yellow]Practice stopped. Well done for trying![/]")
            return
    console.print(Panel("🏆 You finished all 3 questions!", border_style="green", box=box.ROUNDED))


def solo_mode():
    console.print(Rule("[bold blue]Solve Your Own Problem[/]", style="blue"))
    problem = Prompt.ask("📝 [bold]Enter the problem[/]").strip()
    if problem:
        run_tutoring(problem)


def main():
    if not os.getenv("ANTHROPIC_API_KEY"):
        console.print(Panel("ANTHROPIC_API_KEY is not set.\nAdd it to your .env file and try again.",
                            title="[bold red]Setup needed[/]", border_style="red"))
        return

    show_banner()
    while True:
        show_menu()
        choice = Prompt.ask("Choose an option [1/2/q]", default="1").strip().lower()
        if choice == "1":
            solo_mode()
        elif choice == "2":
            practice_mode()
        elif choice in ("q", "quit", "exit"):
            console.print("[cyan]Goodbye! Keep practising. 👋[/]")
            return
        else:
            console.print("[red]Please enter 1, 2 or q.[/]")
        console.print()


if __name__ == "__main__":
    try:
        client = Anthropic()
        main()
    except KeyboardInterrupt:
        console.print("\n[cyan]Goodbye! 👋[/]")
