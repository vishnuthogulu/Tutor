import json
import os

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
SESSION_END = "[SESSION_END]"

TUTOR_PROMPT = """You are a maths tutor. Never give the final answer directly.
- Begin by presenting the problem and asking the student for their answer or first step.
- If the student's answer is correct, congratulate them briefly and end the session.
- If the student's answer is wrong or incomplete, give exactly one hint that moves them forward without revealing the answer.
- You may give at most 3 hints in total for this problem. Count the hints you have already given. After the 3rd hint, do not give another hint; instead, show the full solution and end the session.
- If the problem is unclear or incomplete, ask the student to restate it. This does not end the session.
- Only end your reply with the exact marker [SESSION_END] after the student has solved the problem or the full solution has been shown. Never use it for clarifying questions.
Keep every reply short."""

QUESTION_PROMPT = """You write maths practice questions. Reply with only a JSON array of exactly 3 question strings.
Do not include answers, hints, numbering, or any other text."""


def ask_model(system, messages, max_tokens=500):
    with console.status("[bold cyan]Tutor is thinking...[/]", spinner="dots"):
        response = client.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        )
    return response.content[0].text


def show_banner():
    title = Text("🧮  Maths Tutor", style="bold white", justify="center")
    subtitle = Text("Learn by solving. Hints, not answers.", style="italic cyan", justify="center")
    console.print(Panel(Text.assemble(title, "\n", subtitle), box=box.DOUBLE, border_style="cyan", padding=(1, 4)))


def show_menu():
    table = Table(box=box.ROUNDED, show_header=False, border_style="blue", padding=(0, 2))
    table.add_column("Key", style="bold yellow", justify="center")
    table.add_column("Option", style="white")
    table.add_row("1", "✏️   Solve my own problem")
    table.add_row("2", "🎯  Practice: 3 questions by topic & level")
    table.add_row("q", "🚪  Quit")
    console.print(table)


def run_tutoring(problem, label=None):
    """Tutor one problem. Returns True if the student chose to quit."""
    if label:
        console.print(Rule(f"[bold magenta]{label}[/]", style="magenta"))

    messages = [
        {"role": "user", "content": f"Problem: {problem}\nPresent the problem and ask me for my answer or first step."}
    ]
    while True:
        reply = ask_model(TUTOR_PROMPT, messages)
        messages.append({"role": "assistant", "content": reply})

        finished = SESSION_END in reply
        clean_reply = reply.replace(SESSION_END, "").strip()
        console.print(Panel(Markdown(clean_reply), title="[bold cyan]🎓 Tutor[/]",
                            title_align="left", border_style="cyan", padding=(1, 2)))
        if finished:
            console.print("[bold green]✔ Session complete.[/]\n")
            return False

        answer = Prompt.ask("[bold green]✍  Your answer[/] [dim](or 'quit')[/]").strip()
        if answer.lower() in ("quit", "exit"):
            return True
        messages.append({"role": "user", "content": answer})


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
        choice = Prompt.ask("Choose an option", choices=["1", "2", "q"], default="1").lower()
        if choice == "1":
            solo_mode()
        elif choice == "2":
            practice_mode()
        else:
            console.print("[cyan]Goodbye! Keep practising. 👋[/]")
            return
        console.print()


if __name__ == "__main__":
    try:
        client = Anthropic()
        main()
    except KeyboardInterrupt:
        console.print("\n[cyan]Goodbye! 👋[/]")
