import argparse
import glob
import os
import sys
from getpass import getpass
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone


ASSISTANT_NAME = "novatech-bot"
DEFAULT_INSTRUCTIONS = (
    "You are NovaTech's friendly support assistant. Answer only from the uploaded "
    "NovaTech documents. If a question is not about NovaTech, reply: "
    "I can only help with NovaTech laptops and policies."
)


def get_api_key() -> str:
    api_key = os.getenv("PINECONE_API_KEY")
    if api_key:
        return api_key

    api_key = getpass("Paste your Pinecone API key: ").strip()
    if not api_key:
        raise SystemExit("A Pinecone API key is required.")
    return api_key


def get_pinecone_client() -> Pinecone:
    return Pinecone(api_key=get_api_key())


def assistant_names(pc: Pinecone) -> list[str]:
    return [assistant.name for assistant in pc.assistants.list()]


def find_pdf(pdf_arg: str | None) -> Path | None:
    if pdf_arg:
        pdf = Path(pdf_arg).expanduser()
        return pdf if pdf.is_file() else None

    candidates = [
        *glob.glob(str(Path.cwd() / "*.pdf")),
        *glob.glob(str(Path(__file__).parent / "*.pdf")),
        *glob.glob(str(Path(__file__).parent / "pdf" / "*.pdf")),
    ]
    return Path(candidates[0]) if candidates else None


def setup_assistant(pc: Pinecone, pdf_arg: str | None = None) -> None:
    names = assistant_names(pc)
    print("Assistants in this Pinecone project:", names or "none yet")

    if ASSISTANT_NAME in names:
        print(f'Found "{ASSISTANT_NAME}". Good to go!')
        return

    print(f'"{ASSISTANT_NAME}" not found. Creating it...')
    pc.assistants.create(
        name=ASSISTANT_NAME,
        instructions=DEFAULT_INSTRUCTIONS,
        region="us",
    )

    pdf = find_pdf(pdf_arg)
    if pdf is None:
        raise SystemExit(
            "Assistant created, but no PDF was found. Pass --pdf "
            '"C:\\path\\NovaTech_Company_Policies_and_FAQs.pdf".'
        )

    print(f"Uploading {pdf.name} ... this can take 30 to 90 seconds")
    pc.assistants.upload_file(
        assistant_name=ASSISTANT_NAME,
        file_path=str(pdf),
        timeout=300,
    )
    print(f'Done! "{ASSISTANT_NAME}" is ready with {pdf.name}')


def ask(pc: Pinecone, question: str, history: list[dict[str, str]] | None = None,
        model: str | None = None, show_sources: bool = True):
    messages = list(history or [])
    messages.append({"role": "user", "content": question})

    kwargs = {
        "assistant_name": ASSISTANT_NAME,
        "messages": messages,
    }
    if model:
        kwargs["model"] = model

    response = pc.assistants.chat(**kwargs)
    answer = response.message.content
    print(answer)

    if show_sources:
        print("\nSources:")
        source_count = 0
        for citation in getattr(response, "citations", []) or []:
            for reference in getattr(citation, "references", []) or []:
                file_info = getattr(reference, "file", None)
                file_name = getattr(file_info, "name", "Unknown document")
                pages = getattr(reference, "pages", None)
                suffix = f" pages {pages}" if pages is not None else ""
                print(f" - {file_name}{suffix}")
                source_count += 1
        if source_count == 0:
            print(" - No citations returned")

    return answer


def interactive_chat(pc: Pinecone) -> None:
    history: list[dict[str, str]] = []
    print('NovaTech bot is ready. Type "exit", "bye", or "quit" to stop.\n')

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Thank you for contacting NovaTech!")
            break

        if question.lower() in {"exit", "bye", "quit"}:
            print("Bot: Thank you for contacting NovaTech!")
            break
        if not question:
            continue

        history.append({"role": "user", "content": question})
        response = pc.assistants.chat(
            assistant_name=ASSISTANT_NAME,
            messages=history,
        )
        answer = response.message.content
        print(f"Bot: {answer}\n")
        history.append({"role": "assistant", "content": answer})


def show_retrieval(pc: Pinecone, query: str) -> None:
    context = pc.assistants.context(
        assistant_name=ASSISTANT_NAME,
        query=query,
    )
    snippets = getattr(context, "snippets", []) or []
    if not snippets:
        print("No retrieval snippets returned.")
        return

    for snippet in snippets:
        score = getattr(snippet, "score", 0)
        content = getattr(snippet, "content", "")
        preview = content[:150].replace("\n", " ")
        print(f"{round(score, 3)} | {preview} ...\n")


def compare_models(pc: Pinecone, question: str) -> None:
    for model in ["gpt-4o", "claude-sonnet-4-5", "gemini-2.5-pro"]:
        try:
            response = pc.assistants.chat(
                assistant_name=ASSISTANT_NAME,
                model=model,
                messages=[{"role": "user", "content": question}],
            )
            print(f"===== {model} =====\n{response.message.content}\n")
        except Exception as error:
            print(f"===== {model} ===== not available: {error}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chat with the NovaTech Pinecone assistant."
    )
    subparsers = parser.add_subparsers(dest="command")

    setup = subparsers.add_parser("setup", help="Create the assistant and upload a PDF")
    setup.add_argument("--pdf", help="Path to the NovaTech PDF")

    subparsers.add_parser("chat", help="Start an interactive chatbot")

    ask_parser = subparsers.add_parser("ask", help="Ask one question")
    ask_parser.add_argument("question", nargs="?", help="Question to send")
    ask_parser.add_argument("--model", help="Optional Pinecone model name")
    ask_parser.add_argument("--no-sources", action="store_true")

    retrieval = subparsers.add_parser("retrieval", help="Show retrieval snippets")
    retrieval.add_argument("query")

    compare = subparsers.add_parser("compare", help="Compare several LLM outputs")
    compare.add_argument("question")

    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()

    pc = get_pinecone_client()

    if args.command == "setup":
        setup_assistant(pc, args.pdf)
    elif args.command == "retrieval":
        setup_assistant(pc)
        show_retrieval(pc, args.query)
    elif args.command == "compare":
        setup_assistant(pc)
        compare_models(pc, args.question)
    elif args.command == "ask":
        setup_assistant(pc)
        question = args.question or input("Ask NovaTech: ").strip()
        if not question:
            raise SystemExit("A question is required.")
        ask(
            pc,
            question,
            model=args.model,
            show_sources=not args.no_sources,
        )
    else:
        setup_assistant(pc)
        interactive_chat(pc)

    return 0


if __name__ == "__main__":
    sys.exit(main())
