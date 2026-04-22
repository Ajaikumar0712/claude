from __future__ import annotations

import json
import logging

from custom_layer import CustomAssistant


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    assistant = CustomAssistant()
    print("Custom model layer started. Type 'exit' to quit.")

    while True:
        try:
            user_text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break

        if user_text.lower() in {"exit", "quit"}:
            print("bye")
            break

        result = assistant.respond(user_text)
        print(f"assistant> {result.answer}")
        print(f"route> {result.route.target} ({result.route.reason})")
        print(f"meta> {json.dumps(result.to_dict(), ensure_ascii=True)}")


if __name__ == "__main__":
    main()
