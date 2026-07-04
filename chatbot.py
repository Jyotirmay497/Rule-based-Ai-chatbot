import datetime

def get_response(user_input: str) -> str:
    user_input = user_input.lower().strip()

    # Exit commands
    if user_input in ("bye", "goodbye", "exit", "quit"):
        return "exit"

    # Greetings
    if user_input in ("hi", "hello", "hey"):
        return "Hello! How can I help you today?"

    # Ask name
    if user_input.startswith("my name is ") or user_input.startswith("i am "):
        # quick extraction of name
        name = user_input.split(maxsplit=2)[-1]
        return f"Nice to meet you, {name.capitalize()}!"

    if "your name" in user_input or "who are you" in user_input:
        return "I am RuleBot, a simple rule-based chatbot."

    # Basic Q&A
    if "how are you" in user_input:
        return "I'm just a bot, but I'm doing fine. How about you?"

    if "time" in user_input:
        return datetime.datetime.now().strftime("The current time is %I:%M %p.")

    if "date" in user_input:
        return datetime.date.today().strftime("Today's date is %B %d, %Y.")

    if "thank" in user_input:
        return "You're welcome!"

    # Default fallback
    return "Sorry, I didn't understand that. Try asking something else or type 'bye' to exit."

def chat():
    print("🤖 RuleBot: Hi! Type 'bye' to exit.")
    while True:
        user = input("You: ")
        reply = get_response(user)
        if reply == "exit":
            print("🤖 RuleBot: Goodbye! Have a great day.")
            break
        print(f"🤖 RuleBot: {reply}")

if __name__ == "__main__":
    chat()