
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver


# 1. Load API key from .env
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not found. Check your .env file.")


# 2. Connect Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0.3
)


# 3. Create a tool for the AI agent
@tool
def make_study_plan(subject: str, days: int = 7) -> str:
    """Create a beginner-friendly day-by-day study plan for a subject."""

    days = max(1, min(days, 14))

    activities = [
        "Understand the basic concepts",
        "Learn important technical terms",
        "Study practical examples",
        "Write and understand simple code",
        "Practise with small exercises",
        "Build a mini project",
        "Revise and answer interview questions"
    ]

    plan = []

    for day in range(days):
        activity = activities[day % len(activities)]
        plan.append(
            f"Day {day + 1}: {activity} in {subject}"
        )

    return "\n".join(plan)


# 4. Create the AI agent
agent = create_agent(
    model=model,
    tools=[make_study_plan],
    system_prompt="""
    You are an AI and Machine Learning Learning Mentor.

    Your job is to help beginners understand:
    - Python
    - Machine Learning
    - Deep Learning
    - Generative AI
    - Large Language Models
    - LangChain
    - AI Agents

    Instructions:
    1. Explain everything in simple English.
    2. Explain technical words when necessary.
    3. Give practical examples and code.
    4. Answer follow-up questions using conversation history.
    5. If the user requests a study plan, use the make_study_plan tool.
    6. Be friendly, patient and helpful.
    """,
    checkpointer=InMemorySaver()
)


# 5. Keep the conversation running
config = {
    "configurable": {
        "thread_id": "learning-session-1"
    }
}

print("\n===================================")
print("       AI/ML LEARNING MENTOR")
print("===================================")
print("Ask me anything about AI and ML.")
print("Type 'exit' to stop the conversation.")
print("-----------------------------------")


while True:

    # Take your question from the terminal
    query = input("\nYou: ").strip()

    # Exit condition
    if query.lower() in ["exit", "quit", "q"]:
        print("\nAI Mentor: Goodbye! Keep learning!")
        break

    if not query:
        print("Please enter a question.")
        continue

    try:
        # Send question to the agent
        response = agent.invoke(
            {
                "messages": [
                    {"role": "user", "content": query}
                ]
            },
            config=config
        )

        # Get the latest AI response
        answer = response["messages"][-1].content

        print("\nAI Mentor:", answer)

    except Exception as error:
        print("\nSomething went wrong:", error)






