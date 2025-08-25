from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-120b",
    task="text-generation",
    max_new_tokens=10
)
model=ChatHuggingFace(llm=llm)

chat_history = [
    SystemMessage(content="You are a helpful assistant that have great info about cryptograpy.")
]

while True:
    user=input("ME: ")
    chat_history.append(HumanMessage(content=user))
    if user.lower()=="exit":
        break
    result=model.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    chat_history.append(result.content)
    print(f"AI: {result.content}")