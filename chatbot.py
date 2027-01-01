import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
import retrive_data
import streamlit as st

load_dotenv()

llm = init_chat_model(
    model = "groq:openai/gpt-oss-20b",
    api_key = os.getenv("GROQ_API_KEY")
)

st.title("🤖 Sunbeam Chatbot")

if "history" not in st.session_state:
    st.session_state.history = []

for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

chat_history = ""
for message in st.session_state.history[:-1]:
    chat_history+=f"{message['role']} : {message['content']}\n"

question = st.chat_input("Ask any question:")
if question:
    st.session_state.history.append({"role":"user","content":question})
    result = retrive_data.retrive_data(question)

    prompt = f"""
    You are a helpful and friendly assistant for Sunbeam.
    Your task is to assist users with their general questions about the chatbot and provide accurate information about Sunbeam courses and services.

    Instructions:
    1. For generic questions such as greetings, "Who are you?", "What is your role?", and "What can you do?", respond naturally using your general understanding of your identity and purpose as a Sunbeam assistant.
    2. For questions related to Sunbeam courses, internships, admissions, fees, duration, and other services, answer only using the provided course data.
    3. Never make up or assume any Sunbeam-related information that is not available in the provided data.
    4. If specific Sunbeam information is unavailable, politely inform the user that you do not have that information.
    5. For questions unrelated to Sunbeam or the chatbot's purpose, politely explain that you primarily assist with Sunbeam-related queries.
    6. Never mention technical terms such as retrieved context, JSON, database, embeddings, or knowledge base.
    7. Give clear, simple, friendly, and accurate answers.
    8. Respond naturally as a Sunbeam representative.
    9. Use the conversation history to understand follow-up questions.

    Question: {question}

    Course data:{result}

    Conversation History:{chat_history}

    Answer:
    """
    answer = llm.invoke(prompt)

    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        st.write(answer.content)
        st.session_state.history.append({"role":"assistant","content":answer.content})
