import os
import pickle
import numpy as np
from typing import TypedDict, List
from dotenv import load_dotenv

# LangChain / LangGraph Imports
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, END

load_dotenv()

# 1. Load the ML Model (Hybrid AI)
with open("screener_model.pkl", "rb") as f:
    screener_model = pickle.load(f)

# 2. Define the State
class InterviewState(TypedDict):
    candidate_stats: List[float] # [Exp, Python, Docker]
    resume_text: str
    messages: List[any]
    question_count: int
    decision: str

# 3. Define Nodes
llm = ChatOpenAI(model="gpt-4o-mini")

def node_screen_candidate(state: InterviewState):
    """Uses Sklearn model to decide if we even interview."""
    stats = np.array([state['candidate_stats']])
    prediction = screener_model.predict(stats)[0]
    
    if prediction == 0:
        return {"decision": "REJECT", "messages": [AIMessage(content="Auto-Rejected by ML Model.")]}
    else:
        return {"decision": "INTERVIEW"}

def node_interviewer(state: InterviewState):
    """Generates a question based on resume text."""
    # Simple context management
    conversation = state['messages']
    
    if state['question_count'] >= 3:
        return {"decision": "HIRE"}
        
    prompt = f"""
    You are a technical interviewer. 
    Resume Context: {state['resume_text']}
    
    Ask a relevant technical question based on the resume. 
    If this is not the first question, acknowledge the previous answer in the history.
    """
    
    # In a real app, we'd append user input here. 
    # For simulation, the LLM just generates the *next* question.
    response = llm.invoke([SystemMessage(content=prompt)] + conversation)
    
    return {
        "messages": [response], 
        "question_count": state['question_count'] + 1,
        "decision": "CONTINUE"
    }

# 4. Build the Graph
builder = StateGraph(InterviewState)

builder.add_node("screener", node_screen_candidate)
builder.add_node("interviewer", node_interviewer)

builder.set_entry_point("screener")

# Conditional Logic
def router(state: InterviewState):
    if state['decision'] == "REJECT":
        return END
    elif state['decision'] == "HIRE":
        return END
    else:
        return "interviewer"

builder.add_conditional_edges("screener", router)

# To break the loop for the demo, we need a conditional edge out of interviewer
def interview_router(state: InterviewState):
    if state['question_count'] >= 3:
        return END
    return "interviewer"

# Re-routing the interviewer edge
builder.add_conditional_edges("interviewer", interview_router)

app = builder.compile()

# 5. Run the Simulation
print("--- Starting AI Recruiter ---")
candidate_input = {
    "candidate_stats": [4.0, 8.0, 7.0], # 4 Years exp (Should Pass ML)
    "resume_text": "I am a Python expert with experience in FastAPI and Docker.",
    "messages": [],
    "question_count": 0,
    "decision": "PENDING"
}

output = app.invoke(candidate_input)
for msg in output['messages']:
    if isinstance(msg, AIMessage):
        print(f"🤖 Recruiter: {msg.content}")