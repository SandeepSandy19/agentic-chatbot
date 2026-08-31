import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from typing_extensions import TypedDict , Annotated 

from langgraph.graph import StateGraph , START , END 
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage , HumanMessage

from langchain_openai import ChatOpenAI

from langgraph.checkpoint.memory import MemorySaver

from dotenv import load_dotenv
load_dotenv()

import os
# Retrieve the API key
openrouter_key = os.getenv("OPENROUTER_API_KEY")


llm = ChatOpenAI(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    model_kwargs={
        "extra_body": {
            "reasoning": {"enabled": True}
        }
    }
)

# define state 
class ChatState(TypedDict) :

    messages : Annotated[list[BaseMessage] , add_messages]

# chat node
def chat_node(state : ChatState) :

    messages = state['messages']

    response = llm.invoke(messages)

    return {'messages' : [response]}

# add edges
# creating Graph
checkpoint = MemorySaver()

graph = StateGraph(ChatState)

graph.add_node('chat_node' , chat_node)

graph.add_edge(START , 'chat_node')
graph.add_edge('chat_node' , END)

chatbot = graph.compile(checkpointer= checkpoint)


