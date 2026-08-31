from learnings.agentic_chatbot_backend import chatbot 

from langchain_core.messages import HumanMessage , BaseMessage
import streamlit as st 

import uuid 

#generate a uniq threadID for each new conversation
def generate_thread_id() :
    return str(uuid.uuid4())

#Add a new threadID to the conversation list
def add_thread(thread_id) :

    if thread_id not in st.session_state['chat_threads'] :
        st.session_state['chat_threads'].append(thread_id)

# create a complete new caht conversation
def reset_chat() :

    st.session_state['thread_id'] = generate_thread_id()

    #clear current chat messages from UI
    st.session_state['message_history'] = []

    # add the new thread to conv list 
    add_thread(st.session_state["thread_id"])

# Load a previous conversation from the LangGraph checkpointer
def load_conversation(thread_id)  :

    state = chatbot.get_state(config={
        "configurable" : {
            'thread_id' : thread_id
        }
    })

    return state.values.get('messages' , [])

###### TITLE ###########
st.title('Agentic Chatbot with Langgraph')

config1 = {
    'configurable' : {
        'thread_id' : 'thread-1'
    }
}

# session state
if 'message_history' not in st.session_state :
    st.session_state['message_history'] = []

# create a new thread id when the app run for the 1st time
if 'thread_id' not in st.session_state :
    st.session_state["thread_id"] = generate_thread_id()

# create a list for storing all conversation thread IDs
if "chat_threads" not in st.session_state :
    st.session_state['chat_threads'] = []

# Add the current thread to the conversation list
add_thread(st.session_state["thread_id"])





###### sidebar #####
st.sidebar.title('My chats')


if st.sidebar.button('New Chat') :
    
    # Reset the current chat and create a new thread
    reset_chat()
    # Rerun the Streamlit app to update the interface
    st.rerun()


# loading conversation from history
for message in st.session_state["message_history"] :
    with st.chat_message(message['role']) :
        st.text(message['content'])


user_input = st.chat_input("type here")

if user_input :

    # add the user message in to message_istory
    st.session_state['message_history'].append({
        'role' : 'user' ,
        'content' : user_input
    })
    with st.chat_message('user') :
        st.text(user_input)


    with st.chat_message("assistant") : 

        ai_message = st.write_stream(
            message_chunk for message_chunk , metadata in chatbot.stream(
                {
                    'messages' : [HumanMessage(content=user_input)]
                } , config= config1 , stream_mode= 'messages'
            )
        )
    st.session_state['message_history'].append({
        'role' : 'assistant' ,
        'content' : ai_message
    })

