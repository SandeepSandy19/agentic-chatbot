from importlib import metadata

from learnings.agentic_chatbot_backend import chatbot 

from langchain_core.messages import HumanMessage , BaseMessage
import streamlit as st 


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

