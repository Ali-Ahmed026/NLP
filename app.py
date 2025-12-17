import streamlit as st
from chatbot import chatbot_reply

# Streamlit UI for University Chatbot
# Chat history is stored in Streamlit's session_state

def main():
    st.title("🎓 University Chatbot")
    st.write("Ask me anything about admissions, courses, fees, library, and more!")

    # Initialize chat history in session_state if not present
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    # Use a form to avoid continuous reruns after text submission
    with st.form(key="chat_form", clear_on_submit=True):
        user_input = st.text_input("You:", "", key="user_input")
        submitted = st.form_submit_button("Send")

    if submitted and user_input:
        bot_reply = chatbot_reply(user_input)
        st.session_state.chat_history.append((user_input, bot_reply))

    # Display the conversation history
    if st.session_state.chat_history:
        st.subheader("Chat History")
        for i, (user, bot) in enumerate(st.session_state.chat_history):
            st.markdown(f"**You:** {user}")
            st.markdown(f"**Chatbot:** {bot}")

    # Option to reset chat
    if st.button("Reset Chat"):
        st.session_state.chat_history = []
        st.rerun()

if __name__ == "__main__":
    main()

