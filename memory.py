conversation_history = []
MAX_HISTORY = 20  # Keep last 20 messages (10 full user + assistant turns)


def add_message(role, message):
    # Add new message
    conversation_history.append({
        "role": role,
        "message": message
    })
    # Trim in pairs to always preserve complete user→assistant turns
    while len(conversation_history) > MAX_HISTORY:
        
        # Remove the two oldest messages (one user + one assistant turn)
        conversation_history.pop(0)
        if conversation_history:
            conversation_history.pop(0)


def get_history():

    history = ""

    for chat in conversation_history:

        history += f"{chat['role']}: {chat['message']}\n"

    return history


def get_previous_history():
    """Return conversation history excluding the current (last) message."""

    if len(conversation_history) <= 1:

        return ""

    history = ""

    for chat in conversation_history[:-1]:

        history += f"{chat['role']}: {chat['message']}\n"

    return history


def clear_history():

    conversation_history.clear()
