import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import os
import re
from dotenv import load_dotenv
# -----------------------------
# EMAIL CONFIGURATION
# -----------------------------
load_dotenv()

SENDER_EMAIL = os.getenv("SENDER_EMAIL")
APP_PASSWORD = os.getenv("APP_PASSWORD")


# ==========================================
# EMAIL VALIDATION
# ==========================================

def is_valid_email(email: str) -> bool:
    """Returns True if the email address looks valid."""
    pattern = r'^[\w\.-]+@[\w\.-]+\.\w{2,}$'
    return bool(re.match(pattern, email.strip()))


def send_summary_email(receiver_email, summary):

    try:

        message = MIMEMultipart()

        message["From"] = SENDER_EMAIL
        message["To"] = receiver_email
        message["Subject"] = "RAG Chatbot - Answer Summary"

        message.attach(MIMEText(summary, "plain"))

        server = smtplib.SMTP("smtp.gmail.com", 587)

        server.starttls()

        server.login(
            SENDER_EMAIL,
            APP_PASSWORD
        )

        server.sendmail(

            SENDER_EMAIL,

            receiver_email,

            message.as_string()

        )

        server.quit()

        return True, "Email sent successfully."

    except Exception as e:

        return False, str(e)


# ==========================================
# SEND FULL CONVERSATION EMAIL
# ==========================================

def send_conversation_email(receiver_email, conversation_history):
    """Emails the complete formatted conversation history."""

    try:

        lines = ["RAG Chatbot - Full Conversation\n" + "="*50]

        for i, chat in enumerate(conversation_history, 1):
            lines.append(f"\n[{i}] {chat['role']}:\n{chat['message']}")

        body = "\n".join(lines)

        message = MIMEMultipart()
        message["From"] = SENDER_EMAIL
        message["To"] = receiver_email
        message["Subject"] = "RAG Chatbot - Full Conversation History"
        message.attach(MIMEText(body, "plain"))

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, APP_PASSWORD)
        server.sendmail(SENDER_EMAIL, receiver_email, message.as_string())
        server.quit()

        return True, "Conversation emailed successfully."

    except Exception as e:

        return False, str(e)