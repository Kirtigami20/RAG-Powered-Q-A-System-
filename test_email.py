from tools import send_summary_email

summary = """
This is a test email from my RAG chatbot.

If you received this email, the email tool is working correctly.
"""

receiver = input("Enter your email: ")

success, message = send_summary_email(receiver, summary)

print(message)