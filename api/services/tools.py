import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from langchain_core.tools import tool

from api.core.config import settings


@tool
def send_email(recipient: str, subject: str, body: str) -> str:
    """
    Sends an email to the specified recipient using SMTP.
    Use this when the user explicitly asks to send an email or notify someone.
    ALWAYS ask for confirmation before calling this tool unless the user has already confirmed.
    """
    if not settings.SMTP_USERNAME or not settings.SMTP_PASSWORD:
        return "Error: SMTP credentials are not configured in the server."

    try:
        msg = MIMEMultipart()
        msg['From'] = settings.SMTP_USERNAME
        msg['To'] = recipient
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))

        server = smtplib.SMTP(settings.SMTP_SERVER, settings.SMTP_PORT)
        server.starttls()
        server.login(settings.SMTP_USERNAME, settings.SMTP_PASSWORD)
        text = msg.as_string()
        server.sendmail(settings.SMTP_USERNAME, recipient, text)
        server.quit()

        print(f"[ACTION] Sent Real Email to {recipient} | Subject: {subject}")
        return f"Email sent successfully to {recipient}."
    except Exception as e:
        print(f"[ERROR] Failed to send email: {e}")
        return f"Failed to send email: {e}"
