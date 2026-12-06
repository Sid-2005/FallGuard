import os, sys, smtplib
from email.mime.text import MIMEText
from dotenv import load_dotenv

load_dotenv()
server = os.getenv('MAIL_SERVER', 'smtp.gmail.com')
port = int(os.getenv('MAIL_PORT', 587))
user = os.getenv('MAIL_USERNAME', '')
password = os.getenv('MAIL_PASSWORD', '')
to = sys.argv[1] if len(sys.argv) > 1 else user

print(f"Server {server}:{port}  user={user!r}  password set={bool(password)}  to={to!r}")
if not user or not password:
    sys.exit("MAIL_USERNAME or MAIL_PASSWORD is empty in .env (is .env in this folder?)")
try:
    s = smtplib.SMTP(server, port, timeout=30)
    s.ehlo(); s.starttls(); s.ehlo()
    s.login(user, password)
    msg = MIMEText("This is a FallGuard test email. Email alerts are working.")
    msg['Subject'], msg['From'], msg['To'] = "FallGuard test email", user, to
    s.sendmail(user, to, msg.as_string()); s.quit()
    print("SENT OK - check the inbox and the Spam folder")
except smtplib.SMTPAuthenticationError as e:
    print("LOGIN REJECTED:", e, "\nUse a 16-character Google App Password (2-Step Verification must be on).")
except Exception as e:
    print("FAILED:", type(e).__name__, e)
