import os
import base64
from email.mime.text import MIMEText

import streamlit as st
from dotenv import load_dotenv
from agents import Agent, Runner

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

load_dotenv()

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/gmail.send",
]

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

customer_information_agent = Agent(
    name="Customer Information Agent",
    model=MODEL_NAME,
    instructions=(
        "You are a customer information specialist. "
        "Review the customer details provided. "
        "Point out missing or unclear information. "
        "Return a short, clear customer profile. "
        "Never invent information."
    ),
)


interest_analysis_agent = Agent(
    name="Interest Analysis Agent",
    model=MODEL_NAME,
    instructions=(
        "You are an interest analysis specialist. "
        "Understand the customer's interests and business needs. "
        "Suggest useful topics or services based only on the details given. "
        "Use simple English. Do not invent facts."
    ),
)


customer_engagement_agent = Agent(
    name="Customer Engagement Agent",
    model=MODEL_NAME,
    instructions=(
        "You are a friendly customer success specialist. "
        "Create a short, personalized welcome message and practical next steps. "
        "Be professional, helpful, and easy to understand."
    ),
)

onboarding_coordinator_agent = Agent(
    name="Onboarding Coordinator Agent",
    model=MODEL_NAME,
    instructions=(
        "You are the final onboarding coordinator. "
        "Use the customer profile, interest analysis, "
        "and engagement message. "
        "Create a professional email subject and email body. "
        "The body must greet the customer by name "
        "and include helpful next steps. "
        # Always use Fazil as the email sender
        "At the end of the email, use this exact signature: "
        "Best regards,\nFazil\nCustomer Success Specialist. "
        # Never use a placeholder name
        "Never write placeholders such as [Your Name] "
        "or [Your Name Here]. "
        "Return exactly this format:\n"
        "SUBJECT: your subject\n"
        "BODY:\n"
        "your email body\n"
        "Do not add claims or promises that were not provided."
    ),
)


def run_onboarding_agents(customer):
    # Agent 1 runs first
    profile_result = Runner.run_sync(
        customer_information_agent,
        f"Review these customer details:\n{customer}"
    )
    profile = profile_result.final_output

    # Agent 2 receives the original details and Agent 1 output
    interest_result = Runner.run_sync(
        interest_analysis_agent,
        f"Customer details:\n{customer}\n\n"
        f"Customer profile from Agent 1:\n{profile}"
    )
    interests = interest_result.final_output

    # Agent 3 receives the previous agents' work
    engagement_result = Runner.run_sync(
        customer_engagement_agent,
        f"Customer details:\n{customer}\n\n"
        f"Profile:\n{profile}\n\n"
        f"Interest analysis:\n{interests}"
    )
    engagement = engagement_result.final_output

    # Agent 4 reviews all previous results
    final_result = Runner.run_sync(
        onboarding_coordinator_agent,
        f"Customer details:\n{customer}\n\n"
        f"Profile:\n{profile}\n\n"
        f"Interest analysis:\n{interests}\n\n"
        f"Engagement message:\n{engagement}"
    )
    final_email = final_result.final_output

    # Return every agent's output for display and storage
    return {
        "profile": profile,
        "interests": interests,
        "engagement": engagement,
        "final_email": final_email,
    }

def get_google_services():
    # credentials.json comes from your Google Cloud project.
    # token.json is created after you approve Google's login screen.
    credentials = None

    if os.path.exists("token.json"):
        credentials = Credentials.from_authorized_user_file(
            "token.json", SCOPES
        )

    # Refresh expired access when possible
    if credentials and credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())

    # Ask the account owner to sign in and approve access the first time
    if not credentials or not credentials.valid:
        flow = InstalledAppFlow.from_client_secrets_file(
            "credentials.json", SCOPES
        )
        credentials = flow.run_local_server(port=0)

        # Save the token locally. Never upload this file to GitHub.
        with open("token.json", "w", encoding="utf-8") as token_file:
            token_file.write(credentials.to_json())

    sheets_service = build("sheets", "v4", credentials=credentials)
    gmail_service = build("gmail", "v1", credentials=credentials)

    return sheets_service, gmail_service

def save_to_google_sheet(customer, agent_results):
    spreadsheet_id = os.getenv("GOOGLE_SHEET_ID")

    if not spreadsheet_id:
        raise ValueError("Add GOOGLE_SHEET_ID to your .env file.")

    sheets_service, _ = get_google_services()

    # These columns should match the first row in your Google Sheet
    row = [
        customer["name"],
        customer["email"],
        customer["company"],
        customer["location"],
        customer["interests"],
        agent_results["profile"],
        agent_results["interests"],
        agent_results["engagement"],
        agent_results["final_email"],
    ]

    sheets_service.spreadsheets().values().append(
        spreadsheetId=spreadsheet_id,
        range="Leads!A:I",
        valueInputOption="RAW",
        insertDataOption="INSERT_ROWS",
        body={"values": [row]},
    ).execute()


def send_welcome_email(customer_email, final_email):
    _, gmail_service = get_google_services()

    # Separate the subject and body prepared by Agent 4
    subject = "Welcome to our company"
    body = final_email

    lines = final_email.splitlines()
    for line in lines:
        if line.strip().upper().startswith("SUBJECT:"):
            subject = line.split(":", 1)[1].strip()
            break

    if "BODY:" in final_email:
        body = final_email.split("BODY:", 1)[1].strip()

    message = MIMEText(body, "plain", "utf-8")
    message["to"] = customer_email
    message["subject"] = subject

    # Gmail API expects the email to be base64url encoded
    encoded_message = base64.urlsafe_b64encode(
        message.as_bytes()
    ).decode("utf-8")

    gmail_service.users().messages().send(
        userId="me",
        body={"raw": encoded_message},
    ).execute()

st.set_page_config(
    page_title="AI Customer Onboarding",
    layout="centered",
)

st.title("Smart AI Customer Onboarding")
st.write(
    "Four AI agents understand a new customer, save the lead "
    "to Google Sheets, and send a personalized welcome email."
)

st.info(
    "Demo note: the company account owner authorizes Google access. "
    "Customers should never enter their Google password here."
)

with st.form("customer_form"):
    st.subheader("Customer information")

    name = st.text_input("Full name")
    email = st.text_input("Email address")
    company = st.text_input("Company name")
    location = st.text_input("Location")
    interests = st.text_area(
        "Interests and requirements",
        placeholder="Example: AI automation, customer support, analytics"
    )

    permission = st.checkbox(
        "I agree to have my details saved and receive a welcome email."
    )

    submitted = st.form_submit_button("Start customer onboarding")

if submitted:
    # Basic checks before calling the AI agents
    if not all([name.strip(), email.strip(), interests.strip()]):
        st.error("Please enter your name, email address, and interests.")
    elif "@" not in email or "." not in email.split("@")[-1]:
        st.error("Please enter a valid email address.")
    elif not permission:
        st.error("Please provide consent before saving or emailing.")
    else:
        customer = {
            "name": name.strip(),
            "email": email.strip(),
            "company": company.strip(),
            "location": location.strip(),
            "interests": interests.strip(),
        }

        try:
            with st.spinner("Our four AI agents are working..."):
                results = run_onboarding_agents(customer)

            st.success("All four AI agents completed the onboarding.")

            st.subheader("Agent results")
            st.markdown("**Agent 1 - Customer profile**")
            st.write(results["profile"])

            st.markdown("**Agent 2 - Interest analysis**")
            st.write(results["interests"])

            st.markdown("**Agent 3 - Customer engagement**")
            st.write(results["engagement"])

            st.markdown("**Agent 4 - Final email**")
            st.write(results["final_email"])

            # Save first. Send email only if saving succeeds.
            with st.spinner("Saving customer details to Google Sheets..."):
                save_to_google_sheet(customer, results)

            st.success("Customer details saved to Google Sheets.")

            with st.spinner("Sending the welcome email..."):
                send_welcome_email(email.strip(), results["final_email"])

            st.success(f"Welcome email sent to {email.strip()}.")

        except Exception as error:
            st.error(f"Something went wrong: {error}")
            st.warning(
                "Check your API key, Google OAuth setup, sheet tab name, "
                "permissions, and internet connection. If the sheet save "
                "succeeded before the email failed, do not submit again "
                "without checking the sheet first."
            )