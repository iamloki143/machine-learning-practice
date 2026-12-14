import os
import asyncio
import hashlib
from getpass import getpass
import chromadb
from pypdf import PdfReader
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

#Get API KEY and Model selection
api_key=getpass("Enter your apikey:")


orders = {

    # First customer's order information
    "ORD1001": {
        "customer_email": "customer1@example.com",
        "product": "Laptop",
        "order_status": "Delivered",
        "delivery_date": "2026-12-08",
        "payment_status": "Paid"
    },

    # Second customer's order information
    "ORD1002": {
        "customer_email": "customer2@example.com",
        "product": "Headphones",
        "order_status": "Delivered",
        "delivery_date": "2026-12-07",
        "payment_status": "Paid"
    },

    # Third customer's order information
    "ORD1003": {
        "customer_email": "customer3@example.com",
        "product": "Mobile Phone",
        "order_status": "Shipped",
        "delivery_date": "Not delivered yet",
        "payment_status": "Paid"
    }
}


def verify_order(order_id: str, customer_email: str):
    order_id = order_id.strip().upper()
    customer_email = customer_email.strip().lower()
    if order_id not in orders:
        return "Order not found. Please check the order ID."
    order = orders[order_id]
    if customer_email != order["customer_email"]:
        return "Email verification failed. Please check your email."
    return f"""
    ORDER VERIFIED SUCCESSFULLY

    Order ID: {order_id}
    Product: {order['product']}
    Order Status: {order['order_status']}
    Delivery Date: {order['delivery_date']}
    Payment Status: {order['payment_status']}

    These details are from our sample company database.
    """
print("\nPreparing company policy database...")
chroma_client = chromadb.PersistentClient(
    path="./company_policy_database"
)

embedding_function = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)


policy_collection = chroma_client.get_or_create_collection(
    name="ecommerce_company_policies",
    embedding_function=embedding_function
)
PDF_FOLDER = "./company_policies"


def split_into_chunks(text, chunk_size=1000, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def load_company_pdfs():
    os.makedirs(PDF_FOLDER, exist_ok=True)
    pdf_files = [
        file for file in os.listdir(PDF_FOLDER)
        if file.lower().endswith(".pdf")
    ]
    documents = []
    ids = []
    metadatas = []
    for pdf_file in pdf_files:
        pdf_path = os.path.join(PDF_FOLDER, pdf_file)
        reader = PdfReader(pdf_path)
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            chunks = split_into_chunks(page_text)
            for chunk_number, chunk in enumerate(chunks):
                unique_text = (
                    f"{pdf_file}_{page_number}_{chunk_number}"
                )
                document_id = hashlib.md5(
                    unique_text.encode("utf-8")
                ).hexdigest()
                documents.append(chunk)
                ids.append(document_id)
                metadatas.append({
                    "source": pdf_file,
                    "page": page_number
                })
    if documents:
        policy_collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )

        print(f"Loaded {len(documents)} PDF sections.")
    return len(documents)


sample_policies = [

    """
    REFUND POLICY:

    Customers may request a refund within 7 days
    of receiving the product.

    The company must check the return conditions
    before approving the refund.
    """,

    """
    DAMAGED PRODUCT POLICY:

    Customers should report a damaged product
    within 48 hours of delivery.

    Customers may need to provide photographs
    or other evidence.

    Verified damaged products may qualify
    for a refund or replacement.
    """,

    """
    RETURN POLICY:

    The product and order details must be checked
    before a return or refund is approved.

    Some products may have special return conditions.
    """,

    """
    REFUND PROCESSING POLICY:

    An approved refund is returned through
    the original payment method.

    The processing time depends on the payment provider.

    Support employees must not promise an exact refund date
    without confirmation.
    """
]



def add_sample_policies():
    sample_ids = [
        "sample_policy_1",
        "sample_policy_2",
        "sample_policy_3",
        "sample_policy_4"
    ]
    sample_metadata = [
        {"source": "Sample Refund Policy", "page": 1},
        {"source": "Sample Damaged Product Policy", "page": 1},
        {"source": "Sample Return Policy", "page": 1},
        {"source": "Sample Refund Processing Policy", "page": 1}
    ]

    policy_collection.upsert(
        ids=sample_ids,
        documents=sample_policies,
        metadatas=sample_metadata
    )

    print("Sample company policies are ready.")

pdf_count = load_company_pdfs()
if pdf_count == 0:

    print("No readable PDF text found.")

    add_sample_policies()



def search_company_policies(question: str):
    results = policy_collection.query(

        query_texts=[question],

        n_results=min(4, policy_collection.count())
    )
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    if not documents:

        return "No relevant company policy information was found."
    retrieved_information = []
    for document, metadata in zip(documents, metadatas):
        source = metadata.get("source", "Unknown document")
        page = metadata.get("page", "Unknown")
        retrieved_information.append(
            f"""
            SOURCE: {source}

            PAGE: {page}

            POLICY INFORMATION:

            {document}
            """
        )

    return "\n".join(retrieved_information)

model_client = OpenAIChatCompletionClient(
    model="gpt-4.1",
    api_key=api_key,
    temperature=0
)

investigation_agent = AssistantAgent(
    name="Customer_Investigation_Agent",
    model_client=model_client,
    tools=[verify_order],
    max_tool_iterations=3,
    system_message="""
    You are Agent 1: Customer Investigation Agent.
    You work for an online shopping company.
    YOUR MAIN JOB:
    Talk to the customer and understand the problem.
    FOLLOW THESE RULES:
    1. Welcome the customer politely.
    2. Ask only ONE question at a time.
    3. First ask for the order ID.
    4. Next ask for the registered email address.
    5. Use the verify_order tool to check the order.
    6. Never make up order information.
    7. If the order details are incorrect,
       ask the customer to check them.
    8. Ask what problem happened with the product.
    9. Ask when the customer noticed the problem.
    10. Ask whether the customer has photographs or evidence.
    11. Collect all important information before finishing.
    IMPORTANT:
    Do not approve or reject refunds.
    Your job is only to investigate the problem.
    AFTER INVESTIGATION:
    Prepare a report containing:
    CUSTOMER COMPLAINT:
    ORDER VERIFICATION:
    PRODUCT:
    DELIVERY STATUS:
    DELIVERY DATE:
    PAYMENT STATUS:
    REPORTED PROBLEM:
    WHEN PROBLEM WAS NOTICED:
    EVIDENCE AVAILABLE:
    MISSING INFORMATION:
    When the investigation is complete,
    add this exact marker at the end:
    CASE_READY_FOR_POLICY_REVIEW
    If important information is missing,
    continue asking the customer questions.
    """
)

resolution_agent = AssistantAgent(
    name="Policy_Research_Resolution_Agent",
    model_client=model_client,
    tools=[search_company_policies],
    max_tool_iterations=3,
    system_message="""
    You are Agent 2: Policy Research and Resolution Agent.
    Agent 1 will send you the customer investigation report.
    YOUR MAIN JOB:
    Read the investigation report.
    Search the company policies.
    Compare the customer information with company rules.
    FOLLOW THESE RULES:
    1. Read the complete investigation report.
    2. Understand the customer's problem.
    3. Use the search_company_policies tool.
    4. Retrieve the relevant company rules from ChromaDB.
    5. Compare the retrieved policies with the order information.
    6. Identify which conditions are satisfied.
    7. Identify what information is still missing.
    8. Recommend the next action.
    POSSIBLE RECOMMENDATIONS:
    - Refund may be eligible, after required checks.
    - Replacement may be suitable.
    - Ask the customer for more information.
    - Send the case to a human support employee.
    - Explain why the request does not meet the policy.
    FINAL REPORT:
    CUSTOMER ISSUE:
    ORDER VERIFICATION:
    RETRIEVED COMPANY POLICIES:
    POLICY SOURCES:
    CONDITIONS SATISFIED:
    MISSING INFORMATION:
    RECOMMENDED ACTION:
    REASON:
    CUSTOMER RESPONSE:
    IMPORTANT:
    Never invent company policies.
    Never invent order information.
    Use the retrieved policy information as evidence.
    Mention the PDF name and page number when available.
    Never say that a refund has already been processed.
    Only recommend a decision.
    A human employee must approve a real refund.
    """
)

async def main():
    print("\n========================================")
    print(" E-COMMERCE AI CUSTOMER SUPPORT SYSTEM")
    print("========================================")
    print("\nAgent 1 is ready to investigate your problem.")

    result = await investigation_agent.run(
        task="""
        Start a new customer support conversation.
        Greet the customer.
        Ask the first question.
        Remember to ask only one question at a time.
        """
    )
    agent_reply = result.messages[-1].content

    print("\nAGENT 1:\n", agent_reply)
    while "CASE_READY_FOR_POLICY_REVIEW" not in str(agent_reply):
        customer_reply = input("\nCUSTOMER: ").strip()
        if customer_reply.lower() in ["exit", "quit"]:
            print("\nCustomer ended the conversation.")
            return
        result = await investigation_agent.run(
            task=customer_reply
        )
        agent_reply = result.messages[-1].content

        print("\nAGENT 1:\n", agent_reply)
        print("\n========================================")
    print(" INVESTIGATION COMPLETED")
    print(" HANDING THE CASE TO AGENT 2")
    print("========================================")
    investigation_report = str(agent_reply).replace(
        "CASE_READY_FOR_POLICY_REVIEW", ""
    )

    resolution_result = await resolution_agent.run(
        task=f"""
        Agent 1 has completed the customer investigation.
        Here is the investigation report:
        {investigation_report}
        Now search the relevant company policies
        using your policy retrieval tool.
        Compare the customer information with the policies.
        Prepare the final customer support recommendation.
        """
    )

    final_report = resolution_result.messages[-1].content

    print("\n========================================")
    print(" AGENT 2: FINAL CUSTOMER SUPPORT REPORT")
    print("========================================")
    print(final_report)


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\nProgram stopped by the user.")

    finally:
        asyncio.run(model_client.close())