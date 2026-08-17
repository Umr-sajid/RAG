# NovaMart — Complete Agentic RAG Test Dataset

This dataset simulates the full NovaMart business for testing an agentic RAG
assistant that has to work across structured product data + structured order
data + semantic FAQ knowledge + business policies + intent examples.

## File Purpose
- 01_products.txt         Product catalog: 595 products with IDs, names,
                          categories, stock availability, prices and warranty.
- 02_order_tracking.txt   1,000 orders with customer name, phone and status.
- 03_faq_questions_answers.txt  300 FAQ question/answer records.
- 04_policies.txt         Returns, refunds, cancellation, shipping, warranty,
                          payment and support policies.
- 05_intent_examples.txt  Example queries per intent: product search, price,
                          availability, tracking, delivery, returns, refunds,
                          warranty, glossary and how-the-assistant-works.

## Format Notes
Products and orders use pipe-delimited tables (the RAG indexes them row-wise).
Product names follow "NovaGear <Family> <Model>" so family detection works
(e.g. "Gaming Mouse", "Mechanical Keyboard", "Monitor").

## Business
NovaMart sells mice, keyboards, gaming gear, headsets, webcams, USB
accessories, storage, chargers, monitors, laptops, tablets and more.
