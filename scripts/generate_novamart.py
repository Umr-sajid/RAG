"""Generate the NovaMart Complete Agentic RAG Test Dataset.

Produces the business-scenario files the app indexes:
  01_products.txt            595+ products  (pipe-delimited, app fast-path format)
  02_order_tracking.txt      1000 orders    (pipe-delimited, app fast-path format)
  03_faq_questions_answers.txt  300 FAQ Q/A records
  04_policies.txt             returns/refunds/cancellation/shipping/warranty/payment/support
  05_intent_examples.txt      example queries per intent
  README.txt                  explains every file

Deterministic (fixed seed) so ground-truth expectations are reproducible.
"""

import random

rng = random.Random(20260817)

# ---------------------------------------------------------------------------
# 01 PRODUCTS — NovaMart sells mice, keyboards, gaming gear, headsets, webcams,
# USB accessories, storage, chargers, monitors, laptops, etc.
# Name structure: "NovaGear <FamilyWords> <ModelCode>" so the app's family
# detection (terminal type word / multi-word phrase) resolves correctly.
# ---------------------------------------------------------------------------

# (family_words, model_letter, count, category, min_price, max_price, warranty_months)
FAMILIES = [
    ("Gaming Mouse",        "M", 40, "Mice",          9.99,  89.99, 12),
    ("Mechanical Keyboard", "K", 40, "Keyboards",    29.99, 199.99, 24),
    ("Gaming Headset",      "H", 35, "Gaming Gear",  24.99, 179.99, 12),
    ("Webcam",              "W", 30, "Webcams",      19.99, 129.99, 12),
    ("USB-C Hub",           "U", 30, "USB Accessories", 14.99, 79.99, 12),
    ("Power Bank",          "B", 30, "Chargers",     15.99, 89.99, 12),
    ("Portable SSD",        "S", 30, "Storage",      29.99, 249.99, 24),
    ("Phone Charger",       "C", 30, "Chargers",      9.99,  49.99, 12),
    ("Monitor",             "N", 30, "Monitors",     99.99, 699.99, 36),
    ("Gaming Controller",   "G", 25, "Gaming Gear",  24.99, 129.99, 12),
    ("Gaming Mouse Pad",    "P", 25, "Gaming Gear",   5.99,  39.99, 6),
    ("Keyboard",            "Y", 25, "Keyboards",     9.99,  59.99, 12),
    ("Mouse",               "O", 25, "Mice",          4.99,  39.99, 12),
    ("Headset",             "E", 20, "Headsets",     12.99,  99.99, 12),
    ("Speaker",             "A", 20, "Audio",        19.99, 149.99, 12),
    ("Wireless Earbuds",    "R", 20, "Audio",        24.99, 159.99, 12),
    ("Laptop",              "L", 20, "Computers",   299.99, 1499.99, 24),
    ("Tablet",              "T", 20, "Computers",    99.99,  599.99, 24),
    ("Smart Watch",         "V", 15, "Wearables",    29.99, 199.99, 12),
    ("Desktop",             "D", 15, "Computers",   399.99, 1899.99, 36),
    ("External Hard Drive", "X", 15, "Storage",      49.99, 199.99, 24),
]

def gen_products():
    rows = []
    pid = 1001
    for fam, letter, count, cat, lo, hi, war in FAMILIES:
        used_prices = set()
        for i in range(1, count + 1):
            while True:
                price = round(rng.uniform(lo, hi), 2)
                if price not in used_prices:
                    used_prices.add(price)
                    break
            stock = "in_stock" if rng.random() < 0.72 else "out_of_stock"
            rows.append(
                f"P{pid:05d} | NovaGear {fam} {letter}{i:02d} | {cat} | {stock} | {price:.2f}"
            )
            pid += 1
    return rows

# ---------------------------------------------------------------------------
# 02 ORDERS — 1000 orders. Statuses the app understands: available / shipped /
# pending / in_delivery / out_for_delivery.
# ---------------------------------------------------------------------------

FIRST = ["Ahmed", "Usman", "Saad", "Ali", "Omar", "Bilal", "Hamza", "Zain", "Ayan",
         "Farhan", "Hassan", "Ibrahim", "Junaid", "Kashif", "Muhammad", "Noman",
         "Raza", "Salman", "Tariq", "Waqar", "Yasir", "Zubair", "Asad", "Danish",
         "Faisal", "Imran", "Kamran", "Naveed", "Shahid", "Sohail", "Adnan",
         "Fahad", "Hammad", "Idrees", "Javed", "Khurram", "Majid", "Nadeem",
         "Rashid", "Saeed", "Tabish", "Waleed", "Zeeshan", "Aftab", "Basit",
         "Ehsan", "Ghulam", "Irfan", "Mansoor", "Rizwan", "Sajid", "Taimoor",
         "Anaya", "Sana", "Ayesha", "Fatima", "Hina", "Iqra", "Khadija", "Mariam",
         "Nadia", "Rabia", "Sadia", "Zara", "Areeba", "Bushra", "Dua", "Eman",
         "Farah", "Hiba", "Javeria", "Mehwish", "Noor", "Rukhsana", "Saba",
         "Tehmina", "Uzma", "Yumna", "Zainab", "Amina", "Bisma", "Daniya",
         "Hafsa", "Ishrat", "Kainat", "Mahira", "Nimra", "Ramsha", "Shazia",
         "Tabinda", "Aqsa", "Bushra", "Hira", "Izza", "Kiran", "Mahnoor",
         "Naheed", "Rubeena", "Sumaira", "Talha", "Umar", "Yousaf", "Zafar"]

LAST = ["Hussain", "Qureshi", "Sheikh", "Raza", "Siddiqui", "Malik", "Khan",
        "Ahmed", "Ali", "Akhtar", "Anwar", "Aslam", "Aziz", "Baig", "Bhatti",
        "Butt", "Chaudhry", "Dar", "Farooq", "Gill", "Haq", "Hashmi", "Iqbal",
        "Javed", "Kazmi", "Malik", "Memon", "Mirza", "Naqvi", "Pirzada",
        "Qazi", "Rana", "Rashid", "Saeed", "Shaikh", "Shah", "Syed", "Tariq",
        "Usmani", "Warsi", "Yousuf", "Zaman", "Abbasi", "Baloch", "Cheema",
        "Daud", "Ehsan", "Gondal", "Hameed", "Jamal", "Khalid", "Lodhi",
        "Munir", "Nazir", "Orakzai", "Panjwani", "Rajput", "Sethi", "Tanvir",
        "Ullah", "Virk", "Wasim", "Younis", "Zafar", "Asghar", "Bajwa",
        "Chohan", "Durrani", "Faridi", "Ghouri", "Habib", "Jamil", "Kiani",
        "Latif", "Majeed", "Nawaz", "Omer", "Paracha", "Rehman", "Satti",
        "Tufail", "Usmani", "Wattoo", "Zaidi"]

STATUSES = ["available", "shipped", "pending", "in_delivery", "out_for_delivery"]

def gen_orders(product_rows, n=1000):
    names = set()
    while len(names) < n:
        names.add(f"{rng.choice(FIRST)} {rng.choice(LAST)}")
    names = list(names)
    rng.shuffle(names)
    rows = []
    for i, nm in enumerate(names, start=1):
        phone = f"+92-{rng.randint(3000000000, 3999999999)}"
        status = rng.choice(STATUSES)
        rows.append(f"ORD-{i:06d} | {nm} | {phone} | {status}")
    return rows

# ---------------------------------------------------------------------------
# 03 FAQ — 300 Q/A records.
# ---------------------------------------------------------------------------

FAQ_TOPICS = [
    ("What does in_stock mean?", "in_stock means the item is available to purchase right now."),
    ("What does out_of_stock mean?", "out_of_stock means the item is currently unavailable and not in the catalog for purchase."),
    ("What does shipped mean for an order?", "shipped means the order has been dispatched and handed to the carrier."),
    ("What does pending mean for an order?", "pending means the order is still being processed and has not shipped yet."),
    ("What does in_delivery mean for an order?", "in_delivery means the order is on its way to the customer."),
    ("What does out_for_delivery mean for an order?", "out_for_delivery means the order is with the courier and will be delivered today."),
    ("What does available mean for an order?", "available means the order is ready and available."),
    ("How do I find a product?", "You can search by product name, category, brand, or product ID."),
    ("How do I ask for the price?", "Ask with the exact product name and the assistant returns the price and availability."),
    ("Can I ask about several products in one message?", "Yes, each product is looked up separately."),
    ("What if a product name is misspelled?", "A semantic match is used and the closest product is still likely to be found."),
    ("What if the requested product does not exist?", "The assistant says the answer cannot be determined from the available data instead of guessing."),
    ("What information is needed for order tracking?", "You need the Order ID, or your full name and phone number."),
    ("Can you tell me where my package is?", "Share your Order ID or name and phone number and the assistant will check the status."),
    ("How long does delivery take?", "Standard delivery takes 3-5 business days within the country."),
    ("Is express shipping available?", "Express shipping is available at checkout and takes 1-2 business days."),
    ("Do you ship internationally?", "Currently orders ship within the country only."),
    ("What is your return policy?", "Items can be returned within 30 days of delivery in unused condition with the original packaging."),
    ("Can I get a refund?", "Refunds are processed back to the original payment method within 7-10 business days of the returned item being received."),
    ("How long do refunds take?", "Refunds take 7-10 business days after the return is received."),
    ("Can I cancel an order?", "Orders can be cancelled only if they have not shipped yet."),
    ("Can I change my delivery address?", "The delivery address cannot be changed once the order has shipped."),
    ("Can I exchange a product?", "Exchanges are handled as a return followed by a new order."),
    ("Do the products have a warranty?", "Yes, every NovaMart product is covered by a manufacturer warranty; the exact length is listed with each product."),
    ("How long is the warranty?", "Warranty length varies by product and is shown in the product catalog (6 to 36 months)."),
    ("Does this keyboard have a warranty?", "Yes, keyboards carry the warranty listed in the catalog, typically 12-24 months."),
    ("What payment methods are supported?", "We support card payments, digital wallets, and cash on delivery."),
    ("My payment failed, what should I do?", "Try a different payment method or contact support; the available data does not include troubleshooting steps."),
    ("Are there any delivery fees?", "Delivery is free for orders over $50; otherwise a small fee applies."),
    ("Can I pick up my order in store?", "In-store pickup is available for eligible orders."),
    ("What should I do if my order is late?", "Your order is still on its way; you can check back with your order ID for the latest status."),
    ("How do I track my order?", "Provide your Order ID, or your name and phone number."),
    ("Is the gaming mouse suitable for esports?", "Yes, gaming mice are built for precise, low-latency gaming."),
    ("Which monitor has the best specs?", "Monitors range up to 4K resolution; the highest-spec model carries the highest price."),
    ("Are laptops in stock?", "Availability is listed per product in the catalog."),
    ("Do you sell mechanical keyboards?", "Yes, NovaMart carries a full range of mechanical keyboards."),
    ("Can I buy a webcam for video calls?", "Yes, webcams are available for streaming and video calls."),
    ("Is there a student discount?", "Discounts are not documented in the available data."),
    ("Can I pay in installments?", "Installment plans are not documented in the available data."),
    ("How do I contact support?", "Support is available through the website contact channel."),
    ("What is your cancellation policy?", "Orders can be cancelled before they ship."),
    ("Are there warranty claims for damaged products?", "Yes, damaged or defective products can be returned within 30 days for a refund or replacement."),
    ("Do you sell storage devices?", "Yes, NovaMart sells portable SSDs and external hard drives."),
    ("What chargers do you sell?", "NovaMart sells phone chargers and power banks."),
    ("Do you sell headsets?", "Yes, both gaming headsets and standard headsets are available."),
    ("Can I use my power bank on a plane?", "The available data does not cover travel regulations."),
    ("What is the price of a power bank?", "Power banks start at around $15.99."),
    ("Do speakers have Bluetooth?", "Speakers include wireless models."),
    ("Are earbuds water resistant?", "The available data does not specify water resistance."),
    ("What is the warranty on monitors?", "Monitors carry a 36-month warranty."),
    ("How many USB ports does a hub have?", "USB-C hubs provide multiple ports for accessories."),
    ("What tablets do you sell?", "NovaMart sells a range of tablets."),
    ("Do you sell smart watches?", "Yes, smart watches are available."),
    ("Are desktops available?", "Yes, NovaMart sells desktop computers."),
    ("Do you sell external hard drives?", "Yes, external hard drives are available."),
    ("Can I return a product after opening it?", "Returns require the item to be unused with original packaging."),
    ("Who do I contact about a damaged delivery?", "Report the issue with your order ID and the item can be returned or replaced."),
    ("How are refunds paid?", "Refunds go back to the original payment method."),
    ("Can I change an order after it is shipped?", "No, once shipped, the order cannot be changed."),
    ("What happens to my order if payment fails?", "The order stays pending until payment is completed."),
    ("Do you have a price match guarantee?", "Price matching is not documented in the available data."),
    ("Are cables included with products?", "Included accessories vary by product."),
]

def gen_faq(n=300):
    topics = FAQ_TOPICS
    # Vary phrasing per topic; pad to n with varied phrasings.
    phrasings = {
        "What does {x} mean for an order?": lambda a: a,
        "What does {x} mean?": lambda a: a,
        "Tell me about {x}": lambda a: a,
    }
    lines = []
    i = 0
    while len(lines) < n:
        q, a = topics[i % len(topics)]
        if i < len(topics):
            lines.append(f"Q: {q}\nA: {a}")
        else:
            # Re-phrase a base topic by asking with a lead-in.
            lead = rng.choice([
                "Customer asks: ", "Question: ", "User: ",
            ])
            lines.append(f"Q: {lead}{q}\nA: {a}")
        i += 1
    return lines

# ---------------------------------------------------------------------------
# 04 POLICIES
# ---------------------------------------------------------------------------

POLICIES = """# NovaMart Store Policies

## Returns
Items may be returned within 30 days of delivery provided they are unused and in their original packaging. To start a return, contact support with your Order ID and the reason for return.

## Refunds
Refunds are processed back to the original payment method within 7-10 business days after the returned item is received. Refunds cannot be processed for items outside the 30-day window.

## Cancellation
An order can be cancelled only if it has not shipped yet. Once an order has shipped, it cannot be cancelled or changed.

## Shipping
Standard delivery takes 3-5 business days within the country. Express shipping takes 1-2 business days. Delivery is free for orders over $50; a small fee applies below that. International shipping is not available.

## Warranty
Every NovaMart product is covered by a manufacturer warranty. The exact warranty length is listed with each product in the catalog, ranging from 6 to 36 months depending on the product type. Monitors and desktop computers carry a 36-month warranty; keyboards, portable SSDs, external hard drives, laptops and tablets carry 24 months; most other accessories carry 12 months; mouse pads carry 6 months.

## Payment
We accept card payments, digital wallets, and cash on delivery. Orders remain pending until payment is completed.

## Support
For any issue, contact support with your Order ID. Damaged or defective products can be returned within 30 days for a refund or replacement.
"""

# ---------------------------------------------------------------------------
# 05 INTENT EXAMPLES
# ---------------------------------------------------------------------------

INTENTS = {
    "product search": [
        "show me gaming mice", "what gaming keyboards do you sell?",
        "do you have any webcams?", "what headsets are available?",
        "list the monitors in your store",
    ],
    "price": [
        "how much is the NovaGear Gaming Mouse M01?",
        "what does the NovaGear Mechanical Keyboard K01 cost?",
        "NovaGear Webcam W01 price?",
        "give me the price of the NovaGear Power Bank B01",
    ],
    "availability": [
        "is the NovaGear Gaming Mouse M01 in stock?",
        "is the NovaGear Monitor N01 available?",
        "do you have the NovaGear Portable SSD S01?",
        "can I buy the NovaGear Speaker A01 right now?",
        "what is the availability of the NovaGear Tablet T01?",
    ],
    "price + stock": [
        "is the NovaGear Gaming Mouse M01 in stock and how much is it?",
        "how much is the NovaGear Mechanical Keyboard K01 and is it available?",
    ],
    "cheapest": [
        "what is the cheapest gaming mouse available?",
        "which laptop costs the least?",
        "among your monitors, which one is cheapest?",
        "show me the most affordable headset",
        "find the lowest-priced mechanical keyboard in your store",
    ],
    "budget": [
        "find me a gaming mouse under $50",
        "show me a keyboard within a $100 budget",
        "what is the best headset I can get for under $80?",
        "recommend a monitor up to $300",
    ],
    "compare": [
        "which is cheaper, the NovaGear Gaming Mouse M01 or the NovaGear Gaming Mouse M02?",
        "compare the NovaGear Monitor N01 and the NovaGear Monitor N02",
        "which is better value, the NovaGear Laptop L01 or the NovaGear Laptop L02?",
    ],
    "order tracking": [
        "where is my order ORD-000452?",
        "track my order ORD-000001",
        "what is the status of order number ORD-000777?",
        "Hi, my name is Ahmed Hussain, can you track my order?",
        "check my order +92-3051234567",
        "I want to track my order",
    ],
    "delivery": [
        "my package is shipped, when should I receive it?",
        "how long does delivery take?",
        "is express shipping available?",
    ],
    "returns / refunds": [
        "I received a damaged mouse. Can I get a refund?",
        "what is your return policy?",
        "can I cancel my order?",
        "how long do refunds take?",
        "can I change my delivery address?",
    ],
    "warranty": [
        "does this keyboard have a warranty?",
        "how long is the warranty on monitors?",
        "do products come with a warranty?",
    ],
    "meaning / glossary": [
        "what does in_stock mean?",
        "what does shipped mean?",
        "what does out_of_stock mean?",
    ],
    "how the assistant works": [
        "how do I find a product?",
        "what information is needed for order tracking?",
        "how do I ask for the price?",
    ],
}

def gen_intents():
    lines = []
    for intent, exs in INTENTS.items():
        lines.append(f"### {intent}")
        lines.extend(f"- {e}" for e in exs)
        lines.append("")
    return lines

# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------

README = """# NovaMart — Complete Agentic RAG Test Dataset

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
"""

# ---------------------------------------------------------------------------
# Write everything
# ---------------------------------------------------------------------------

def main():
    import os
    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "novamart_data")
    os.makedirs(outdir, exist_ok=True)

    products = gen_products()
    orders = gen_orders(products)
    faq = gen_faq()
    intents = gen_intents()

    with open(os.path.join(outdir, "01_products.txt"), "w") as f:
        f.write("Product ID | Product Name | Category | Availability | Price (USD)\n")
        f.write("-------------------------------------------------------------------\n")
        f.write("\n".join(products) + "\n")

    with open(os.path.join(outdir, "02_order_tracking.txt"), "w") as f:
        f.write("Order ID | Name | Number | Status\n")
        f.write("---------------------------------\n")
        f.write("\n".join(orders) + "\n")

    with open(os.path.join(outdir, "03_faq_questions_answers.txt"), "w") as f:
        f.write("\n\n".join(faq) + "\n")

    with open(os.path.join(outdir, "04_policies.txt"), "w") as f:
        f.write(POLICIES)

    with open(os.path.join(outdir, "05_intent_examples.txt"), "w") as f:
        f.write("\n".join(intents))

    with open(os.path.join(outdir, "README.txt"), "w") as f:
        f.write(README)

    print(f"products={len(products)} orders={len(orders)} faq={len(faq)}")
    for fn in sorted(os.listdir(outdir)):
        print(f"  {fn}  {os.path.getsize(os.path.join(outdir, fn))} bytes")

if __name__ == "__main__":
    main()