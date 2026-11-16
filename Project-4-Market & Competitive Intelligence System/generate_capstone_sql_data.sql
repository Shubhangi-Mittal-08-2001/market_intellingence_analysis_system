import random
from datetime import datetime, timedelta

# -----------------------------
# CONFIGURATION
# -----------------------------

NUM_COMPETITORS = 25
NUM_PRODUCTS = 120
NUM_FEATURES = 300
NUM_PRICING = 150

# -----------------------------
# DATA POOLS
# -----------------------------

company_prefix = [
    "Nova", "Insight", "Metric", "Quant", "Data", "Cloud",
    "Signal", "Vision", "Strata", "Pulse"
]

company_suffix = [
    "Analytics", "Systems", "AI", "Technologies",
    "Labs", "Solutions", "Platform", "Intelligence"
]

regions = ["US", "Europe", "Asia", "Global"]

market_segments = [
    "Enterprise Analytics",
    "AI Analytics Platform",
    "Business Intelligence",
    "Data Platform",
    "Market Intelligence",
    "Customer Analytics"
]

funding_stages = [
    "Seed",
    "Series A",
    "Series B",
    "Series C",
    "Public"
]

product_categories = [
    "Analytics Platform",
    "AI Insights Engine",
    "Data Visualization",
    "Market Intelligence",
    "Competitive Intelligence"
]

pricing_models = [
    "Subscription",
    "Usage-Based",
    "Enterprise License",
    "Tiered Subscription"
]

product_status = ["Active", "Beta", "Deprecated"]

feature_categories = [
    "AI Capability",
    "Performance",
    "Data Processing",
    "Visualization",
    "Automation"
]

features = [
    "Predictive Forecasting",
    "Real-Time Data Processing",
    "Automated Insights",
    "Natural Language Query",
    "Embedded Dashboards",
    "Anomaly Detection",
    "Auto Data Pipelines",
    "AI Trend Detection"
]

pricing_tiers = [
    "Starter",
    "Professional",
    "Enterprise",
    "Enterprise Plus"
]

target_segments = [
    "SMB",
    "Mid-Market",
    "Large Enterprises"
]

pricing_strategies = [
    "Value-Based",
    "Competitive Pricing",
    "Tiered Subscription",
    "Enterprise Licensing"
]

# -----------------------------
# HELPERS
# -----------------------------

def random_date():
    start = datetime(2024, 1, 1)
    end = datetime(2025, 3, 1)
    delta = end - start
    return start + timedelta(days=random.randint(0, delta.days))


def generate_company_name():
    return f"{random.choice(company_prefix)} {random.choice(company_suffix)}"


# -----------------------------
# GENERATORS
# -----------------------------

def generate_competitors():
    rows = []

    for i in range(1, NUM_COMPETITORS + 1):

        company = generate_company_name()
        region = random.choice(regions)
        founded = random.randint(2005, 2022)
        segment = random.choice(market_segments)
        share = round(random.uniform(2, 20), 2)
        funding = random.choice(funding_stages)

        row = f"""INSERT INTO competitors
(competitor_id, company_name, headquarters_region, founded_year,
market_segment, estimated_market_share, funding_stage)
VALUES ({i}, '{company}', '{region}', {founded}, '{segment}', {share}, '{funding}');"""

        rows.append(row)

    return rows


def generate_products():
    rows = []

    for i in range(1, NUM_PRODUCTS + 1):

        competitor_id = random.randint(1, NUM_COMPETITORS)
        product_name = f"{random.choice(company_prefix)}AI Platform"
        category = random.choice(product_categories)
        pricing = random.choice(pricing_models)
        launch_year = random.randint(2018, 2024)
        status = random.choice(product_status)

        row = f"""INSERT INTO competitor_products
(product_id, competitor_id, product_name, product_category,
pricing_model, launch_year, product_status)
VALUES ({i}, {competitor_id}, '{product_name}', '{category}',
'{pricing}', {launch_year}, '{status}');"""

        rows.append(row)

    return rows


def generate_features():
    rows = []

    for i in range(1, NUM_FEATURES + 1):

        product_id = random.randint(1, NUM_PRODUCTS)
        feature = random.choice(features)
        category = random.choice(feature_categories)
        available = random.choice(["TRUE", "FALSE"])
        score = round(random.uniform(0.6, 0.95), 2)
        date = random_date().date()

        row = f"""INSERT INTO product_feature_comparison
(feature_id, product_id, feature_name, feature_category,
feature_availability, differentiation_score, last_updated)
VALUES ({i}, {product_id}, '{feature}', '{category}',
{available}, {score}, '{date}');"""

        rows.append(row)

    return rows


def generate_pricing():
    rows = []

    for i in range(1, NUM_PRICING + 1):

        product_id = random.randint(1, NUM_PRODUCTS)
        tier = random.choice(pricing_tiers)
        price = round(random.uniform(49, 3500), 2)
        segment = random.choice(target_segments)
        strategy = random.choice(pricing_strategies)
        date = random_date().date()

        row = f"""INSERT INTO pricing_intelligence
(pricing_id, product_id, pricing_tier, monthly_price_usd,
target_customer_segment, pricing_strategy, last_updated)
VALUES ({i}, {product_id}, '{tier}', {price},
'{segment}', '{strategy}', '{date}');"""

        rows.append(row)

    return rows


# -----------------------------
# MAIN
# -----------------------------

def generate_sql_file():

    sql_statements = []

    sql_statements += generate_competitors()
    sql_statements += generate_products()
    sql_statements += generate_features()
    sql_statements += generate_pricing()

    with open("market_intelligence_capstone_data.sql", "w") as f:
        for stmt in sql_statements:
            f.write(stmt + "\n")

    print("SQL dataset generated → market_intelligence_capstone_data.sql")


if __name__ == "__main__":
    generate_sql_file()