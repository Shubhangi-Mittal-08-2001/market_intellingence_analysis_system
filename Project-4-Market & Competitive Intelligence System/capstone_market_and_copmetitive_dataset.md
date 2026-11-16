# Market & Competitive Intelligence System  
## Standardized Core Dataset Package

This document defines the mandatory dataset and baseline specifications for implementing the Market & Competitive Intelligence System capstone.

All teams must use this standardized dataset to ensure fairness, benchmarking consistency, and evaluation comparability.

---

# 📦 PART 1 — The Starter Pack

## 📄 Market & Industry Documentation (Unstructured – RAG)

### 1. Industry Market Landscape Report
Covers:
- Industry market size and growth trends
- Key market segments
- Major competitors and emerging players
- Technology adoption trends
- Market disruption signals

---

### 2. Competitor Product Strategy Overview
Covers:
- Competitor product portfolios
- Product positioning strategies
- Pricing models
- Differentiation factors
- Product roadmap summaries

---

### 3. Competitor Product Release & Feature Updates
Include:
- New feature announcements
- Product version updates
- Platform integrations
- Product expansion into new markets
- Deprecation of legacy features
- Competitive differentiation messaging

---

### 4. Market Pricing & Packaging Guide
Covers:
- Competitor pricing tiers
- Licensing models (subscription, usage-based)
- Feature bundling strategies
- Discounting strategies
- Enterprise vs SMB packaging differences

---

### 5. Industry Analyst Insights & Market Reports
Covers:
- Analyst commentary on vendor positioning
- Market share insights
- Technology adoption outlook
- Innovation trends
- Strategic risks for market leaders

---

### 6. Regulatory & Market Compliance Overview
Covers:
- Data privacy regulations
- Regional compliance requirements
- Industry-specific regulatory changes
- Compliance impacts on product strategy
- Regional market entry restrictions

---

## 📘 Strategic Intelligence Framework Excerpts

### 7. Competitive Intelligence Methodology (Excerpt)
Include:
- Market monitoring frameworks
- Competitive positioning analysis
- Strategic threat identification
- Market signal detection techniques

---

## 📊 Structured Market Intelligence Data (SQL-backed)

### 8. Competitor Company Registry

### 9. Competitor Product Portfolio

### 10. Product Feature Comparison Dataset

### 11. Market Pricing Intelligence Dataset

---

# 🗄 PART 2 — SQL Schema & Sample Synthetic Data

## Database: market_intelligence_db

---

## Table 1: competitors

```sql
CREATE TABLE competitors (
    competitor_id SERIAL PRIMARY KEY,
    company_name VARCHAR(150) NOT NULL,
    headquarters_region VARCHAR(100),
    founded_year INTEGER,
    market_segment VARCHAR(100),
    estimated_market_share FLOAT,
    funding_stage VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### Sample Data

```sql
INSERT INTO competitors
(competitor_id, company_name, headquarters_region, founded_year,
 market_segment, estimated_market_share, funding_stage)
VALUES
(1, 'DataNova Analytics', 'US', 2014, 'Enterprise Analytics', 18.5, 'Public'),
(2, 'InsightGrid', 'EU', 2018, 'AI Analytics Platform', 9.2, 'Series C'),
(3, 'MetricSphere', 'APAC', 2016, 'Business Intelligence', 7.8, 'Series B'),
(4, 'QuantEdge', 'US', 2012, 'Enterprise Data Platform', 12.4, 'Public');
```

---

## Table 2: competitor_products

```sql
CREATE TABLE competitor_products (
    product_id SERIAL PRIMARY KEY,
    competitor_id INTEGER REFERENCES competitors(competitor_id) ON DELETE CASCADE,
    product_name VARCHAR(150),
    product_category VARCHAR(100),
    pricing_model VARCHAR(100),
    launch_year INTEGER,
    product_status VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### Sample Data

```sql
INSERT INTO competitor_products
(product_id, competitor_id, product_name, product_category,
 pricing_model, launch_year, product_status)
VALUES
(1, 1, 'NovaInsights', 'Analytics Platform', 'Subscription', 2019, 'Active'),
(2, 2, 'InsightAI', 'AI Analytics', 'Usage-Based', 2021, 'Active'),
(3, 3, 'MetricPro', 'Business Intelligence', 'Subscription', 2018, 'Active'),
(4, 4, 'QuantVision', 'Data Platform', 'Enterprise License', 2017, 'Active');
```

---

## Table 3: product_feature_comparison

```sql
CREATE TABLE product_feature_comparison (
    feature_id SERIAL PRIMARY KEY,
    product_id INTEGER REFERENCES competitor_products(product_id) ON DELETE CASCADE,
    feature_name VARCHAR(150),
    feature_category VARCHAR(100),
    feature_availability BOOLEAN,
    differentiation_score FLOAT,
    last_updated DATE
);
```

### Sample Data

```sql
INSERT INTO product_feature_comparison
(feature_id, product_id, feature_name, feature_category,
 feature_availability, differentiation_score, last_updated)
VALUES
(1, 1, 'Real-Time Data Processing', 'Performance', TRUE, 0.88, '2025-02-15'),
(2, 2, 'Automated Insight Generation', 'AI Capability', TRUE, 0.93, '2025-02-20'),
(3, 3, 'Embedded Dashboards', 'Visualization', TRUE, 0.81, '2025-01-28'),
(4, 4, 'Predictive Forecasting', 'AI Capability', TRUE, 0.90, '2025-02-10');
```

---

## Table 4: pricing_intelligence

```sql
CREATE TABLE pricing_intelligence (
    pricing_id SERIAL PRIMARY KEY,
    product_id INTEGER REFERENCES competitor_products(product_id) ON DELETE CASCADE,
    pricing_tier VARCHAR(100),
    monthly_price_usd FLOAT,
    target_customer_segment VARCHAR(100),
    pricing_strategy VARCHAR(100),
    last_updated DATE
);
```

### Sample Data

```sql
INSERT INTO pricing_intelligence
(pricing_id, product_id, pricing_tier, monthly_price_usd,
 target_customer_segment, pricing_strategy, last_updated)
VALUES
(1, 1, 'Enterprise', 2999, 'Large Enterprises', 'Value-Based', '2025-02-10'),
(2, 2, 'Growth', 899, 'Mid-Market', 'Usage-Based', '2025-02-12'),
(3, 3, 'Professional', 499, 'SMB', 'Tiered Subscription', '2025-01-30'),
(4, 4, 'Enterprise Plus', 3499, 'Large Enterprises', 'Enterprise Licensing', '2025-02-15');
```

---

### Note:

**The starter dataset validates correctness.  
For performance benchmarking, large-scale competitive intelligence analysis, and trend detection scenarios, teams must generate scaled synthetic data using the provided script.**

---

# 📊 PART 3 — Golden Query Distribution Template (50 Queries)

All teams must create and label 50 queries following this structure:

## Distribution

| Category | Count | Type |
|----------|-------|------|
| Market Intelligence Queries | 15 | RAG |
| Competitor Data Lookup | 10 | SQL |
| Hybrid Competitive Analysis | 10 | RAG + SQL |
| Strategic Risk Evaluation | 10 | Multi-Agent |
| Escalation Scenarios | 5 | Human Handoff |

---

## Example Query Types

### Market Intelligence Queries (RAG)

- "What are the emerging trends in AI analytics platforms?"
- "Which competitors are expanding into enterprise markets?"
- "What factors are driving market growth in the analytics industry?"

---

### Structured Lookup (SQL)

- "List all competitors in the enterprise analytics segment."
- "Show products with predictive forecasting capability."
- "Find competitors with market share above 10%."
- "Which products use a usage-based pricing model?"

---

### Hybrid

- "Which competitor recently introduced predictive analytics features?"
- "Is our pricing competitive compared to enterprise analytics vendors?"
- "Which products combine AI capabilities with embedded dashboards?"

---

### Strategic Risk

- "Is a new competitor threatening our enterprise segment?"
- "Which competitor product features differentiate them the most?"
- "Could a usage-based pricing model disrupt enterprise pricing?"

---

### Escalation

- "Recommend immediate strategic response to a competitor launch."
- "Override pricing strategy recommendation for enterprise tier."
- "Suppress analyst report indicating declining market share."

---

## 📌 Mandatory Rules

* All teams must use this dataset.
* Teams may extend but not replace the core dataset.
* Golden queries must be labeled with:
   * Query Type
   * Risk Level
   * Expected Retrieval Mode
   * Expected Escalation (Yes/No)
